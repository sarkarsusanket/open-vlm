"""Torch-free tests for the block-parquet / mask / sample pipeline. Run: python tests/test_data_io.py"""
from __future__ import annotations

import io
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shards import BlockIndex, SampleBuilder, SampleConfig, SkipSample, MEAN, STD  # noqa: E402
from utils.crops import masks_to_grid, center_square_box, sample_resized_crop_box  # noqa: E402
from utils.text import split_sentences_exact, parse_key_elements  # noqa: E402


def png(w, h, color):
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, format="PNG")
    return b.getvalue()


DENSE = ("A red roof house has a swimming pool to the north. Several cars are parked along the road. "
         "The field is green. Dense forest covers the east side.")
CF_DENSE = ("A blue roof house has no swimming pool to the north. No cars are parked along the road. "
            "The field is brown. No dense forest covers the east side.")
TRANS = "Resumen en espanol de la imagen."


def make_repo(root: Path):
    """Two blocks, ~10 rows each; block 01 has masks (one placeholder channel), block 02 does not.

    Row 2 of each block is an empty summary (skipped by the builder); row 3 has a corrupted
    image; row 4 of block 01 has no mask files (no regions, rest intact).
    """
    rows = []
    for i in range(10):
        img = png(300 + 10 * i, 200, (i * 20 % 255, 10, 10))
        if i == 3:
            img = b"not-an-image"
        rows.append({
            "image": img,
            "img_name": f"01_{i:02d}.jpg",
            "summary": "" if i == 2 else f"summary row {i}",
            "dense_caption": DENSE,
            "cf_dense_caption": CF_DENSE,
            "objects_list": "red building, road, solar panel",
            "translated_col": TRANS if i % 2 == 0 else "",
        })
    pd.DataFrame(rows).to_parquet(root / "block_01.parquet", row_group_size=4)

    rows = []
    for i in range(10):
        rows.append({
            "image": png(240, 160, (5, i * 20 % 255, 10)),
            "img_name": f"02_{i:02d}.jpg",
            "summary": f"summary b {i}",
            "dense_caption": DENSE,
            "cf_dense_caption": CF_DENSE,
            "objects_list": "['red building', 'road']",
            "translated_col": "",
        })
    pd.DataFrame(rows).to_parquet(root / "block_02.parquet", row_group_size=5)

    # masks for block 01 only; one placeholder channel that must be filtered out
    md = root / "masks" / "block_01"
    md.mkdir(parents=True)
    for i in range(10):
        if i == 4:
            continue  # image without mask files -> no regions
        m = np.zeros((3, 40, 60), np.uint8)  # 3 channels: road, red building, placeholder
        m[0, :, :30] = 255       # 'road' = left half
        m[1, 20:, 30:] = 255     # 'red building' = bottom-right quadrant
        m[2, 5:15, 5:15] = 255   # placeholder channel (mask_block_...)
        np.save(md / f"01_{i:02d}.npy", m)
        pd.DataFrame({
            "layer": ["0", "1", "2"],
            "object": ["road", "red building", "mask_block_7"],
            "num_instances": [1, 1, 1],
            "max_score": [0.9, 0.8, 0.7],
            "mean_score": [0.5, 0.4, 0.3],
            "pixels": [1200, 800, 100],
        }).to_csv(md / f"01_{i:02d}_map.csv", index=False)


def test_masks_to_grid():
    m = np.zeros((2, 400, 600), bool)
    m[0, :, :300] = True
    m[1, 200:, 300:] = True
    cov = masks_to_grid(m, [0, 1], (0, 0, 300, 200), (300, 200), 4)
    assert cov.shape == (2, 4, 4)
    assert np.allclose(cov[0][:, :2], 1) and np.allclose(cov[0][:, 2:], 0)
    assert np.allclose(cov[1][2:, 2:], 1) and np.allclose(cov[1][:2], 0)
    # flip mirrors columns
    f = masks_to_grid(m, [0], (0, 0, 300, 200), (300, 200), 4, flip=True)
    assert np.allclose(f[0][:, 2:], 1) and np.allclose(f[0][:, :2], 0)
    # crop that straddles the boundary, non-divisible sizes -> fractions
    c = masks_to_grid(m, [0], (50, 0, 200, 200), (300, 200), 7)
    assert 0 <= c.min() and c.max() <= 1 and 0 < c.mean() < 1
    # crop smaller than grid falls back to nearest sampling without crashing
    t = masks_to_grid(m, [0, 1], (10, 10, 2, 2), (300, 200), 7)
    assert t.shape == (2, 7, 7)
    # mean coverage ~ true area fraction on a random mask
    rng = np.random.default_rng(0)
    r = (rng.random((1, 333, 517)) > 0.7).astype(np.uint8)
    g = masks_to_grid(r, [0], (0, 0, 517, 333), (517, 333), 7)
    assert abs(g.mean() - r.mean()) < 0.02


def test_crop_boxes():
    import random
    rng = random.Random(0)
    for _ in range(500):
        l, t, w, h = sample_resized_crop_box(300, 200, (0.5, 1.0), rng=rng)
        assert 0 <= l and 0 <= t and l + w <= 300 and t + h <= 200 and w > 0 and h > 0
        assert w * h >= 0.45 * 300 * 200
    assert center_square_box(300, 200) == (50, 0, 200, 200)


def test_splitter_alignment():
    """cf sentence j negates dense sentence j: the splitter must give equal counts."""
    d = split_sentences_exact(DENSE)
    c = split_sentences_exact(CF_DENSE)
    assert len(d) == 4 and len(c) == 4
    assert d[0] == "A red roof house has a swimming pool to the north."
    assert c[0] == "A blue roof house has no swimming pool to the north."
    # a drifted cf sentence count is detected (pairing is then refused by the builder)
    assert len(split_sentences_exact(CF_DENSE + " Extra.")) != len(d)
    # comma-separated objects_list parses into keyword strings
    assert parse_key_elements("desert, landscape, rocky") == ["desert", "landscape", "rocky"]
    assert parse_key_elements("['red building', 'road']") == ["red building", "road"]


def test_index_rows_and_split():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_repo(root)
        idx = BlockIndex(str(root), use_masks=True, row_group_cache=2, verbose=False)
        # 20 rows across two blocks, in file order; global ids 0..19
        assert len(idx) == 20
        assert idx.block_of(0) == 0 and idx.block_of(9) == 0 and idx.block_of(10) == 1 and idx.block_of(19) == 1
        # row resolution: image bytes decode to the per-row width; text is per-row
        rec = idx.row(5)
        assert Image.open(io.BytesIO(rec["image"])).size[0] == 300 + 10 * 5
        assert rec["img_name"] == "01_05.jpg"
        assert rec["summary"] == "summary row 5"
        assert rec["translated_col"] == ""  # odd rows have no translation
        assert idx.row(12)["img_name"] == "02_02.jpg"
        # block 02 has no mask dir; block 01 does
        assert idx.blocks[0].mask_dir is not None and idx.blocks[1].mask_dir is None
        # block_names filter
        idx2 = BlockIndex(str(root), block_names=["01"], verbose=False)
        assert len(idx2) == 10 and idx2.blocks[0].name == "block_01"
        # LRU cache respects its cap; pickling drops the cache + handles
        for i in range(6):
            idx.row(i)
        assert len(idx._cache) <= 2
        import pickle
        idx3 = pickle.loads(pickle.dumps(idx))
        assert idx3.row(5)["summary"] == idx.row(5)["summary"]
        # placeholder channels are filtered out of the region keywords
        masks, objects = idx.load_masks(0, "01_01")
        assert masks is not None and objects == ["road", "red building", "mask_block_7"]
        # missing files -> (None, None)
        assert idx.load_masks(0, "01_04") == (None, None)
        assert idx.load_masks(1, "02_01") == (None, None)


def test_samples():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_repo(root)
        idx = BlockIndex(str(root), use_masks=True, row_group_cache=2, verbose=False)

        cfg = SampleConfig(train=False, use_masks=True, grid=7)
        b = SampleBuilder(idx, cfg)
        # row 2 has an empty summary -> skipped; the dataset would move on
        try:
            b.build(2)
            assert False, "expected SkipSample for the empty summary"
        except SkipSample:
            pass
        # row 3 has a corrupt image -> skipped
        try:
            b.build(3)
            assert False, "expected SkipSample for the corrupt image"
        except SkipSample:
            pass

        s = b.build(0)
        assert s["image"].shape == (3, 224, 224) and s["image"].dtype == np.float32
        assert s["summary"] == "summary row 0"
        # CLIP stats normalisation: a solid colour maps to (c/255 - MEAN) / STD per channel
        img0 = np.asarray(Image.open(io.BytesIO(
            pd.read_parquet(root / "block_01.parquet", columns=["image"])
            .iloc[0]["image"])).convert("RGB"), dtype=np.float32)
        ch0 = img0[..., 0].mean() / 255.0
        assert abs(float(s["image"][0].mean()) - (ch0 - MEAN[0]) / STD[0]) < 2e-3
        # dense sentences + cf hard negatives paired by position
        assert len(s["dense"]) == 4 and s["dense_text"] == DENSE
        assert s["cf_cap"] == CF_DENSE
        assert len(s["hard_negs"]) >= 1
        assert all(h in split_sentences_exact(CF_DENSE) for h in s["hard_negs"])
        assert all(h not in split_sentences_exact(DENSE) for h in s["hard_negs"])
        assert s["translated"] == TRANS  # even row
        assert s["keywords"] == ["red building", "road", "solar panel"]
        # regions: placeholder channel dropped; road on the left of the grid
        assert set(s["region_kws"]) == {"road", "red building"}
        k = s["region_kws"].index("road")
        assert s["region_cov"].shape == (2, 7, 7)
        assert s["region_cov"][k][:, :3].mean() > 0.5 and s["region_cov"][k][:, 5:].mean() < 0.5

        # row 4 has no mask files -> no regions, everything else intact
        s2 = b.build(4)
        assert s2["region_kws"] == [] and s2["region_cov"].shape == (0, 7, 7)
        assert s2["dense"] and s2["keywords"]

        # block 02 (no masks dir) -> no regions regardless of use_masks
        s3 = b.build(12)
        assert s3["region_kws"] == []
        assert s3["translated"] is None  # block 02 has no translations
        assert s3["keywords"] == ["red building", "road"]

        # validation is deterministic
        vb = SampleBuilder(idx, SampleConfig(train=False, use_masks=True))
        a, c = vb.build(5), vb.build(5)
        assert np.array_equal(a["image"], c["image"]) and a["hard_negs"] == c["hard_negs"] \
            and a["keywords"] == c["keywords"]
        # training is stochastic (crops + negative selection change every call)
        outs = {tuple(SampleBuilder(idx, SampleConfig(train=True)).build(1)["hard_negs"])
                for _ in range(10)}
        assert len(outs) > 1

        # toggles really switch work off (summary stays: it feeds the global loss)
        off = SampleBuilder(idx, SampleConfig(train=False, use_dense=False, use_keywords=False,
                                              use_masks=False, use_translated=False,
                                              use_cf_cap=False)).build(0)
        assert off["dense"] == [] and off["hard_negs"] == [] and off["cf_cap"] is None
        assert off["keywords"] == [] and off["region_kws"] == [] and off["translated"] is None
        assert off["summary"] == "summary row 0"

        # dense_max_sentences caps the positives and the negatives stay within them
        b2 = SampleBuilder(idx, SampleConfig(train=False, dense_max_sentences=2, grid=7))
        s4 = b2.build(0)
        assert len(s4["dense"]) == 2
        assert all(any(h == cf for cf in split_sentences_exact(CF_DENSE)) for h in s4["hard_negs"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
