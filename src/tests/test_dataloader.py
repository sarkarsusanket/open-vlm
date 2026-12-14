"""Pretty-print exactly what the dataloader feeds the model.

Run::

    python tests/test_dataloader.py                      # config.yaml, first 2 train samples
    python tests/test_dataloader.py --n-samples 4 --batch-size 4
    python tests/test_dataloader.py --split val          # deterministic validation samples
    python tests/test_dataloader.py --use-masks          # force regions on even if config says off

It reads the same config.yaml as training (unless --config / --data-dir are given), builds the
real CLIPDataModule, then prints:

  * for a few raw samples: the image (ASCII preview + stats), the summary, the positive dense
    sentences, the hard negatives, the keywords and the masked regions;
  * for one collated batch: every tensor key/shape and the decoded text behind the token groups,
    plus which dense sentences are positives for which image and how the keyword / region groups
    line up.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from data import CLIPDataModule  # noqa: E402
from model import clip_variant_info  # noqa: E402

DEFAULT_CONFIG = SRC / "config.yaml"
RAMP = " .:-=+*#%@"


# --------------------------------------------------------------------- helpers
def hr(title: str = "") -> None:
    print("\n" + "=" * 78)
    if title:
        print(title)
    print("=" * 78)


def ascii_image(img: Image.Image, width: int = 64) -> str:
    w = max(8, width)
    h = max(1, int(round(w * img.height / img.width * 0.5)))  # chars are ~2x taller than wide
    px = np.asarray(img.convert("L").resize((w, h)))
    step = 256 / len(RAMP)
    return "\n".join("".join(RAMP[min(len(RAMP) - 1, int(v / step))] for v in row) for row in px)


def decode_group(collator, tokens) -> list:
    ids, mask = tokens["input_ids"], tokens["attention_mask"]
    return [collator.tokenizer.decode(ids[j][mask[j].bool()], skip_special_tokens=True)
            for j in range(ids.shape[0])]


def fmt_tensor(t) -> str:
    if hasattr(t, "is_floating_point"):
        if t.dtype == torch.bool:
            return f"bool sum={int(t.sum())}"
        if t.is_floating_point():
            return (f"{t.dtype} min={t.min().item():.3f} max={t.max().item():.3f} "
                    f"mean={t.mean().item():.3f}")
        return f"{t.dtype}"
    t = np.asarray(t)
    if t.dtype == np.bool_:
        return f"bool sum={int(t.sum())}"
    if np.issubdtype(t.dtype, np.floating):
        return f"{t.dtype} min={t.min():.3f} max={t.max():.3f} mean={t.mean():.3f}"
    return f"{t.dtype}"


# ------------------------------------------------------------------ config glue
def load_config(path: Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def datamodule_kwargs(cfg: dict, args) -> dict:
    m, d = cfg.get("model", {}), cfg.get("data", {})
    info = clip_variant_info(m.get("image_model_name", "ViT-B/16"))
    return dict(
        data_dir=args.data_dir or d.get("data_dir"),
        image_col=d.get("image_col", "image"),
        batch_size=args.batch_size,
        num_workers=0,  # keep workers out of the way so printing/ordering is deterministic
        val_fraction=d.get("val_fraction", 0.1),
        split_seed=d.get("split_seed", 0),
        sample_fraction=d.get("sample_fraction", 1.0),
        sample_seed=d.get("sample_seed", 0),
        image_model_name=m.get("image_model_name", "ViT-B/16"),
        image_resolution=m.get("image_resolution", 224),
        context_length=m.get("context_length", info["context_length"]),
        tokenizer_name=m.get("tokenizer_name", info["tokenizer_name"]),
        use_masks=args.use_masks if args.use_masks is not None else m.get("use_masks", False),
        use_dense=m.get("w_dense", 1.0) > 0,
        use_cf_cap=m.get("w_dense_cap_cf", 1.0) > 0,
        use_translated=(m.get("w_translated", 0.0) > 0 or m.get("w_translated_consistency", 0.0) > 0),
        use_keywords=(args.use_keywords if args.use_keywords is not None
                      else m.get("use_keywords", True)),
        use_hard_negatives=m.get("use_hard_negatives", True),
        dense_max_sentences=d.get("dense_max_sentences", 5),
        hard_neg_per_image=d.get("hard_neg_per_image", 4),
        keyword_subsets=d.get("keyword_subsets", 2),
        keyword_negs=d.get("keyword_negs", 2),
        keyword_hard_negs=d.get("keyword_hard_negs", 1),
        keyword_hard_neg_swap=d.get("keyword_hard_neg_swap", 1),
        mask_subdir=d.get("mask_subdir", "masks"),
        max_regions_per_image=d.get("max_regions_per_image", 8),
        region_template=d.get("region_template", "{}"),
        crop_scale=tuple(d.get("crop_scale", (0.5, 1.0))),
        hflip_prob=d.get("hflip_prob", 0.0),
        row_group_cache=d.get("row_group_cache", 4),
    )


# ------------------------------------------------------------------- printing
def source_image(dataset, k: int) -> Image.Image:
    index = dataset.builder.index
    rec = index.row(int(dataset.indices[k]))
    return Image.open(io.BytesIO(rec["image"])).convert("RGB")


def show_raw_sample(dataset, k: int, show_image: bool) -> None:
    s = dataset[k]
    index = dataset.builder.index
    gi = int(dataset.indices[k])
    rec = index.row(gi)

    blk = index.blocks[index.block_of(gi)]
    hr(f"[raw sample {k}] {rec.get('img_name')}  (block {blk.name}, global row {gi})")
    print(f"  summary      : {s['summary']!r}")
    im = s["image"]
    print(f"  image        : {tuple(im.shape)} {fmt_tensor(im)}  (CLIP-stats normalised CHW)")

    if show_image:
        try:
            print(ascii_image(source_image(dataset, k)))
        except Exception as exc:  # pragma: no cover - preview is best-effort
            print(f"  (image preview unavailable: {exc})")

    print(f"  dense_text   : {s['dense_text'][:100]!r}{'...' if len(s['dense_text']) > 100 else ''}")
    print(f"  positives    : {len(s['dense'])} dense sentence(s)")
    for j, sent in enumerate(s["dense"]):
        print(f"      + [{j}] {sent}")
    if s["cf_cap"]:
        print(f"  cf paragraph : {s['cf_cap'][:100]!r}{'...' if len(s['cf_cap']) > 100 else ''}")
    if s["hard_negs"]:
        print(f"  hard negs    : {len(s['hard_negs'])}")
        for j, neg in enumerate(s["hard_negs"]):
            print(f"      - [{j}] {neg}")
    if s["translated"]:
        print(f"  translated   : {s['translated']!r}")
    if s["keywords"]:
        print(f"  keywords     : {s['keywords']}")

    if s["region_kws"]:
        print(f"  regions      : {len(s['region_kws'])}  cov {tuple(s['region_cov'].shape)}")
        for j, kw in enumerate(s["region_kws"]):
            cov = torch.as_tensor(s["region_cov"][j])
            cells = int((cov > 0).sum())
            print(f"      @ [{j}] {kw!r}  coverage mean={cov.mean():.3f} max={cov.max():.3f} "
                  f"cells={cells}/{cov.numel()}")


def show_batch(collator, samples) -> None:
    batch = collator(samples)
    B = len(samples)
    hr(f"[collated batch] {B} sample(s) -> {len(batch)} group(s)")

    print("  tensors")
    for key, val in batch.items():
        if key.endswith("_tokens"):
            n = val["input_ids"].shape[0]
            print(f"    {key:16s} {n} strings, input_ids={tuple(val['input_ids'].shape)} "
                  f"attention_mask={tuple(val['attention_mask'].shape)}")
        else:
            print(f"    {key:16s} {tuple(val.shape)}  {fmt_tensor(val)}")

    if "global_tokens" in batch:
        print("\n  global summaries")
        for j, txt in enumerate(decode_group(collator, batch["global_tokens"])):
            print(f"    [{j}] {txt}")

    if "translated_tokens" in batch:
        texts = decode_group(collator, batch["translated_tokens"])
        img = batch["translated_img"].tolist()
        print(f"\n  translated summaries ({len(texts)} rows; row -> image)")
        for j, txt in enumerate(texts):
            print(f"    [{j}] image {img[j]}: {txt}")

    if "cap_tokens" in batch:
        print(f"\n  dense captions ({decode_group(collator, batch['cap_tokens'])[0][:80]!r} ... "
              f"one per image)")
    if "cf_cap_tokens" in batch:
        n = batch["cf_cap_tokens"]["input_ids"].shape[0]
        t0 = decode_group(collator, batch["cf_cap_tokens"])[0]
        print(f"\n  cf paragraphs ({n} pure negatives): {t0[:80]!r} ...")

    if "dense_tokens" in batch:
        texts = decode_group(collator, batch["dense_tokens"])
        pos = batch["dense_pos"]
        neg = batch["dense_neg"]
        print(f"\n  dense sentences ({len(texts)} unique columns; "
              f"positives from dense_pos, cf negatives from dense_neg)")
        for u, txt in enumerate(texts):
            owners = [i for i in range(B) if bool(pos[i, u])]
            negs = [i for i in range(B) if bool(neg[i, u])]
            tag = []
            if owners:
                tag.append(f"+ {owners}")
            if negs:
                tag.append(f"- {negs}")
            if not tag:
                tag.append("(unused)")
            print(f"    [{u}] {'  '.join(tag):38s} {txt}")

    if "kw_tokens" in batch:
        texts = decode_group(collator, batch["kw_tokens"])
        pos, neg = batch["kw_pos"], batch["kw_neg"]
        print(f"\n  keywords ({len(texts)} unique strings; + positive / - negative per image)")
        for u, txt in enumerate(texts):
            owners = [i for i in range(B) if bool(pos[i, u])]
            negs = [i for i in range(B) if bool(neg[i, u])]
            tag = []
            if owners:
                tag.append(f"+ {owners}")
            if negs:
                tag.append(f"- {negs}")
            print(f"    [{u}] {'  '.join(tag):38s} {txt}")

    if "region_tokens" in batch:
        texts = decode_group(collator, batch["region_tokens"])
        cov, txt = batch["region_cov"], batch["region_txt"]
        print(f"\n  regions ({len(texts)} unique keyword(s); "
              f"grid {cov.shape[-1]}x{cov.shape[-1]})")
        for i in range(B):
            for k in range(txt.shape[1]):
                t = int(txt[i, k])
                if t < 0:
                    continue
                c = cov[i, k]
                print(f"    image {i}  @{k}  {texts[t]!r}  coverage mean={c.mean():.3f} "
                      f"cells={int((c > 0).sum())}/{c.numel()}")


# ----------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--data-dir", default=None, help="override data.data_dir from the config")
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--n-samples", type=int, default=2, help="raw samples to print in detail")
    ap.add_argument("--batch-size", type=int, default=4, help="samples collated into the printed batch")
    ap.add_argument("--use-masks", dest="use_masks", action="store_true", default=None,
                    help="force regions on")
    ap.add_argument("--no-masks", dest="use_masks", action="store_false",
                    help="force regions off")
    ap.add_argument("--use-keywords", dest="use_keywords", action="store_true", default=None,
                    help="force keyword groups on")
    ap.add_argument("--no-keywords", dest="use_keywords", action="store_false",
                    help="force keyword groups off")
    ap.add_argument("--no-image", dest="show_image", action="store_false", default=True,
                    help="skip the ASCII image preview")
    args = ap.parse_args()

    cfg = load_config(args.config)
    kw = datamodule_kwargs(cfg, args)
    if not kw["data_dir"] or not Path(kw["data_dir"]).exists():
        sys.exit(f"data_dir not found: {kw['data_dir']!r} (set data.data_dir or pass --data-dir)")

    hr(f"config {args.config}")
    for key in ("data_dir", "image_model_name", "image_resolution", "context_length",
                "use_masks", "use_dense", "use_cf_cap", "use_translated", "use_keywords",
                "use_hard_negatives", "batch_size"):
        print(f"  {key:20s} {kw[key]}")

    print("\nbuilding index / tokenizer ... (this scans the block parquets)")
    dm = CLIPDataModule(**kw)
    dm.setup()
    index = dm.index
    print(f"index: {len(index.blocks)} blocks, {len(index):,} rows, "
          f"{sum(b.num_row_groups for b in index.blocks):,} row groups")
    dataset = dm.train_dataset if args.split == "train" else dm.val_dataset
    print(f"{args.split} split: {len(dataset):,} samples; tokenizer "
          f"{kw['tokenizer_name']} (pad={dm.collator.tokenizer.pad_token!r})")

    n = min(args.n_samples, len(dataset))
    for k in range(n):
        show_raw_sample(dataset, k, args.show_image)

    m = min(args.batch_size, len(dataset))
    show_batch(dm.collator, [dataset[k] for k in range(m)])


if __name__ == "__main__":
    main()
