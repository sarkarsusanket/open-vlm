"""Showcase retrieval: top-5 text -> image-pair retrievals from the final ST-CLIP.

Loads the final model, encodes the FULL val split (2,523 pairs / 5,299 unique
captions) once, retrieves the top-5 pairs for every caption, then selects a
diverse set of strong queries (unambiguous caption, descriptive text, correct
pair ranked in the top-3) and writes showcase.json for the renderer.

Usage:  CUDA_VISIBLE_DEVICES=2 python scripts/showcase_retrieval.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from ste import SpatioTemporalEncoder          # noqa: E402
from ste_clip import STCLIP, load_base_clip    # noqa: E402

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
FINAL = "/data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope/final/ste_clip_state.pt"
DATA_ROOT = Path("/data/susanket/change-detect")
OUT_DIR = Path("/data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope/retrieval_samples")

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
TOPK = 5


def load_rows(root: Path, split: str):
    """Captioning rows of a split, keeping ALL original fields (id, dataset,
    changeflag, image paths, captions)."""
    rows = []
    for line in open(root / "unified" / f"{split}.jsonl"):
        r = json.loads(line)
        if r.get("task") != "captioning":
            continue
        pre, post = r.get("pre_image"), r.get("post_image")
        caps = [c.strip() for c in (r.get("answers") or []) if isinstance(c, str) and c.strip()]
        if not caps and r.get("answer"):
            caps = [r["answer"].strip()]
        if not (pre and post and caps and (root / pre).is_file() and (root / post).is_file()):
            continue
        r["captions"] = caps[:5]
        rows.append(r)
    return rows


def load_img_t(path: Path, res: int = 224) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    if im.size != (res, res):
        im = im.resize((res, res), Image.Resampling.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def build_model() -> STCLIP:
    state = torch.load(FINAL, map_location="cpu", weights_only=True)
    m = state["meta"]
    base = load_base_clip(CKPT)
    base.load_state_dict(state["base"], strict=True)
    ste = SpatioTemporalEncoder(width=m["ste_width"], layers=m["ste_layers"],
                                heads=m["ste_heads"], mlp_mult=4)
    ste.load_state_dict(state["ste"], strict=True)
    return STCLIP(base, ste, train_frac=m["train_frac"]).eval().cuda()


THEMES = {
    "building": ["building", "house", "roof", "structure", "warehouse", "shed", "tower", "wall", "apartment"],
    "road": ["road", "lane", "street", "highway", "path", "drive", "bridge", "intersection", "track", "railway", "rail"],
    "water": ["water", "pond", "lake", "river", "channel", "reservoir", "swimming pool", "pool", "canal", "flood"],
    "field": ["field", "farm", "crop", "grass", "farmland", "soil", "bare land", "cleared"],
    "vegetation": ["tree", "forest", "vegetation", "shrub", "garden", "plant", "greenery"],
    "vehicle": ["car", "vehicle", "truck", "parking", "train", "ship", "boat"],
}


def theme_of(cap: str) -> str:
    c = cap.lower()
    for name, kws in THEMES.items():
        if any(k in c for k in kws):
            return name
    return "other"


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = build_model()
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    rows = load_rows(DATA_ROOT, "val")
    N = len(rows)
    print(f"val rows: {N}")

    # unique caption bank
    table, uniq, cap_pairs = {}, [], []
    for i, r in enumerate(rows):
        for c in r["captions"]:
            if c not in table:
                table[c] = len(uniq)
                uniq.append(c)
                cap_pairs.append([i])
            else:
                cap_pairs[table[c]].append(i)
    T = len(uniq)
    freq = np.array([len(v) for v in cap_pairs])
    print(f"unique captions: {T}  (freq==1: {(freq == 1).sum()})")

    # ---- encode captions (global bank)
    txt_chunks = []
    with torch.no_grad():
        for i in range(0, T, 512):
            ch = uniq[i:i + 512]
            enc = tok(ch, padding=True, truncation=True, max_length=77, return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = F.normalize(model.encode_text(enc["input_ids"].to(dev),
                                                  enc["attention_mask"].to(dev)), dim=-1)
            txt_chunks.append(t.float().cpu())
    txt = torch.cat(txt_chunks, 0)                                   # (T, 512)

    # ---- encode all val pairs
    img_chunks = []
    with torch.no_grad():
        for i in range(0, N, 64):
            ch = rows[i:i + 64]
            pre = torch.stack([load_img_t(DATA_ROOT / r["pre_image"]) for r in ch]).to(dev)
            post = torch.stack([load_img_t(DATA_ROOT / r["post_image"]) for r in ch]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = F.normalize(model.encode_image_pair(pre, post), dim=-1)
            img_chunks.append(e.float().cpu())
    img = torch.cat(img_chunks, 0)                                    # (N, 512)

    # ---- retrieve (t2i)
    sims = txt @ img.T                                                # (T, N)
    topk_idx = sims.topk(TOPK, dim=1).indices
    topk_sim = sims.topk(TOPK, dim=1).values

    # ---- "change" candidate queries (unambiguous caption: exactly one correct pair)
    cands = []
    for c in range(T):
        if freq[c] != 1:
            continue
        cap = uniq[c]
        if len(cap) < 25:
            continue
        p = cap_pairs[c][0]
        r = rows[p]
        order = topk_idx[c].tolist()
        rank = order.index(p) + 1 if p in order else 999
        if rank > 3:
            continue
        cands.append({
            "kind": "change",
            "cap": cap,
            "pair": p,
            "id": r["id"],
            "dataset": r["dataset"],
            "changeflag": r.get("changeflag"),
            "theme": theme_of(cap),
            "rank": rank,
            "margin": float(topk_sim[c][rank - 1] - topk_sim[c][-1]),
            "top5": [
                {
                    "pair": int(j), "id": rows[j]["id"], "dataset": rows[j]["dataset"],
                    "changeflag": rows[j].get("changeflag"),
                    "caption": rows[j]["captions"][0],
                    "sim": float(sims[c, j].item()),
                    "correct": bool(j == p),
                }
                for j in order
            ],
        })

    # ---- "no-change" candidate queries (shared boilerplate captions; the correct
    #      answer is ANY no-change pair, so we show the top-5 and their no-change rate)
    nc_cands = []
    for c in range(T):
        pids = cap_pairs[c]
        if not all(rows[j].get("changeflag") == 0 for j in pids):
            continue
        cap = uniq[c]
        if len(cap) < 12:
            continue
        order = topk_idx[c].tolist()
        nc_frac = sum(1 for j in order if rows[j].get("changeflag") == 0) / len(order)
        if nc_frac < 0.8:
            continue
        nc_cands.append({
            "kind": "nochange",
            "cap": cap,
            "n_correct": len(pids),
            "rank": None,
            "margin": float(topk_sim[c][0] - topk_sim[c][-1]),
            "nc_frac": nc_frac,
            "top5": [
                {
                    "pair": int(j), "id": rows[j]["id"], "dataset": rows[j]["dataset"],
                    "changeflag": rows[j].get("changeflag"),
                    "caption": rows[j]["captions"][0],
                    "sim": float(sims[c, j].item()),
                    "correct": bool(rows[j].get("changeflag") == 0),
                }
                for j in order
            ],
        })
    nc_cands.sort(key=lambda x: (-x["nc_frac"], -x["margin"], -len(x["cap"])))

    print(f"\nchange candidates (freq==1, len>=25, rank<=3): {len(cands)}")
    print(f"  by rank: {dict(Counter(c['rank'] for c in cands))}  "
          f"by dataset: {dict(Counter(c['dataset'] for c in cands))}")
    print(f"no-change candidates (>=4/5 top-k no-change): {len(nc_cands)}")
    for c in nc_cands[:4]:
        print(f"  {c['cap']!r}  top5 no-change={int(c['nc_frac']*5)}/5  "
              f"({c['n_correct']} correct pairs in bank)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # full pool, for offline re-selection / inspection
    (OUT_DIR / "all_candidates.json").write_text(json.dumps(
        {"bank": {"pairs": N, "captions": T},
         "change_candidates": cands, "nochange_candidates": nc_cands}, indent=1))

    # ---- final diverse pick: ~10 change (diverse themes/datasets, no duplicate
    #      base scenes) + 2 no-change
    def base_id(i: str) -> str:
        """Collapse SECOND-CC scene variants (01781_0_0, 01781_0_0_random_augment -> 01781);
        LEVIR-CC pair ids are already unique."""
        import re
        b = i.rsplit("/", 1)[-1].replace("_random_augment", "")
        m = re.match(r"^(\d+)_\d+_\d+$", b)
        return m.group(1) if m else b

    picked, seen_scenes, theme_cnt, ds_cnt = [], set(), Counter(), Counter()
    cands = sorted(cands, key=lambda x: (x["rank"], -x["margin"], -len(x["cap"])))
    for c in cands:
        if len(picked) >= 10:
            break
        th = theme_of(c["cap"])
        if theme_cnt[th] >= 3 or ds_cnt[c["dataset"]] >= 7:
            continue
        if base_id(c["id"]) in seen_scenes:
            continue
        picked.append(c)
        seen_scenes.add(base_id(c["id"]))
        theme_cnt[th] += 1
        ds_cnt[c["dataset"]] += 1
    for c in cands:  # relax diversity constraints if short
        if len(picked) >= 10:
            break
        if c not in picked:
            picked.append(c)
            seen_scenes.add(base_id(c["id"]))
    picked += nc_cands[:2]

    print(f"\npicked {len(picked)} showcase queries:")
    for i, c in enumerate(picked, 1):
        extra = f"rank {c['rank']}" if c["kind"] == "change" else f"nochange {int(c['nc_frac']*5)}/5"
        print(f"  {i:2d}. [{extra}] ({c.get('dataset', c['top5'][0]['dataset'])}, {c.get('theme', 'no-change')}) {c['cap'][:64]!r}")

    out = {
        "model": FINAL,
        "bank": {"pairs": N, "captions": T},
        "topk": TOPK,
        "samples": picked,
    }
    (OUT_DIR / "showcase.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT_DIR / 'showcase.json'} (+ all_candidates.json)")


if __name__ == "__main__":
    main()
