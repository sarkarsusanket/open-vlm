"""Evaluate a trained ST-CLIP on the full validation split.

Loads the final state (or a Lightning ckpt), encodes every val pair and every
val caption once, and reports SigLIP val loss + global-bank recall@1/5 (both
directions). Global-bank recall (N val captions) is the honest retrieval metric;
the in-batch recalls logged during training understate it.

Usage:
    python scripts/eval_ste_clip.py [--state final/ste_clip_state.pt] [--batch 64]
"""
import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from ste import SpatioTemporalEncoder                      # noqa: E402
from ste_clip import STCLIP, load_base_clip                # noqa: E402
from ste_data import PairCollator, ChangeCaptionDataset, load_captioning_rows  # noqa: E402
from loss import build_pair_loss                           # noqa: E402
from transformers import AutoTokenizer                     # noqa: E402

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
RUN = Path("/data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope")
DATA_ROOT = "/data/susanket/change-detect"


def build_model(state_path: Path) -> STCLIP:
    """Load either the flat final state ({"base":..,"ste":..,"meta":..}) or a
    Lightning ckpt (state_dict keys model.base.* / model.ste.*)."""
    raw = torch.load(state_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "base" in raw and "ste" in raw:
        base_sd, ste_sd, m = raw["base"], raw["ste"], raw.get("meta", {})
    else:
        sd = raw.get("state_dict", raw)
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        base_sd = {k[len("base."):]: v for k, v in sd.items() if k.startswith("base.")}
        ste_sd = {k[len("ste."):]: v for k, v in sd.items() if k.startswith("ste.")}
        m = {}
    base = load_base_clip(CKPT)
    base.load_state_dict(base_sd, strict=True)
    ste = SpatioTemporalEncoder(width=m.get("ste_width", 512), layers=m.get("ste_layers", 4),
                                heads=m.get("ste_heads", 8), mlp_mult=4)
    ste.load_state_dict(ste_sd, strict=True)
    return STCLIP(base, ste, train_frac=m.get("train_frac", 0.5)).eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=str(RUN / "final" / "ste_clip_state.pt"))
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    model = build_model(Path(args.state)).cuda()
    pair_loss = build_pair_loss("siglip")

    rows = load_captioning_rows(Path(DATA_ROOT), "val", 5)
    ds = ChangeCaptionDataset(rows, Path(DATA_ROOT), 224)
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    coll = PairCollator(tok, 77)

    dev = torch.device("cuda")
    table = {}
    uniq = []
    for s in rows:
        for c in s["captions"]:
            if c not in table:
                table[c] = len(uniq)
                uniq.append(c)

    def chunks(seq, n):
        for i in range(0, len(seq), n):
            yield seq[i:i + n]

    # one GLOBAL caption bank (stronger negatives than in-batch)
    txt_chunks = []
    for ch in chunks(uniq, args.batch * 4):
        enc = tok(ch, padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = F.normalize(model.encode_text(enc["input_ids"].to(dev),
                                             enc["attention_mask"].to(dev)), dim=-1)
        txt_chunks.append(t.float().cpu())
    txt = torch.cat(txt_chunks, 0)                     # (T, 512)

    img_all = []
    idx = list(range(len(ds)))
    for ch in chunks(idx, args.batch):
        batch = coll([ds[i] for i in ch])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = F.normalize(model.encode_image_pair(batch["pre"].to(dev),
                                                      batch["post"].to(dev)), dim=-1)
        img_all.append(img.float().cpu())
    img = torch.cat(img_all, 0)                         # (N, 512)

    pos = torch.zeros(len(rows), len(uniq), dtype=torch.bool)
    for i, s in enumerate(rows):
        for c in s["captions"]:
            pos[i, table[c]] = True
    print(f"\nglobal val loss (N={len(rows)}, T={len(uniq)}): "
          f"{pair_loss(model.logits(img.to(dev).bfloat16(), txt.to(dev).bfloat16()), pos.to(dev)).item():.4f}",
          flush=True)

    # global-bank retrieval
    sims = img @ txt.t()                               # (N, T)
    for k in (1, 5):
        i2t = pos.gather(1, sims.topk(k, dim=1).indices).any(1).float().mean().item()
        t2i = pos.t().gather(1, sims.t().topk(k, dim=1).indices).any(1).float().mean().item()
        print(f"global recall@{k}:  i2t={i2t:.4f}  t2i={t2i:.4f}")

    # per-dataset i2t recall@1
    from collections import defaultdict
    top1 = sims.argmax(1)
    by_ds = defaultdict(list)
    for i, s in enumerate(rows):
        hit = bool(pos[i, top1[i]].item())
        by_ds[s["dataset"]].append(hit)
    print("\nper-dataset recall@1 (i2t):")
    for d, hits in sorted(by_ds.items()):
        print(f"  {d:16s} {sum(hits)/len(hits):.4f}  (n={len(hits)})")
    print("\nN val pairs:", len(rows), " T unique captions:", len(uniq))


if __name__ == "__main__":
    main()
