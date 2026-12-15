"""Free-text query showcase: made-up text queries (NOT from the caption bank) ->
top-5 retrieved image pairs from the full val bank, using the final ST-CLIP.

Usage:  CUDA_VISIBLE_DEVICES=2 python scripts/showcase_free_queries.py
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from ste import SpatioTemporalEncoder          # noqa: E402
from ste_clip import STCLIP, load_base_clip    # noqa: E402
from showcase_retrieval import DATA_ROOT, OUT_DIR, load_rows, load_img_t  # noqa: E402

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
FINAL = "/data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope/final/ste_clip_state.pt"
TOPK = 5

QUERIES = [
    "new buildings",
    "a road was built",
    "trees were cut down",
    "a house with a swimming pool",
    "a parking lot appeared",
    "new houses near a forest",
    "a bridge over water",
    "a highway through fields",
    "a lake or pond appeared",
    "warehouses were built",
    "empty land was developed",
    "no changes at all",
]


def build_model() -> STCLIP:
    state = torch.load(FINAL, map_location="cpu", weights_only=True)
    m = state["meta"]
    base = load_base_clip(CKPT)
    base.load_state_dict(state["base"], strict=True)
    ste = SpatioTemporalEncoder(width=m["ste_width"], layers=m["ste_layers"],
                                heads=m["ste_heads"], mlp_mult=4)
    ste.load_state_dict(state["ste"], strict=True)
    return STCLIP(base, ste, train_frac=m["train_frac"]).eval().cuda()


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = build_model()
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    rows = load_rows(DATA_ROOT, "val")
    N = len(rows)
    print(f"val pairs: {N}")

    # encode all val pairs once
    img = []
    with torch.no_grad():
        for i in range(0, N, 64):
            ch = rows[i:i + 64]
            pre = torch.stack([load_img_t(DATA_ROOT / r["pre_image"]) for r in ch]).to(dev)
            post = torch.stack([load_img_t(DATA_ROOT / r["post_image"]) for r in ch]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = F.normalize(model.encode_image_pair(pre, post), dim=-1)
            img.append(e.float().cpu())
    img = torch.cat(img, 0)                                          # (N, 512)

    # encode the free-text queries
    enc = tok(QUERIES, padding=True, truncation=True, max_length=77, return_tensors="pt")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        q = F.normalize(model.encode_text(enc["input_ids"].to(dev),
                                         enc["attention_mask"].to(dev)), dim=-1)
    q = q.float().cpu()                                              # (Q, 512)

    sims = q @ img.T                                                 # (Q, N)
    topk_idx = sims.topk(TOPK, dim=1).indices
    topk_sim = sims.topk(TOPK, dim=1).values

    out = {
        "bank": {"pairs": N},
        "results": [
            {
                "query": QUERIES[i],
                "top5": [
                    {
                        "pair": int(j), "id": rows[j]["id"], "dataset": rows[j]["dataset"],
                        "changeflag": rows[j].get("changeflag"),
                        "caption": rows[j]["captions"][0],
                        "sim": float(topk_sim[i, k].item()),
                        "pre_image": rows[j]["pre_image"], "post_image": rows[j]["post_image"],
                    }
                    for k, j in enumerate(topk_idx[i].tolist())
                ],
            }
            for i in range(len(QUERIES))
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "free_queries.json").write_text(json.dumps(out, indent=1))

    for i, r in enumerate(out["results"], 1):
        print(f"\n{i:2d}. {r['query']!r}")
        for t in r["top5"]:
            print(f"     {t['sim']:+.4f}  {t['id'][:36]:36s} {t['caption'][:52]!r}")
    print(f"\nwrote {OUT_DIR / 'free_queries.json'}")


if __name__ == "__main__":
    main()
