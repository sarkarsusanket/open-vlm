"""Deeper collapse diagnosis: where do the image embeddings lose rank, and is it stable across
rows/crops? Also checks the text side."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from model import load_clip_checkpoint_state_dict, build_model_from_state_dict  # noqa: E402
from reasoning_data import ReasoningDataset, ReasoningIndex  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
DIR = "/data/susanket/vlm/reasoning_captions"

sd = load_clip_checkpoint_state_dict(CKPT)
m = build_model_from_state_dict(sd, logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
m.eval()

# ---- singular value spectra of the projection layers
for name in ("visual.proj", "text_projection"):
    s = torch.linalg.svdvals(sd[name].float())
    print(f"{name}: top5 sv = {s[:5].tolist()}  rank-ish (sv>1e-3*max) = {(s > 1e-3 * s[0]).sum().item()}/{s.numel()}")

idx = ReasoningIndex(DIR, row_group_cache=2, verbose=False)
# spread-out sample across the 3 files
n = len(idx)
rows = np.array(sorted(set(int(x) for x in np.linspace(0, n - 1, 48))), dtype=np.int64)
ds = ReasoningDataset(idx, rows, image_resolution=224, train=False)
samples = [ds[i] for i in range(len(rows))]
B = len(samples)

imgs = torch.stack([s["image"] for s in samples]).float()
with torch.no_grad():
    img = F.normalize(m.encode_image(imgs), dim=-1)
    # intermediate probes: before proj (raw CLS after ln_post) vs after proj
    vis = m.visual
    x = vis.conv1(imgs)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([vis.class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device), x], dim=1)
    x = x + vis.positional_embedding
    x = vis.ln_pre(x)
    x = vis.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    cls_raw = F.normalize(vis.ln_post(x[:, 0]), dim=-1)

    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    g = [s["global"] for s in samples]
    caps = [c for s in samples for c in s["caps"]]
    e = tok(g, padding=True, truncation=True, max_length=77, return_tensors="pt")
    gemb = F.normalize(m.encode_text(e), dim=-1)
    e = tok(caps, padding=True, truncation=True, max_length=77, return_tensors="pt")
    cemb = F.normalize(m.encode_text(e), dim=-1)

def simstats(a, b, label):
    s = (a @ b.t())
    print(f"{label}: mean {s.mean():+.4f}  std {s.std():.4f}  min {s.min():+.4f}  max {s.max():+.4f}")

print(f"\nB={B} images (spread across all 3 files)")
simstats(img, img, "img <-> img (incl diag)")
off = img @ img.t()
off = off[~torch.eye(B, dtype=torch.bool)]
print(f"img <-> img (off-diag): mean {off.mean():+.4f} std {off.std():.4f} min {off.min():+.4f} max {off.max():+.4f}")
simstats(img, gemb, "img <-> global (incl diag)")
offg = img @ gemb.t()
offg = offg[~torch.eye(B, dtype=torch.bool)]
print(f"img <-> global (off-diag): mean {offg.mean():+.4f} std {offg.std():.4f}")
simstats(img, cemb, "img <-> caps (all)")
simstats(gemb, gemb, "global <-> global (incl diag)")
simstats(cemb, cemb, "cap <-> cap (incl diag)")
simstats(cls_raw, cls_raw, "raw CLS (pre-proj) img <-> img")

# per-image variance of the direction
mean_dir = img.mean(0)
print("\nimg mean-direction norm:", float(mean_dir.norm()))
print("per-image cos with mean direction:", [round(float((img[i] * mean_dir).sum()), 3) for i in range(0, B, 6)])
