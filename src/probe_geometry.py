"""Probe the trained checkpoint's embedding geometry on real reasoning-captions rows."""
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

idx = ReasoningIndex(DIR, row_group_cache=1, verbose=False)
ds = ReasoningDataset(idx, np.array([0, 1, 2, 3], dtype=np.int64), image_resolution=224, train=False)
samples = [ds[i] for i in range(4)]
B = len(samples)

imgs = torch.stack([s["image"] for s in samples]).float()
img = F.normalize(m.encode_image(imgs), dim=-1)
print("img norm ok:", img.norm(dim=-1).tolist())

tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def enc(texts):
    e = tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    return F.normalize(m.encode_text({"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]}), dim=-1)

g = enc([s["global"] for s in samples])
caps, tgts, ci, cj = [], [], [], []
for i, s in enumerate(samples):
    for j, (c, t) in enumerate(zip(s["caps"], s["targets"])):
        caps.append(c); tgts.append(t); ci.append(i); cj.append(j)
c = enc(caps); t = enc(tgts)
U = len(caps)

print(f"B={B} U={U}")
print("\ncos(img_i, global_i)      :", [round(float((img[i] * g[i]).sum()), 4) for i in range(B)])
print("cos(img_i, global_j!=i)   :", [round(float((img[i] * g[j]).sum()), 4) for i in range(B) for j in range(B) if i != j])
print("cos(img_i, img_j!=i)      :", [round(float((img[i] * img[j]).sum()), 4) for i in range(B) for j in range(B) if i != j])
print("cos(global_i, global_j!=i):", [round(float((g[i] * g[j]).sum()), 4) for i in range(B) for j in range(B) if i != j])
print("\ncos(img_i, own caps)      :", [round(float((img[ci[k]] * c[k]).sum()), 4) for k in range(U)])
print("cos(img_i, other caps)    :", [round(float((img[i] * c[k]).sum()), 4) for i in range(B) for k in range(U) if ci[k] != i])
print("cos(cap, own target)      :", [round(float((c[k] * t[k]).sum()), 4) for k in range(U)])
print("cos(cap, other targets)   :", [round(float((c[k] * t[l]).sum()), 4) for k in range(U) for l in range(U) if (ci[k], cj[k]) != (ci[l], cj[l])][:12])
print("\ncos distribution stats:")
allc = F.normalize(torch.cat([img, g, c, t]), dim=-1)
sim = allc @ allc.t()
off = sim[~torch.eye(len(allc), dtype=torch.bool)]
print("  off-diag sim: min %.3f  mean %.3f  max %.3f" % (float(off.min()), float(off.mean()), float(off.max())))
