# ST-CLIP: bi-temporal change-captioning CLIP with a 3D-RoPE spatio-temporal encoder

Trained 2026-12-14 on GPUs 1+2 (2×H100, DDP, bf16).

## What it is

A drop-in CLIP model whose image side is a **pair** (before, after) instead of a
single image. The text side is a change caption. The model was warm-started from
the 12-epoch OpenAI-CLIP fine-tune (ViT-B/32, SigLIP, 512-d joint space) and
extended with a spatio-temporal encoder (STE).

```
before ──► ViT-B/32 ──► (CLS_b, 49 patches) ─┐
                                              ├─► STE (3D RoPE, 4 layers) ─► readout = image embedding
after  ──► ViT-B/32 ──► (CLS_a, 49 patches) ─┘
caption ─► text tower ──► EOS-pooled ────────────────────────────► text embedding
                            SigLIP multi-positive contrastive loss (in-batch negatives)
```

* **STE**: 4 pre-LN transformer blocks, 512-d, 8 heads, on the sequence
  `[readout, CLS_b, P_b (7×7), CLS_a, P_a (7×7)]` (101 tokens). The readout token
  (positioned at the volume centre) is the bi-temporal CLS — the only STE output
  used for the CLIP loss; the patch tokens provide spatio-temporal context.
* **3D RoPE**: each head (64-d) is split into three even groups (22/22/20) and
  rotated with standard 1D RoPE frequencies for the (t, h, w) coordinates
  (t ∈ {0,1} the time step, h,w the 7×7 grid). Attention is therefore
  relative-position aware in time and both spatial axes.
* **Freeze rule** (per request): only the **last 50% of the transformer blocks**
  in each tower are trainable (blocks 6–11 of 12 in both towers) + the whole STE.
  Conv1, embeddings, first-half blocks, ln_post/proj (vision), ln_final/text_projection
  (text) are frozen. `logit_scale`/`logit_bias` stay trainable (SigLIP calibration).
* **Data**: the unified captioning split of `/data/susanket/change-detect` —
  50,627 train pairs / 2,523 val pairs (LEVIR-CC 5 captions/pair, SECOND-CC ~5,
  ChangeChat-105k 1). All captions of a pair are multi-positives (de-duplicated
  across the batch).
* **Recipe**: AdamW, lr 1e-4 (STE) / 1e-5 (towers & SigLIP scalars),
  wd 0.1 (no decay on norms/biases/readout), 300-step warmup + cosine to 2%,
  grad clip 1.0, batch 384/GPU × 2 GPUs = 768 effective, 40 epochs ≈ 2,600 steps,
  bf16-mixed, TF32.

## Files

```
src/ste.py           3D RoPE + SpatioTemporalEncoder (standalone, no CLIP deps)
src/ste_clip.py      STCLIP model, checkpoint loader, last-50% freeze logic
src/ste_data.py      unified-JSONL pair+caption datamodule
src/ste_main.py      Lightning module + trainer (this run)
scripts/train_ste_clip.sh   relaunch entry point (pinned to GPUs 1,2)

OUTPUT: /data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope/
  checkpoints/  last.ckpt + best-3 by val_loss (Lightning format)
  final/        ste_clip_state.pt — {"base": <base state dict>, "ste": <STE state dict>, "meta": {...}}
  lightning_logs/  CSV metrics (losses, recalls, lrs)
```

## Loading the trained model

```python
import torch
from src.ste import SpatioTemporalEncoder
from src.ste_clip import STCLIP, load_base_clip

state = torch.load(".../final/ste_clip_state.pt", map_location="cpu", weights_only=True)
m = state["meta"]
base = load_base_clip("/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt")
ste = SpatioTemporalEncoder(width=m["ste_width"], layers=m["ste_layers"], heads=m["ste_heads"])
ste.load_state_dict(state["ste"])
base.load_state_dict(state["base"], strict=True)
model = STCLIP(base, ste, train_frac=m["train_frac"]).eval().cuda()

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    img = model.encode_image_pair(before, after)   # (B, 512), L2-normalise for cosine
    txt = model.encode_text(token_ids, attention_mask)
    logits = model.logits(F.normalize(img, -1), F.normalize(txt, -1))
```

## Hyperparameters (this run)

| | |
|---|---|
| base ckpt | `OpenCLIP-finetune-12epoch/.../epoch=12-step=13572.ckpt` (ViT-B/32, SigLIP) |
| STE | 4 layers × 512-d × 8 heads × 4× MLP (12.6 M params) |
| trainable | 74.0 M / 163.9 M total (towers last-6/12 blocks + STE + 2 scalars) |
| batch | 384 × 2 GPUs (effective 768) |
| steps | ~2,600 (40 epochs × 66) |
| loss | SigLIP multi-positive (base logit_scale/bias continued) |
