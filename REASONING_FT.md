# Reasoning-caption fine-tune

> **Evaluation & results:** see [`REASONING_EVAL.md`](REASONING_EVAL.md) — the full
> before/after test battery (T0–T3), the inference-over-image MCQ, the rendered showcase
> images, and the interpretation.

Fine-tunes a trained CLIP (ViT-B/32) on the reasoning-captions parquets
(`/data/susanket/vlm/reasoning_captions/reasoning_pair_*.parquet`, ~3M rows:
image + `global_caption` + ~3 `reasoning_captions` `c_j` + ~3 `targets` `t_j`,
positionally paired).

## What is trained

- **Image tower: frozen.**
- **Text tower: last 50% of the 12 blocks unfrozen** (blocks 7–12) + the head
  (`ln_final`, `text_projection`, `logit_scale`, `logit_bias`). 19.2M / 151M params.
- Loss (SigLIP; the pairwise form makes the split exact — every non-listed pair is a
  negative):

  ```
  total = 0.1 * L(I, global)      # anti-drift regulariser (original captions)
        + 0.5 * L(I, {c_j})       # image <-> each reasoning caption
        + 0.5 * L(I, {t_j})       # image <-> each target
        + 1.0 * L({c_j}, {t_j})   # reasoning caption <-> its target
  ```

  Each `L` is the existing `MultiPositiveSigLIPLoss` over the in-batch bank.

## Files

| file | role |
|---|---|
| `src/reasoning_data.py` | index / dataset / collator / datamodule for the parquets |
| `src/reasoning_main.py` | Lightning module, freeze logic, training entry point |
| `src/config-reasoning.yaml` | config (weights, batch, data dir, trainer) |
| `src/tests/test_reasoning.py` | unit tests (7/7 passing) |
| `src/probe_geometry.py`, `src/probe_collapse.py` | embedding-geometry probes (used to diagnose the base ckpt) |

## Launch

```bash
cd src
CUDA_VISIBLE_DEVICES=1,2 nohup python3 reasoning_main.py \
  > /data/susanket/vlm/reasoning-finetune/train.log 2>&1 &
```

- Outputs land in `trainer.default_root_dir` (`/data/susanket/vlm/reasoning-finetune`):
  `lightning_logs/no_wandb/checkpoints/` (best-2 by val_loss + last), `metrics.csv`,
  `config-reasoning-latest.yaml`.
- Resume exactly (weights + optimizer + scheduler + epoch/step):
  `python reasoning_main.py --ckpt_path <run_dir>/lightning_logs/no_wandb/checkpoints/last.ckpt`
  (this Lightning version rejects `--trainer.ckpt_path`; use the top-level `--ckpt_path`).
- Useful overrides: `--data.batch_size 128` (VRAM), `--trainer.limit_train_batches 100`
  (quick check), `--use_wandb` (W&B logging), `--model.w_global 0.0` (ablations),
  `--model.text_unfreeze_fraction 0.25`.

## WARNING: the base checkpoint is collapsed

`/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/epoch=12-step=13572.ckpt`
(the only checkpoint under that path) was probed on 48 visually distinct
scenes (`probe_collapse.py`):

- image embeddings: pairwise cos **0.90** (0.90 even before `visual.proj`) — all images
  collapse to one direction;
- text embeddings: cos 0.64–0.80 across different captions — also clustered;
- cross-modal: `cos(img_i, its own caption) ≈ -0.04` — the model's own trained positive
  pairs are *not* aligned (logit ≈ -10 ≈ the learned bias, scale ≈ 99);
- weights themselves are healthy (no zero blocks, sane norms) → a training failure mode,
  not corruption. That run had every anti-collapse regulariser off
  (`w_uniform: 0.0`, `w_silhouette: 0.0`).

Consequence: with the image tower frozen, only the `c_j <-> t_j` (text-only) term of the
loss can actually learn; the I↔c / I↔t / I↔global terms pull one constant image vector
toward the caption cloud. If the goal is image-conditioned retrieval, start from the
official OpenAI ViT-B/32 weights instead (same recipe, healthy base) — everything here
only needs `--model.init_ckpt_path <official .pt or a healthy ckpt>`.

## Related: the caption-generation runs that were stopped

`generate_reasoning_captions.py` runs A/B (blocks 01,03,06,08 / 02,07,09,10) were killed
on 2026-12-14 to free GPUs 1–2. They are resumable: progress lives in
`reasoning_*.progress.jsonl` next to the outputs and finished rows are skipped on
restart. The `launch_block_11.sh` watcher (which would have auto-started block_11 on GPU 2)
was also stopped.
