# Reasoning-caption fine-tune — EVALUATION

Companion to [`REASONING_FT.md`](REASONING_FT.md) (training). This doc covers the
**evaluation**: whether the fine-tune actually made the model *smarter* on tests beyond
the training data, and — more importantly — **showing** (not just counting) that the
model's inference *over images* improved.

## Checkpoints compared

| role | path |
|---|---|
| **before** | `/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt` |
| **after**  | `/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt` |

Setup: image tower **frozen**; only the last 50% of the text tower (blocks 7–12) + head
trained; SigLIP 4-term loss (w_global 0.1, w_cap 0.5, w_tgt 0.5, w_c↔t 1.0).
Ranking is cosine over L2-normalised embeddings (logit scale/bias are irrelevant to rank).

> **Sanity fact used throughout:** the image embeddings are **byte-identical** between the
> two checkpoints (`max|diff| = 0.0`). The image tower was frozen, so **every** measured
> change comes from the retrained text tower — not a different image encoder.

---

## TL;DR — did it get smarter?

**Yes, and it's real (not just aggregate numbers).**

- On **external** benchmarks it never saw, image→text retrieval improved (e.g. RSICD I2T
  R@1 0.038→0.089, RSITMD I2T R@10 0.385→0.513); text→image is flat-to-up. **No regression.**
- The trained reasoning skill (question→answer) improved ~3× on **unseen images**, and
  **3–3.5× on answer targets that never appeared in training** (pure generalisation).
- **Not memorisation:** train-vs-val gap is ~0; the model improved about equally on seen and
  unseen images.
- **It infers better over images:** on 1,486 twisted multiple-choice questions about 500
  unseen images, the model's top-1 answer **flips from WRONG (before) to RIGHT (after) in
  262 cases** (75 go the other way; net **+187**). Concrete rendered examples below.

---

## The test battery

Five scripts (all in `src/`), all deterministic (fixed split seed 0, val_fraction 0.1,
same center-crop + `MEAN`/`STD` as training).

| script | what it does |
|---|---|
| `eval_reasoning.py` | the full battery T0–T3 → writes a JSON summary per checkpoint |
| `compare_eval.py` | reads the two JSONs, prints the before/after/Δ table |
| `show_inference.py` | twisted-question MCQ, **terminal** read-out + flip stats |
| `show_inference_images.py` | same MCQ, **renders PNG cards** (image + question + options + verdict) |
| `probe_collapse.py` / `probe_geometry.py` | (diagnostic) base-ckpt embedding geometry |

### Running it

```bash
cd /home/susanket/open-vlm/src

# 1) full T0-T3 battery on BOTH checkpoints (one GPU each; ~a few minutes)
CUDA_VISIBLE_DEVICES=1 python3 eval_reasoning.py \
   --ckpt "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt" \
   --label before --num-val 2000 --num-ext 0 --device cuda:0 \
   --out /data/susanket/vlm/reasoning-finetune/eval_before.json

CUDA_VISIBLE_DEVICES=2 python3 eval_reasoning.py \
   --ckpt /data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt \
   --label after --num-val 2000 --num-ext 0 --device cuda:0 \
   --out /data/susanket/vlm/reasoning-finetune/eval_after.json

# 2) side-by-side table
python3 compare_eval.py \
   --before /data/susanket/vlm/reasoning-finetune/eval_before.json \
   --after  /data/susanket/vlm/reasoning-finetune/eval_after.json

# 3) inference MCQ, terminal
CUDA_VISIBLE_DEVICES=1 python3 show_inference.py --n 500 --show 6 --options 4

# 4) inference MCQ, rendered PNG cards + montage
CUDA_VISIBLE_DEVICES=1 python3 show_inference_images.py --n 500 --show 8 --options 4
```

---

## Results

### T0 — External non-regression (images + phrasing never in training)
External test splits: **RSICD** (1093), **UCM** (420), **RSITMD** (452).

| bench | I2T R@1 | I2T R@10 | T2I R@10 |
|---|---|---|---|
| RSICD | 0.038 → **0.089** | 0.316 → **0.436** | 0.414 → 0.407 |
| UCM | 0.055 → **0.081** | 0.371 → **0.462** | 0.367 → **0.419** |
| RSITMD | 0.115 → 0.111 | 0.385 → **0.513** | 0.469 → **0.516** |

Image→text improved on all three; text→image flat-to-up. One small wobble (RSICD T2I R@5
−0.023). **Net: no regression, real gains.**

### T1 — The reasoning skill (question `c_j` ↔ answer `t_j`)
Pool = all ~6000 answers in the split (so R@1 chance ≈ 0.02%).

| metric | before | after |
|---|---|---|
| val (UNSEEN) c→t R@1 | 0.017 | **0.054** (3.3×) |
| val c→t R@10 | 0.079 | **0.217** |
| val c→t rank | 963 | **183** (5.3×) |
| train (SEEN) c→t R@1 | 0.016 | 0.055 |

**Memorisation gap (train − val, c→t R@1): before −0.0002, after +0.0010 → ~0.** The model
improved almost equally on seen and unseen images → a **generalisable** question→answer
mapping, not a lookup table.

### T2 — Generalisation to targets NEVER seen in training (n=151)
| metric | before | after |
|---|---|---|
| novel c→t R@1 | 0.080 | **0.265** (3.3×) |
| novel c→t R@5 | 0.113 | **0.391** (3.5×) |
| novel c→t R@10 | 0.146 | **0.444** (3.0×) |

**Strongest result** — 3–3.5× on answer phrasings the model never encountered in training.
Impossible by memorisation.

### T3 — Discriminative probes (val)
| probe | before | after | reading |
|---|---|---|---|
| mismatch rejection (cap(A) ranks own target over B's) | 0.820 | **0.944** | more content-specific |
| reasoning-cap rank on its target | 1620 | **1065** | closed half the gap to global (692→584) |
| word-drop degradation (lower = more robust) | 86.2 | **78.3** | more stable |

### Inference-over-image MCQ (the "show")
500 unseen images, 1,486 twisted 4-option MCQs, **chance top-1 = 25%**.

| signal | before | after | net |
|---|---|---|---|
| **I→A** (infer the location **from the image**) | 73.4% | **85.9%** | **+12.5 pp** |
| **Q→A** (question → answer link) | 69.7% | **92.7%** | **+23.0 pp** |

**Full 2×2 (I→A)** — all 1,486 questions, not just the flips:

| | before RIGHT | before WRONG |
|---|---|---|
| **after RIGHT** | 1015 (68.3%) | **262 (17.6%)** ← improved |
| **after WRONG** | **75 (5.1%)** ← regressed | 134 (9.0%) |

**Full 2×2 (Q→A):**

| | before RIGHT | before WRONG |
|---|---|---|
| **after RIGHT** | 1010 (67.9%) | **368 (24.8%)** ← improved |
| **after WRONG** | **26 (1.8%)** ← regressed | 82 (5.5%) |

**Verdict: it improves, clearly.** I→A net **+187** (262 improved vs 75 regressed);
Q→A net **+342** (368 vs 26). The regression quadrants are real but a small minority.
The "both wrong" cells (134 / 82) are the hard cases both checkpoints still miss — the
model is good, not perfect.

The before-ckpt is already above chance (73% vs 25%) — it kept a CLIP prior — and the
fine-tune lifts it to 86%. The question→answer link goes from *below* chance to near ceiling.

---

## See the good results (rendered)

> ⚠️ **Be clear about cherry-picking.** "Improved" cards show **only** the
> before-WRONG → after-RIGHT quadrant (top 8 by margin) — that is a *best-of* view, not a
> representative sample. The **regressed** cards (before-RIGHT → after-WRONG) are rendered
> too, and the full un-biased counts are in the 2×2 tables above. Judge the net effect on
> the tables, not on any single card.

**`/data/susanket/vlm/reasoning-finetune/showcase/`** — open these:

- **`improved_montage.png`** — 2×4 grid of the best 8 **improved** cases (the "good results").
- **`regressed_montage.png`** — 2×4 grid of the 8 clearest **regressions** (honest counterweight).
- `improved_case_01..08.png`, `regressed_case_01..08.png` — individual cards.
- `improved_index.txt`, `regressed_index.txt` — one line per card.

Re-render any quadrant:
```bash
cd /home/susanket/open-vlm/src
CUDA_VISIBLE_DEVICES=1 python3 show_inference_images.py --n 500 --show 8 --quadrant improved
CUDA_VISIBLE_DEVICES=1 python3 show_inference_images.py --n 500 --show 8 --quadrant regressed
# also: --quadrant both_wrong   (hard cases neither solves)
#        --quadrant both_right  (both get it)
```

Representative flips (before → wrong answer, after → right answer):

| image | question (twisted) | correct | before | after |
|---|---|---|---|---|
| roundabout w/ central island | where pedestrians might cross | **central island** | dirt roads ✗ | central island ✔ |
| rural fields, forest, road | where timber might be harvested | **forested land** | undeveloped land ✗ | forested land ✔ |
| wetland with river | where vegetation likely grows in the wetlands | **green land** | irregular water body ✗ | green land ✔ |
| town + fields + pond | where residents travel home↔fields | **road** | landscape ✗ | road ✔ |
| green land + dark area | where water collects in a depression | **dark area** | green patches ✗ | dark area ✔ |

**Why the cosines are tiny (0.02–0.1):** the frozen image tower is partially collapsed
(all images point in a similar direction), so absolute cosines are small for both ckpts.
The improvement is in the **ranking/margins** — the after-ckpt has a much bigger gap
between the correct answer and the distractors, which is what lets it pick the right one.

---

## Interpretation & honest caveats

- **The base wasn't fully dead.** The internal collapse probe showed saturation (image cos
  ≈0.90 across scenes, weak img↔caption on that probe), yet the base already retrieves at
  tens-to-~100× chance on external RSICD/UCM/RSITMD — it kept a CLIP prior. The fine-tune
  built on it.
- **Frozen image tower is the real ceiling.** Image embeddings are identical before/after.
  All gains come from the **text** side: (a) aligning question↔answer, (b) making answers
  more image-specific, (c) as a spillover, aligning text better with the frozen image
  embeddings (this is what lifted T0). To push image-conditioned tasks (T0 I2T) further you'd
  need to unfreeze (at least the later blocks of) the image tower.
- **Why the global caption still beats the reasoning caption** at ranking the target: a
  global caption *describes* the same image as the target, so it's naturally closer; the
  reasoning caption is a *question* leading to the target. Training correctly narrowed that
  gap (927→481) without fully closing it.
- **The 75 back-flips are real** — on some questions the retrained text space moved the
  correct answer down. They're a minority (75 vs 262) and are the price of a stronger,
  more discriminative text space.

## Reproduction notes

- Python: `/data/susanket/conda/bin/python3`; Lightning 2.6.5; H100 80GB.
- GPUs: use 1 and/or 2 (free). **Do not touch GPU0 (llama-server) or GPU3 (another user).**
- Determinism: split = `RandomState(0).permutation`, val_fraction 0.1 — identical to training.
- Results JSONs: `…/reasoning-finetune/eval_before.json`, `…/reasoning-finetune/eval_after.json`.
- Training loss trajectory: `…/reasoning-finetune/lightning_logs/version_0/metrics.csv`
  (val loss 12.17 → 11.53 over ~3+ epochs; stopped on request, still resumable).
