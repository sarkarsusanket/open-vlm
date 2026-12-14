# Logical-question retrieval — manual judgment

**What this is.** Unlike the MCQ tests (which had a known answer), this is **open retrieval**:
give a *logical* question, pull the top‑5 images from a pool of **500 unseen** images for BOTH
checkpoints, and **judge by eye** whether the after‑ckpt retrieves *logically suitable* places
rather than images that merely *contain* the keyword object. There is **no ground-truth label**
here — the judgment is mine, by looking at the tiles.

- Script: `src/logical_retrieval.py`
- Figures + captions + scores: `/data/susanket/vlm/reasoning-finetune/logical/`
  - `logical_q1.png … logical_q5.png` (top‑5 BEFORE vs top‑5 AFTER per question)
  - `results.json` (retrieved captions + cosines for every case)
- Pool: 500 unseen (val-split) images; retrieval = cosine(question_text, image), top‑5, both ckpts.
- Image embeddings identical across ckpts (frozen tower) → any difference is text-side.

## The 15 logical questions

**Batch 1 (Q1–Q5):**
1. where might a **new building** be built?
2. where might a **new road** be built?
3. where is a **flood** most likely to occur?
4. where is a **forest fire** most likely to start?
5. where might **crops** be planted next season?

**Batch 2 — suitability (Q6–Q10):**
6. where might a **new school** be built?
7. where might a **sports stadium** be built?
8. where might a **parking lot** be built?
9. where might a **new house** be built?
10. where might a **farm** be expanded?

**Batch 2 — causal/hazard (Q11–Q15):**
11. where is a **landslide** most likely to occur?
12. where is **drought** most likely to be severe?
13. where would the **pond** dry up first?
14. where is **soil erosion** most likely to occur?
15. where is the **ground** most likely to be unstable?

## Judgments (by looking at the images)

Batch 1 (Q1–Q5):

| # | question | BEFORE (what it did) | AFTER (what it did) | verdict |
|---|---|---|---|---|
| Q1 | new building | images of **existing** buildings/rooftops (keyword) | urban **vacant lots + a construction site**, open buildable ground | ✅ **clear win** |
| Q2 | new road | roads + one mountain (keyword) | developed **road‑networks** (neighborhoods, urban→rural) | ➖ **wash** |
| Q3 | flood | scattered **snow / arid / rocky** terrain | consistently **river + low‑lying floodplain** | ✅ **clear win** |
| Q4 | forest fire | "forests" (keyword) | "forests" (keyword) — even **green** forest + clouds | ❌ **miss** |
| Q5 | crops next season | fields with **crops already growing** | more **bare soil / cleared ground** (some noise) | ➖ **mixed / slightly better** |

Batch 2 — suitability (Q6–Q10):

| # | question | BEFORE | AFTER | verdict |
|---|---|---|---|---|
| Q6 | new school | random **buildings** | urban **open spaces + sports fields/track** | ✅ **clear win** |
| Q7 | sports stadium | buildings/warehouse + a few fields | **track‑and‑field, soccer fields, large open ground** (consistent) | ✅ **clear win** |
| Q8 | parking lot | **existing** parking lots + buildings | **open / cleared spaces** (some forest/clearing noise) | ➖ **mixed / slightly better** |
| Q9 | new house | single house + mountain + developed | **consistent residential neighborhoods** | ✅ **better** |
| Q10 | farm expanded | fields (keyword) | fields + **adjacent rural land** | ➖ **wash** |

Batch 2 — causal/hazard (Q11–Q15):

| # | question | BEFORE | AFTER | verdict |
|---|---|---|---|---|
| Q11 | landslide | construction site + arid + scattered | **rugged / cliffy / steep mountain terrain** (consistent) | ✅ **clear win** |
| Q12 | drought severe | mixed fields + desert + terrain | **desert / arid / bare ground** (consistent) | ✅ **clear win** |
| Q13 | pond dries up first | water bodies (all) | water bodies, but **top‑1 is a plowed field** (miss) | ➖ **wash** |
| Q14 | soil erosion | **arid / dry / exposed terrain** (logical) | **dense forest + green vegetation** (does NOT erode) | ❌ **regression** |
| Q15 | ground unstable | random (pixelated, forest, snow, metallic) | **cracked / fractured / bare / eroded ground** | ✅ **better** |

**Score: 8 better (6 clear + 2 moderate), 5 washes, 2 worse.**

## What this tells us (the pattern)

The boundary is **NOT** simply "suitability vs. causal." Both categories have wins and
losses. What's consistent is:

- **Its strongest learned pattern:** *"open / vacant / cleared / bare ground = where X
  goes or happens."* This drives the clear wins — a new building (vacant lot), a school
  (urban open space), a stadium (open field), a drought (bare desert), an unstable ground
  (cracked/bare). The model learned to map "where would X go/be" to **buildable/open ground**,
  which is genuine inference over images.
- **Its consistent failure mode:** questions where the key attribute is **"dry / exposed /
  arid"** but the surface concept is **"green / vegetated."** On **forest fire (Q4)** it
  retrieves *green* (less flammable) forest, and on **soil erosion (Q14)** it retrieves
  *dense green vegetation* (which does not erode) — while the **before**‑ckpt actually got
  erosion *right* (dry/exposed terrain). So the fine-tune introduced a **pro‑"green/vegetated"
  bias** that helps most questions but specifically hurts the two "dryness is the point"
  questions. That is a real, explainable regression, not noise.
- **Washes (Q2, Q10, Q13):** both checkpoints just match the object (roads, fields, water
  bodies) — the question didn't force a suitability distinction the model could exploit.

## Honest bottom line

On 15 logical questions the after‑ckpt is **better on 8, equal on 5, worse on 2** — a clear
net improvement, **not** a universal one. The improvement is a real, scoped ability:
**"where would X go / be built / happen → open, buildable, or suitable ground."** It is
bounded by a specific **pro‑vegetation bias** that flips the two "dryness‑matters" questions
(fire, erosion). So: it is smarter about *location suitability*, with one consistent blind
spot on *dry‑vs‑green* reasoning.

## Reproduce

```bash
cd /home/susanket/open-vlm/src
CUDA_VISIBLE_DEVICES=1 python3 logical_retrieval.py --n 500 --k 5
# then open /data/susanket/vlm/reasoning-finetune/logical/logical_q1..5.png and judge
```

## The 50-question batch (for you to judge)

A larger, self-serve batch — **no judging by me**, just the plots + a quick index so you can
scan before#1 vs after#1 for each question and form your own view.

- **Questions:** `src/logical_questions.txt` — 50 logical questions in 3 groups:
  - **A. built environment / suitability** (Q01–Q25): hospital, mall, airport, bridge, park,
    playground, gas station, supermarket, apartments, factory, warehouse, school, stadium,
    parking, house, road, railway, wind farm, solar array, reservoir, dam, landfill, marina,
    farm, orchard — "where would X be built".
  - **B. hazard / causal** (Q26–Q40): flood, forest fire, landslide, drought, soil erosion,
    unstable ground, storm surge, earthquake, wildfire spread, snow, mudslide, flash flood,
    ice, rockfall, wildfire smoke — "where would X (go wrong) happen".
  - **C. change over time / state** (Q41–Q50): pond dries up, crops dry out, forest cleared,
    farmland→development, snow melts, vegetation browns, crops harvested, new construction,
    trees regrow, riverbank erodes — "where would X change first".
- **Script:** `src/logical_batch.py` (loads the pool **once**, then renders each question —
  fast; resumable with `--start/--limit`).
- **Outputs (all in one dir):** `/data/susanket/vlm/reasoning-finetune/logical_batch/`
  - `logical_q01.png … logical_q50.png` — BEFORE top‑5 (red) vs AFTER top‑5 (green), captions + cosines
  - `results.json` — every question's before/after top‑5 captions + cosines
  - `index.txt` — one line per question: `qNN  question  before#1=…  after#1=…` (fast scan)

```bash
cd /home/susanket/open-vlm/src
CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py                 # all 50, pool=500, k=5
CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --n 800 --k 5   # bigger pool
CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --start 25 --limit 15   # subset
CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --questions my_questions.txt   # your own list
# to drop the 50 into the earlier dir instead:
CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --out /data/susanket/vlm/reasoning-finetune/logical
```

### A few things already visible in `index.txt` (unjudged — your call)
- **Clear AFTER wins:** Q05 park (after→suburban green space), Q06 playground (after→residential
  with park), Q28 landslide (after→rugged cliffs), Q29 drought (after→sandy desert),
  Q14 parking (after→urban open space).
- **Washes (both same top‑1):** Q09 apartment complex, Q20 water reservoir, Q22 landfill,
  Q31 unstable ground, Q38 ice, Q40 wildfire smoke, Q46 vegetation browns.
- **Possible AFTER regressions to check:** Q13 stadium (after→a *railway station*?), Q18 wind
  farm (after→*ice/snow terrain*?), Q19 solar (after→a *pixelated* scene?), Q30 soil erosion
  (after→*dense forest*, same green-vegetation bias as before), Q48 new construction
  (after→*dense forest*?).
