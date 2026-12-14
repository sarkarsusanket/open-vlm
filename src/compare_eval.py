"""Side-by-side before/after read-out of the reasoning-caption fine-tune.

Reads the two JSON summaries produced by eval_reasoning.py and prints a
detailed table with the delta (after - before) and the direction of
"good" for every metric, plus an interpretation of the memorisation gap and
the frozen-image-tower caveat.

Usage:
  python compare_eval.py --before eval_before.json --after eval_after.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# (label, before-key, after-key, higher_is_better)
# We build the metric list dynamically below instead.


def get(d, key, default=None):
    cur = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def fmt(v):
    if v is None:
        return "  -  "
    if isinstance(v, float):
        return f"{v:.4f}".rjust(7)
    return str(v).rjust(7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args()

    B = json.loads(Path(a.before).read_text())
    A = json.loads(Path(a.after).read_text())

    W = 104
    print("=" * W)
    print("REASONING-CAPTION FINE-TUNE  |  BEFORE (collapsed base)  ->  AFTER (fine-tuned)")
    print("=" * W)
    print(f"{'before':<10} {B['ckpt']}")
    print(f"{'after':<10} {A['ckpt']}")
    print(f"{'':<10} logit_scale  before={B['logit_scale']:<8} after={A['logit_scale']}")
    print(f"{'':<10} logit_bias   before={B['logit_bias']:<8} after={A['logit_bias']}")
    print(f"{'':<10} val rows={B['n_val_rows']:<10} train rows={B['n_train_rows']}")
    print()

    def row(name, key, higher_is_better, unit=""):
        b = get(B, key)
        af = get(A, key)
        if b is None and af is None:
            return
        good = "up" if higher_is_better else "down"
        if b is None or af is None:
            print(f"{name:<34} {fmt(b)}  {fmt(af)}   (missing side)")
            return
        d = round(af - b, 4)
        arrow = "  v" if (d > 0) == higher_is_better else ("  ^" if d == 0 else "  x")
        if d == 0:
            arrow = "  ="
        verdict = "better" if (d > 0) == higher_is_better and d != 0 else \
                  ("worse" if d != 0 else "flat")
        print(f"{name:<34} {fmt(b)}  {fmt(af)}   d={d:+.4f}  (good={good}) {verdict}")

    def section(title):
        print("-" * W)
        print(title)
        print("-" * W)

    # T0 external non-regression
    section("T0  EXTERNAL NON-REGRESSION  (different images + phrasing than training)")
    for bench in ["RSICD", "UCM", "RSITMD"]:
        nb = get(B, f"T0_external.{bench}.n")
        na = get(A, f"T0_external.{bench}.n")
        print(f"  [{bench}]  n before={nb}  after={na}")
        for k in ["I2T_R@1", "I2T_R@5", "I2T_R@10", "T2I_R@1", "T2I_R@5", "T2I_R@10"]:
            row(f"    {bench} {k}", f"T0_external.{bench}.{k}", True)

    # T1 reasoning skill
    section("T1  THE REASONING SKILL  c_j<->t_j retrieval")
    print("  --- val split (UNSEEN images) ---")
    row("val c->t R@1", "T1_val_c2t.R@1", True)
    row("val c->t R@5", "T1_val_c2t.R@5", True)
    row("val c->t R@10", "T1_val_c2t.R@10", True)
    row("val c->t rank", "T1_val_c2t_rank", False, "lower=better")
    row("val t->c R@1", "T1_val_t2c.R@1", True)
    row("val t->c R@5", "T1_val_t2c.R@5", True)
    row("val t->c R@10", "T1_val_t2c.R@10", True)
    print("  --- train split (SEEN images) ---")
    row("train c->t R@1", "T1_train_c2t.R@1", True)
    row("train c->t R@5", "T1_train_c2t.R@5", True)
    row("train c->t R@10", "T1_train_c2t.R@10", True)
    row("train c->t rank", "T1_train_c2t_rank", False, "lower=better")
    row("train t->c R@1", "T1_train_t2c.R@1", True)
    row("train t->c R@5", "T1_train_t2c.R@5", True)
    row("train t->c R@10", "T1_train_t2c.R@10", True)
    # memorisation gap
    for side, key in [("val", "T1_val_c2t.R@1"), ("train", "T1_train_c2t.R@1")]:
        pass
    gv = get(B, "T1_val_c2t.R@1")
    gt = get(B, "T1_train_c2t.R@1")
    av = get(A, "T1_val_c2t.R@1")
    at = get(A, "T1_train_c2t.R@1")
    if None not in (gv, gt, av, at):
        print(f"  --- memorisation gap (train c->t R@1  minus  val c->t R@1) ---")
        print(f"    before gap = {gt - gv:+.4f}     after gap = {at - av:+.4f}")
        print("    (a LARGER gap in 'after' = more memorisation than generalisation)")

    # T2 generalisation to novel targets
    section("T2  GENERALISATION  c->t on targets NEVER seen in training")
    row("novel n", "T2_novel_n", True)
    row("novel c->t R@1", "T2_novel_target_c2t.R@1", True)
    row("novel c->t R@5", "T2_novel_target_c2t.R@5", True)
    row("novel c->t R@10", "T2_novel_target_c2t.R@10", True)

    # T3 discriminative
    section("T3  DISCRIMINATIVE PROBES  (val)")
    row("reasoning adv (g-r)", "T3_reasoning_adv.advantage(global-reasoning)", True,
        "positive=reasoning cap ranks target higher")
    row("  rank(reasoning)", "T3_reasoning_adv.mean_rank_reasoning", False)
    row("  rank(global)", "T3_reasoning_adv.mean_rank_global", False)
    row("mismatch rejection", "T3_mismatch_rejection.rate", True,
        "cap(A) ranks own target over B's")
    row("worddrop degradation", "T3_worddrop.degradation", False, "lower=more robust")
    row("  rank orig", "T3_worddrop.rank_orig_mean", False)
    row("  rank drop", "T3_worddrop.rank_drop_mean", False)

    print("=" * W)
    print("CAVEAT: image tower is FROZEN; only the text tower (last 50%) moved.")
    print("Image-conditioned tests (T0 I2T, and the image->reasoning link) can only shift")
    print("indirectly via the shared text encoder. The directly-trained term is c_j<->t_j (T1/T2/T3).")
    print("=" * W)


if __name__ == "__main__":
    main()
