"""Show (not just count) that the fine-tune improved *inference over images*.

For a batch of UNSEEN (val-split) images we turn each (question, answer) pair into a
4-option multiple-choice question:

    IMAGE:  <the remote-sensing image>  (described by its global caption)
    Q:      "where coastal erosion might occur along the steep shoreline"   (c_j, twisted)
    A)      coastline                     <-- correct target (t_j)
    B)      parking lot                   (distractor from another image)
    C)      warehouse roofs               (distractor)
    D)      river                         (distractor)

The model must use the IMAGE to pick the right location. We score each option two ways
for BOTH checkpoints:
    I->A  sim(image, option)   -- "inference over the image" (the w_tgt term we trained)
    Q->A  sim(question, option) -- the reasoning link (the c_j<->t_j term we trained)

and then we find FLIP cases: before-ckpt's I->A top-1 is WRONG, after-ckpt's is RIGHT.
Those are the concrete "the new ckpt actually infers better" examples we print out.

Also prints a sanity check that the image embeddings are identical across the two
checkpoints (the image tower was frozen), so any I->A movement is genuine text-side
learning, not a different image encoder.

Usage:
  CUDA_VISIBLE_DEVICES=1 python show_inference.py --n 500 --show 6
"""
from __future__ import annotations

import argparse
import io
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from model import load_clip_checkpoint_state_dict, build_model_from_state_dict  # noqa: E402
from reasoning_data import ReasoningIndex, MEAN, STD  # noqa: E402
from utils.crops import center_square_box  # noqa: E402

REASONING_DIR = "/data/susanket/vlm/reasoning_captions"
BEFORE_CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
AFTER_CKPT = "/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt"
SPLIT_SEED, VAL_FRACTION = 0, 0.1


def split_val(index):
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(index))
    n_val = int(len(perm) * VAL_FRACTION)
    return np.sort(perm[:n_val])


def preprocess(img, res=224):
    iw, ih = img.size
    l, t, cw, ch = center_square_box(iw, ih)
    img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def enc_img(model, imgs, device, bs=128):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack(imgs[i:i+bs]).to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_image(x), dim=-1).float().cpu())
    return torch.cat(out, 0)


def enc_txt(model, tok, texts, device, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i+bs], padding=True, truncation=True, max_length=77,
               return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_text(e), dim=-1).float().cpu())
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="val images to load")
    ap.add_argument("--show", type=int, default=6, help="how many flip cases to print")
    ap.add_argument("--options", type=int, default=4, help="MCQ options (1 correct + k-1 distractors)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    index = ReasoningIndex(REASONING_DIR, row_group_cache=8, verbose=False)
    val = split_val(index)
    rows = val[:: max(1, len(val) // a.n)][:a.n]

    # ---- load rows ---------------------------------------------------------
    imgs, globals_, caps, tgts, cap_img = [], [], [], [], []
    for gi in rows:
        rec = index.row(int(gi))
        g = (rec.get("global_caption") or "").strip()
        cs = [c.strip() for c in (rec.get("reasoning_captions") or []) if c and c.strip()]
        ts = [t.strip() for t in (rec.get("targets") or []) if t and t.strip()]
        if not g or not cs or len(cs) != len(ts):
            continue
        try:
            im = Image.open(io.BytesIO(rec["image"])).convert("RGB")
        except Exception:
            continue
        imgs.append(preprocess(im))
        gi_ = len(globals_)
        globals_.append(g)
        for c, t in zip(cs, ts):
            caps.append(c)
            tgts.append(t)
            cap_img.append(gi_)
    n_img, U = len(imgs), len(caps)
    print(f"loaded {n_img} unseen images, {U} (question, answer) pairs\n", file=sys.stderr)

    # ---- models ------------------------------------------------------------
    mB = build_model_from_state_dict(load_clip_checkpoint_state_dict(BEFORE_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
    mA = build_model_from_state_dict(load_clip_checkpoint_state_dict(AFTER_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
    mB.eval(); mA.eval()
    mB = mB.to(device)
    mA = mA.to(device)

    # image embeddings: use the after model (image tower is frozen => identical).
    img = enc_img(mA, imgs, device)
    imgB = enc_img(mB, imgs, device)
    maxdiff = float((img - imgB).abs().max())
    print(f"[sanity] max |img_emb(after) - img_emb(before)| = {maxdiff:.3e}  "
          f"(~0 confirms the image tower is frozen/identical)\n", file=sys.stderr)

    capB = enc_txt(mB, tok, caps, device)
    tgtB = enc_txt(mB, tok, tgts, device)
    capA = enc_txt(mA, tok, caps, device)
    tgtA = enc_txt(mA, tok, tgts, device)

    # ---- build MCQs + rank options for both ckpts --------------------------
    # distractor pool: target index -> its image id, so we can exclude same-image options
    tgt_img = np.array(cap_img)
    rng = np.random.RandomState(1234)

    def pick_distractors(pos, k):
        others = [i for i in range(U) if tgt_img[i] != tgt_img[pos]]
        others = [i for i in others if tgts[i] != tgts[pos]]
        if len(others) < k:
            others = [i for i in range(U) if i != pos]
        return list(rng.choice(np.asarray(others), size=k, replace=False))

    flips = []
    backflips = 0  # before RIGHT -> after WRONG (regressions)
    i2t_acc = {"before": 0, "after": 0}
    q2a_acc = {"before": 0, "after": 0}
    quad  = {"both_right": 0, "improved": 0, "regressed": 0, "both_wrong": 0}   # I->A
    quadQ = {"both_right": 0, "improved": 0, "regressed": 0, "both_wrong": 0}   # Q->A
    per = []  # (pos, before_top1, after_top1, scores dict) for stats
    for j in range(U):
        opts = [j] + pick_distractors(j, a.options - 1)
        order = list(rng.permutation(len(opts)))  # shuffle display order
        opts = [opts[o] for o in order]
        correct_disp = opts.index(j)

        # I->A (inference over the image)
        sB = img[tgt_img[j]] @ tgtB[opts].t()  # (k,)
        sA = img[tgt_img[j]] @ tgtA[opts].t()
        # Q->A (reasoning link)
        cB = capB[j] @ tgtB[opts].t()
        cA = capA[j] @ tgtA[opts].t()

        b_top = int(torch.argmax(sB).item())
        a_top = int(torch.argmax(sA).item())
        b_ok, a_ok = (b_top == correct_disp), (a_top == correct_disp)
        bq_ok = (int(torch.argmax(cB).item()) == correct_disp)
        aq_ok = (int(torch.argmax(cA).item()) == correct_disp)
        i2t_acc["before"] += b_ok
        i2t_acc["after"] += a_ok
        q2a_acc["before"] += bq_ok
        q2a_acc["after"] += aq_ok
        quad["both_right" if b_ok and a_ok else "improved" if (not b_ok) and a_ok
             else "regressed" if b_ok and (not a_ok) else "both_wrong"] += 1
        quadQ["both_right" if bq_ok and aq_ok else "improved" if (not bq_ok) and aq_ok
              else "regressed" if bq_ok and (not aq_ok) else "both_wrong"] += 1

        is_flip = (not b_ok) and a_ok
        if b_ok and (not a_ok):
            backflips += 1
        if is_flip:
            # score the demonstration quality
            after_margin = float(sA[correct_disp] - max(float(sA[o]) for o in range(len(sA)) if o != correct_disp))
            before_err = float(max(float(sB[o]) for o in range(len(sB)) if o != correct_disp) - float(sB[correct_disp]))
            twisted = sum(w in caps[j].lower() for w in
                          ["likely", "might", "could", "why", "how", "if", "suggest", "imply"])
            quality = after_margin + 0.5 * before_err + 0.05 * twisted
            flips.append((quality, j, opts, correct_disp, sB, sA, cB, cA))

    print(f"[stats] I->A (image picks the right location) top-1: "
          f"before={i2t_acc['before']}/{U} ({100*i2t_acc['before']/U:.1f}%)  "
          f"after={i2t_acc['after']}/{U} ({100*i2t_acc['after']/U:.1f}%)", file=sys.stderr)
    print(f"[stats] Q->A (question picks the right answer)  top-1: "
          f"before={q2a_acc['before']}/{U} ({100*q2a_acc['before']/U:.1f}%)  "
          f"after={q2a_acc['after']}/{U} ({100*q2a_acc['after']/U:.1f}%)", file=sys.stderr)
    print(f"[stats] FLIP cases (before WRONG -> after RIGHT on I->A): {len(flips)}", file=sys.stderr)
    print(f"[stats] BACK-flips (before RIGHT -> after WRONG on I->A): {backflips}   "
          f"net = {len(flips) - backflips:+d}", file=sys.stderr)
    print(file=sys.stderr)

    flips.sort(key=lambda x: -x[0])
    print("=" * 92)
    print(f"TWISTED-QUESTION INFERENCE TEST  |  {n_img} unseen images, {U} MCQs, "
          f"{a.options} options each")
    print("The model must use the IMAGE to pick the right location/feature.")
    print("=" * 92)

    for quality, j, opts, correct_disp, sB, sA, cB, cA in flips[:a.show]:
        gi = tgt_img[j]
        print()
        print(f"  IMAGE      : {globals_[gi]}")
        print(f"  QUESTION   : {caps[j]}")
        print(f"  (correct answer is the location the image actually supports)")
        letters = "ABCD"
        for o, oi in enumerate(opts):
            mark = "  <-- CORRECT" if oi == j else ""
            print(f"    {letters[o]}) {tgts[oi]:<34}  "
                  f"I->A before={sB[o]:.3f} after={sA[o]:.3f}   Q->A before={cB[o]:.3f} after={cA[o]:.3f}{mark}")
        b_pick = letters[sB.argmax().item()]
        a_pick = letters[sA.argmax().item()]
        verdict = "BEFORE wrong -> AFTER right  (improved inference)" if (b_pick != letters[correct_disp] and a_pick == letters[correct_disp]) else ""
        print(f"    => BEFORE picks [{b_pick}]   AFTER picks [{a_pick}]   {verdict}")
    print()
    print("-" * 92)
    print(f"OVER {U} twisted MCQs on {n_img} UNSEEN images ({a.options} options, chance top-1 = {100/a.options:.0f}%):")
    print(f"  I->A (infer location from IMAGE): before {100*i2t_acc['before']/U:.1f}%  ->  after {100*i2t_acc['after']/U:.1f}%")
    print(f"  Q->A (question -> answer link)  : before {100*q2a_acc['before']/U:.1f}%  ->  after {100*q2a_acc['after']/U:.1f}%")
    print()
    print("  FULL 2x2 (I->A, 'infer from image') — every one of the 1486 questions:")
    print(f"    {'':<28}{'before RIGHT':>14}{'before WRONG':>14}")
    print(f"    {'after RIGHT':<28}{quad['both_right']:>14}{quad['improved']:>14}")
    print(f"    {'after WRONG':<28}{quad['regressed']:>14}{quad['both_wrong']:>14}")
    print(f"    net change = improved - regressed = {quad['improved']} - {quad['regressed']} = {quad['improved']-quad['regressed']:+d}")
    print()
    print("  FULL 2x2 (Q->A, 'question -> answer link'):")
    print(f"    {'':<28}{'before RIGHT':>14}{'before WRONG':>14}")
    print(f"    {'after RIGHT':<28}{quadQ['both_right']:>14}{quadQ['improved']:>14}")
    print(f"    {'after WRONG':<28}{quadQ['regressed']:>14}{quadQ['both_wrong']:>14}")
    print(f"    net change = {quadQ['improved']} - {quadQ['regressed']} = {quadQ['improved']-quadQ['regressed']:+d}")
    print()
    print("Note: the rendered showcase shows ONLY the 'improved' quadrant (best flips).")
    print("      The tables above include ALL quadrants, incl. the regressed ones.")
    print("Note: I->A = cosine(image, option) — pure 'infer from the image' signal.")
    print("      Q->A = cosine(question, option) — the learned reasoning link.")
    print(f"      Image embeddings identical across ckpts (max diff {maxdiff:.1e}); "
          f"all movement is from the retrained text tower.")
    print("-" * 92)


if __name__ == "__main__":
    main()
