"""Reasoning-caption fine-tuning tests (freeze pattern, batch layout, loss wiring).

Run: python tests/test_reasoning.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"

from model import OpenAICLIP, build_model_from_state_dict, load_clip_checkpoint_state_dict  # noqa: E402
from reasoning_main import clip_frozen_state  # noqa: E402


# --------------------------------------------------------------------------- model


def test_freeze_pattern_small():
    """The image tower, the token/pos embeddings and the first 50% of the text blocks are
    frozen; the last 50% of the blocks + head (ln_final, text_projection, logit_*) stay free."""
    torch.manual_seed(0)
    m = OpenAICLIP(
        embed_dim=32, image_resolution=64, vision_layers=4, vision_width=128,
        vision_patch_size=8, vocab_size=50, context_length=8,
        transformer_width=128, transformer_heads=2, transformer_layers=4,
        logit_scale_init=2.6, logit_bias_init=-10.0,
    )
    n_unf = clip_frozen_state(m, 0.5)
    assert n_unf == 2

    def grad(name):
        p = dict(m.named_parameters())[name]
        return bool(p.requires_grad)

    # image tower: fully frozen
    assert not grad("visual.conv1.weight")
    assert not grad("visual.transformer.resblocks.0.attn.in_proj_weight")
    assert not grad("visual.ln_pre.weight")
    assert not grad("visual.proj")
    # text tower: first half frozen, second half + head free
    assert not grad("token_embedding.weight")
    assert not grad("positional_embedding")
    assert not grad("transformer.resblocks.0.mlp.c_fc.weight")
    assert not grad("transformer.resblocks.1.mlp.c_fc.weight")
    assert grad("transformer.resblocks.2.mlp.c_fc.weight")
    assert grad("transformer.resblocks.3.mlp.c_fc.weight")
    assert grad("ln_final.weight")
    assert grad("text_projection")
    assert grad("logit_scale")
    assert grad("logit_bias")


def test_build_from_checkpoint_state_dict():
    """load_clip_checkpoint_state_dict strips the Lightning 'model.' prefix; the architecture
    is inferred from the weights and the weights load strictly (incl. the SigLIP bias)."""
    if not Path(CKPT).is_file():
        print("SKIP test_build_from_checkpoint_state_dict (checkpoint not present)")
        return
    sd = load_clip_checkpoint_state_dict(CKPT)
    assert "visual.conv1.weight" in sd and not any(k.startswith("model.") for k in sd)
    m = build_model_from_state_dict(sd, logit_scale_init=2.3, logit_bias_init=-10.0)
    assert m.logit_bias is not None
    assert torch.equal(m.logit_scale.detach().float(), sd["logit_scale"].float())
    assert torch.equal(m.text_projection, sd["text_projection"])
    # the checkpoint is a fine-tuned B/32: 12 text blocks, 512-d joint space
    assert len(m.transformer.resblocks) == 12
    assert m.text_projection.shape == (512, 512)
    assert m.visual.positional_embedding.shape[0] == 7 * 7 + 1


# ---------------------------------------------------------------------- batch/loss


def _fake_batch(B=4, K=3, L=16, D=16, seed=0):
    """A collator-shaped batch with variable pair counts: image i has (K - i % 2) pairs...
    simpler: image i has max(1, K - i % 2) pairs, so the batch is ragged like the real data."""
    g = torch.Generator().manual_seed(seed)
    n_pairs = [max(1, K - i % 2) for i in range(B)]
    U = sum(n_pairs)
    caps_img, caps_slot, tgt_img, tgt_slot = [], [], [], []
    for i, n in enumerate(n_pairs):
        for j in range(n):
            caps_img.append(i)
            caps_slot.append(j)
            tgt_img.append(i)
            tgt_slot.append(j)
    return {
        "images": torch.randn(B, 3, 32, 32, generator=g),  # 32x32 for the small model (patch 8 -> 4x4 grid)
        "global_tokens": {"input_ids": torch.randint(0, 50, (B, L), generator=g),
                          "attention_mask": torch.ones(B, L, dtype=torch.long)},
        "caps_tokens": {"input_ids": torch.randint(0, 50, (U, L), generator=g),
                        "attention_mask": torch.ones(U, L, dtype=torch.long)},
        "tgt_tokens": {"input_ids": torch.randint(0, 50, (U, L), generator=g),
                       "attention_mask": torch.ones(U, L, dtype=torch.long)},
        "caps_img": torch.tensor(caps_img), "caps_slot": torch.tensor(caps_slot),
        "tgt_img": torch.tensor(tgt_img), "tgt_slot": torch.tensor(tgt_slot),
    }


def _masks(B, batch, device):
    ar = torch.arange(B, device=device)
    pos_ic = batch["caps_img"].view(1, -1).eq(ar.view(-1, 1))
    pos_it = batch["tgt_img"].view(1, -1).eq(ar.view(-1, 1))
    pos_ct = (batch["caps_img"].view(-1, 1).eq(batch["tgt_img"].view(1, -1))
              & batch["caps_slot"].view(-1, 1).eq(batch["tgt_slot"].view(1, -1)))
    return torch.eye(B, dtype=torch.bool, device=device), pos_ic, pos_it, pos_ct


def test_pos_masks_ragged():
    """Every image is positive exactly for its own caps/targets; c_j pairs only with t_j."""
    batch = _fake_batch(B=4, K=3)
    B = 4
    pos_gc, pos_ic, pos_it, pos_ct = _masks(B, batch, "cpu")
    n_pairs = [3, 2, 3, 2]
    # image-text masks: row i has exactly its own pairs, in its own slots
    for i in range(B):
        assert pos_ic[i].sum() == n_pairs[i]
        assert pos_it[i].sum() == n_pairs[i]
        cols = pos_ic[i].nonzero(as_tuple=True)[0].tolist()
        assert batch["caps_img"][cols].tolist() == [i] * n_pairs[i]
    # cap-target mask: exactly one positive per row/col; (i,j) matches (i,j) only
    assert pos_ct.sum() == sum(n_pairs)
    assert (pos_ct.sum(1) == 1).all() and (pos_ct.sum(0) == 1).all()
    U = sum(n_pairs)
    # the positive of cap column u is the target with the same (img, slot)
    for u in range(U):
        v = int(pos_ct[u].nonzero(as_tuple=True)[0].item())
        assert batch["tgt_img"][v] == batch["caps_img"][u]
        assert batch["tgt_slot"][v] == batch["caps_slot"][u]


def _small_model(D=16):
    return OpenAICLIP(
        embed_dim=D, image_resolution=32, vision_layers=2, vision_width=128,
        vision_patch_size=8, vocab_size=50, context_length=8,
        transformer_width=128, transformer_heads=2, transformer_layers=4,
        logit_scale_init=2.6, logit_bias_init=-10.0,
    )


def _make_lm(model):
    """A ReasoningLightningModule around an existing model (skips the checkpoint load)."""
    from loss import MultiPositiveSigLIPLoss
    from reasoning_main import ReasoningLightningModule

    lm = ReasoningLightningModule.__new__(ReasoningLightningModule)
    torch.nn.Module.__init__(lm)
    lm.model = model
    lm.pair_loss = MultiPositiveSigLIPLoss()
    lm._device = next(model.parameters()).device  # normally set by LightningModule.__init__
    # Lightning 2.x: hparams is a property over self._hparams (normally set by save_hyperparameters)
    lm._hparams = type("H", (), {"w_global": 0.1, "w_cap": 0.5, "w_tgt": 0.5, "w_ct": 1.0})()
    return lm


def test_loss_finite_and_grad_flow():
    """The four-term loss is finite; backward reaches exactly the unfrozen parameters."""
    m = _small_model()
    clip_frozen_state(m, 0.5)
    lm = _make_lm(m)
    batch = _fake_batch(B=3, K=2, L=8, D=16)

    total, losses = lm.common_step(batch)
    assert torch.isfinite(total)
    for v in losses.values():
        assert torch.isfinite(v)
    total.backward()

    got = {n for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}
    want = {n for n, p in m.named_parameters() if p.requires_grad}
    assert got == want, f"missing grads on: {want - got}"
    # frozen side really got no grads
    for n, p in m.named_parameters():
        if not p.requires_grad:
            assert p.grad is None


def test_loss_exact_and_monotonic():
    """MultiPositiveSigLIPLoss equals the hand-computed pairwise sigmoid loss, and since the
    form is pairwise independent, raising one positive logit (or lowering one negative logit)
    strictly lowers the loss with no competing terms."""
    from loss import MultiPositiveSigLIPLoss

    lp = MultiPositiveSigLIPLoss()
    z = torch.randn(3, 5)
    pos = torch.zeros(3, 5, dtype=torch.bool)
    pos[0, 0] = pos[0, 1] = pos[1, 2] = pos[2, 4] = True
    y = pos.float() * 2 - 1
    expect = (-F.logsigmoid(y * z)).sum() / pos.sum()
    assert torch.allclose(lp(z, pos), expect)

    base = lp(z, pos)
    z_pos = z.clone()
    z_pos[1, 2] += 1.0
    assert lp(z_pos, pos) < base          # positive pulled closer -> loss down
    z_neg = z.clone()
    z_neg[0, 3] -= 1.0
    assert lp(z_neg, pos) < base          # negative pushed apart -> loss down


# --------------------------------------------------------------------------- collator


class StubTokenizer:
    """One token per word, right-padded — enough surface for ReasoningCollator."""

    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        n = max((len(t.split()) for t in texts), default=1)
        ids = [[i + 1 for i in range(len(t.split()))] + [0] * (n - len(t.split())) for t in texts]
        mask = [[1] * len(t.split()) + [0] * (n - len(t.split())) for t in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long)}


def test_collator_layout():
    from reasoning_data import ReasoningCollator

    samples = [
        {"image": torch.full((3, 8, 8), 0.0), "global": "g0",
         "caps": ["a b", "c d"], "targets": ["t0", "t1"]},
        {"image": torch.full((3, 8, 8), 1.0), "global": "g1",
         "caps": ["e"], "targets": ["t2"]},
    ]
    b = ReasoningCollator(StubTokenizer(), context_length=8)(samples)
    assert b["images"].shape == (2, 3, 8, 8)
    assert b["global_tokens"]["input_ids"].shape == (2, 1)  # "g0" / "g1": one word each
    U = 3
    assert b["caps_tokens"]["input_ids"].shape == (U, 2)  # widest caption "a b": 2 tokens
    assert b["tgt_tokens"]["input_ids"].shape == (U, 1)   # targets: one word each
    assert b["caps_img"].tolist() == [0, 0, 1]
    assert b["caps_slot"].tolist() == [0, 1, 0]
    assert b["tgt_img"].tolist() == [0, 0, 1]
    assert b["tgt_slot"].tolist() == [0, 1, 0]


def test_real_datapipe_one_batch():
    """Index -> dataset -> collator on the real parquets (a few rows, CPU)."""
    import numpy as np
    from reasoning_data import ReasoningDataset, ReasoningIndex, ReasoningCollator
    from transformers import AutoTokenizer

    idx = ReasoningIndex("/data/susanket/vlm/reasoning_captions", row_group_cache=1, verbose=False)
    assert len(idx) > 1_000_000
    ds = ReasoningDataset(idx, np.array([0, 1, 2, 1000, 200000], dtype=np.int64),
                          image_resolution=224, train=True)
    samples = [ds[i] for i in range(len(ds))]
    assert all(s["image"].shape == (3, 224, 224) for s in samples)
    assert all(len(s["caps"]) == len(s["targets"]) >= 1 for s in samples)
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    b = ReasoningCollator(tok, 77)(samples)
    assert b["caps_tokens"]["input_ids"].shape[0] == sum(len(s["caps"]) for s in samples)
    assert b["global_tokens"]["input_ids"].shape[0] == len(samples)


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
