"""SigLIP2 variant tests: variant info, the shared-head wrapper, and the collator glue.

Run: python tests/test_siglip2.py
(No Hub download needed — the wrapper is exercised on a small random SiglipModel.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from model import SigLIP2, clip_variant_info, is_siglip2, resolve_siglip2_name  # noqa: E402
from data import ClipCollator  # noqa: E402
from loss import MultiPositiveSigLIPLoss  # noqa: E402


# ------------------------------------------------------------------ variant info
def test_variant_info():
    info = clip_variant_info("google/siglip2-base-patch32-256")
    assert info["patch_size"] == 32 and info["grid"] == 8
    assert info["image_resolution"] == 256
    assert info["context_length"] == 64
    assert info["vocab_size"] == 256000
    assert info["eos_token_id"] == 1 and info["pad_token_id"] == 0
    assert info["tokenizer_name"] == "google/siglip2-base-patch32-256"
    assert info["image_mean"] == [0.5, 0.5, 0.5] and info["image_std"] == [0.5, 0.5, 0.5]

    # the bare variant name resolves to the same repo
    assert clip_variant_info("siglip2-base-patch32-256")["grid"] == 8
    # other variants parse too: patch16 @256 -> 16x16
    assert clip_variant_info("google/siglip2-base-patch16-256")["grid"] == 16

    assert is_siglip2("google/siglip2-base-patch32-256")
    assert is_siglip2("siglip2-base-patch32-256")
    assert not is_siglip2("ViT-B/32") and not is_siglip2("ViT-B/16")
    assert resolve_siglip2_name("siglip2-base-patch32-256") == "google/siglip2-base-patch32-256"
    assert resolve_siglip2_name("google/siglip2-base-patch32-256") == "google/siglip2-base-patch32-256"


# --------------------------------------------------------------- small SigLIP2
def _small_base():
    """A tiny random SiglipModel (same classes the google/siglip2-* checkpoints load as)."""
    from transformers.models.siglip.configuration_siglip import (
        SiglipConfig, SiglipTextConfig, SiglipVisionConfig)
    from transformers.models.siglip.modeling_siglip import SiglipModel
    vision = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
        num_channels=3, image_size=64, patch_size=32)      # 2x2 patch grid
    text = SiglipTextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=16, projection_size=32)
    return SiglipModel(SiglipConfig(vision_config=vision, text_config=text))


def test_wrapper_shapes_and_grads():
    model = SigLIP2(_small_base(), joint_dim=16).train()
    assert model.embed_dim == 16 and model.native_dim == 32

    img = torch.randn(3, 3, 64, 64)
    cls = model.encode_image(img)
    assert cls.shape == (3, 16)
    cls2, patches = model.encode_image(img, return_patches=True)
    assert cls2.shape == (3, 16) and patches.shape == (3, 4, 16)  # 2x2 grid

    toks = torch.randint(0, 128, (2, 10))
    am = torch.ones_like(toks)
    am[0, 7:] = 0  # right padding on row 0
    txt = model.encode_text({"input_ids": toks, "attention_mask": am})  # dict in, like the collator
    assert txt.shape == (2, 16)

    logits = model.logits(F.normalize(cls, dim=-1), F.normalize(txt, dim=-1))
    assert logits.shape == (3, 2)

    loss = MultiPositiveSigLIPLoss()(logits, torch.eye(3, 2, dtype=torch.bool))
    loss.backward()
    assert model.joint_head.weight.grad is not None      # the shared head is trained
    assert model.logit_scale.shape == (1,) and model.logit_bias.shape == (1,)
    # both towers received gradients through the head
    assert model.vision_tower.encoder.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.text_tower.encoder.layers[0].self_attn.q_proj.weight.grad is not None


def test_attention_mask_changes_output():
    model = SigLIP2(_small_base(), joint_dim=16).eval()
    toks = torch.randint(0, 128, (1, 6))
    a = model.encode_text({"input_ids": toks, "attention_mask": torch.ones_like(toks)})
    mask_b = torch.cat([torch.ones(1, 3), torch.zeros(1, 3)], dim=1).long()  # right-pad 3
    b = model.encode_text({"input_ids": toks, "attention_mask": mask_b})
    assert not torch.allclose(a, b)  # the mask is actually fed to the encoder


def test_native_joint_space_is_identity():
    model = SigLIP2(_small_base(), joint_dim=32)  # == native dim
    assert isinstance(model.joint_head, torch.nn.Identity)
    assert model.encode_image(torch.randn(1, 3, 64, 64)).shape == (1, 32)


# ------------------------------------------------------------ collator glue
class NoMaskTokenizer:
    """SigLIP2-style: returns input_ids only (no attention_mask), right padding, pad = 0."""
    pad_token_id = 0

    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        n = max(len(t.split()) for t in texts)
        ids = [[i + 1 for i, _ in enumerate(t.split())] + [0] * (n - len(t.split())) for t in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


def test_collator_derives_attention_mask():
    coll = ClipCollator(NoMaskTokenizer(), context_length=8, grid=4)

    def s(summary):
        return {"image": torch.full((3, 8, 8), 1.0), "summary": summary,
                "dense": [], "dense_text": "", "hard_negs": [], "cf_cap": None,
                "translated": None, "keywords": [], "region_kws": [],
                "region_cov": np.zeros((0, 4, 4), np.float32)}

    batch = coll([s("a b"), s("a b c d")])
    ids = batch["global_tokens"]["input_ids"]
    am = batch["global_tokens"]["attention_mask"]
    assert am.shape == ids.shape and am.dtype == torch.long
    assert int(am[0].sum()) == 2 and int(am[1].sum()) == 4  # one per real token
    assert (ids[am == 0] == coll.tokenizer.pad_token_id).all()


if __name__ == "__main__":
    for fn in (test_variant_info, test_wrapper_shapes_and_grads,
               test_attention_mask_changes_output, test_native_joint_space_is_identity,
               test_collator_derives_attention_mask):
        fn()
        print(f"ok: {fn.__name__}")
    print("all siglip2 tests passed")
