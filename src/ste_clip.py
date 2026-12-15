"""ST-CLIP: the base (12-epoch) CLIP + a spatio-temporal encoder (3D RoPE) on top.

Architecture
------------
* Base: OpenAICLIP (ViT-B/32, SigLIP, 512-d joint space) warm-started from the
  12-epoch Lightning checkpoint.
* Vision tower: each frame of the pair is encoded separately; the LAST 50% of the
  transformer blocks are trainable, everything else (conv1, embeddings, first-half
  blocks, ln_post, proj) is frozen.
* Text tower: the LAST 50% of the transformer blocks are trainable; embeddings,
  first-half blocks, ln_final and text_projection are frozen.
* STE (fully trainable): takes [CLS_b, patches_b, CLS_a, patches_a] of the pair,
  fuses them with 3D-RoPE attention over (t, h, w), and its readout token is the
  bi-temporal CLS embedding used for the contrastive loss.
* logit_scale / logit_bias stay trainable (they calibrate the joint space).

Freeze rule (per request): only the last 50% layers of both towers + the STE are
updated; the two SigLIP scalars are the standard exception.
"""
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from model import OpenAICLIP
from ste import SpatioTemporalEncoder


def load_base_clip(ckpt_path: Union[str, Path]) -> OpenAICLIP:
    """Build the base OpenAICLIP and load a Lightning training checkpoint into it.

    The architecture is inferred from the state dict (same rules as
    ``model.build_model``), so any ViT-B/16 or ViT-B/32 Lightning ckpt works.
    """
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        sd = ck["state_dict"]
    else:
        sd = ck
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}

    vision_width = sd["visual.conv1.weight"].shape[0]
    vision_patch_size = int(sd["visual.conv1.weight"].shape[-1])
    grid = int(round((sd["visual.positional_embedding"].shape[0] - 1) ** 0.5))
    image_resolution = vision_patch_size * grid
    vision_layers = max(int(k.split(".")[3]) for k in sd
                        if k.startswith("visual.transformer.resblocks.")) + 1

    embed_dim = sd["text_projection"].shape[1]
    context_length = sd["positional_embedding"].shape[0]
    vocab_size = sd["token_embedding.weight"].shape[0]
    transformer_width = sd["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = max(int(k.split(".")[2]) for k in sd
                             if k.startswith("transformer.resblocks.")) + 1

    logit_bias_init = None
    if "logit_bias" in sd:
        logit_bias_init = float(sd["logit_bias"].item())
    logit_scale_init = float(sd["logit_scale"].item())

    model = OpenAICLIP(
        embed_dim=embed_dim,
        image_resolution=image_resolution,
        vision_layers=vision_layers,
        vision_width=vision_width,
        vision_patch_size=vision_patch_size,
        vocab_size=vocab_size,
        context_length=context_length,
        transformer_width=transformer_width,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
        logit_scale_init=logit_scale_init,
        logit_bias_init=logit_bias_init,
    )
    missing = set(model.state_dict()) - set(sd)
    assert not missing, f"checkpoint lacks keys: {sorted(missing)}"
    model.load_state_dict(sd, strict=True)
    model.grid = grid  # convenience: spatial grid of the base tower
    return model


def freeze_first_half(base: OpenAICLIP, train_frac: float = 0.5) -> Tuple[int, int]:
    """Freeze everything except the last ``train_frac`` of each tower's blocks.

    Trainable afterwards: visual.resblocks[half:], text resblocks[half:],
    logit_scale, logit_bias. Returns the (vision_cut, text_cut) block indices.
    """
    n_vis = len(base.visual.transformer.resblocks)
    n_txt = len(base.transformer.resblocks)
    cut_vis = n_vis - int(round(n_vis * train_frac))
    cut_txt = n_txt - int(round(n_txt * train_frac))

    for name, p in base.named_parameters():
        trainable = (
            name.startswith(f"visual.transformer.resblocks.{cut_vis}.")
            or any(name.startswith(f"visual.transformer.resblocks.{i}.")
                   for i in range(cut_vis, n_vis))
            or name.startswith(f"transformer.resblocks.{cut_txt}.")
            or any(name.startswith(f"transformer.resblocks.{i}.")
                   for i in range(cut_txt, n_txt))
            or name in ("logit_scale", "logit_bias")
        )
        p.requires_grad_(trainable)
    return cut_vis, cut_txt


class STCLIP(nn.Module):
    """Bi-temporal CLIP: base towers (last-half trainable) + STE readout for the loss.

    ``forward(before, after, text, attention_mask)`` returns (logits_img2txt, logits_txt2img)
    in the base joint space — i.e. it IS a drop-in CLIP model whose image embedding is the
    STE's bi-temporal CLS.
    """

    def __init__(self, base: OpenAICLIP, ste: SpatioTemporalEncoder,
                 train_frac: float = 0.5):
        super().__init__()
        self.base = base
        self.ste = ste
        self.grid = int(round((base.visual.positional_embedding.shape[0] - 1) ** 0.5))
        self.train_frac = train_frac
        self.cut_vis, self.cut_txt = freeze_first_half(base, train_frac)
        # cached 3D positions for [CLS_b, P_b, CLS_a, P_a]
        g = self.grid
        h, w = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
        sp = torch.stack([h.flatten(), w.flatten()], -1).float()          # (g*g, 2)
        centre = sp.mean(0, keepdim=True)                                 # (1, 2)
        pos = []
        for t in (0.0, 1.0):
            pos.append(torch.cat([torch.full((1, 1), t), centre], -1))
            pos.append(torch.cat([torch.full((g * g, 1), t), sp], -1))
        self.register_buffer("positions", torch.cat(pos, 0).unsqueeze(0), persistent=False)  # (1, L, 3)

    # ------------------------------------------------------------------ encode
    def encode_image_pair(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """(B, D) bi-temporal CLS embedding: CLS + patches of both frames through the STE."""
        cls_b, patch_b = self.base.encode_image(before, return_patches=True)
        cls_a, patch_a = self.base.encode_image(after, return_patches=True)
        tokens = torch.cat([cls_b.unsqueeze(1), patch_b, cls_a.unsqueeze(1), patch_a], dim=1)
        return self.ste(tokens, self.positions.to(tokens.device))

    def encode_text(self, text: torch.Tensor,
                    attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.base.encode_text(text, attention_mask)

    def logits(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        return self.base.logits(image_features, text_features)

    def forward(self, before: torch.Tensor, after: torch.Tensor, text: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None):
        image_features = F.normalize(self.encode_image_pair(before, after), dim=-1)
        text_features = F.normalize(self.encode_text(text, attention_mask), dim=-1)
        logits = self.logits(image_features, text_features)
        return logits, logits.t()


def trainable_param_report(model: STCLIP) -> dict:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ste = sum(p.numel() for p in model.ste.parameters())
    return {"total": tot, "trainable": tr, "frozen": tot - tr, "ste": ste}
