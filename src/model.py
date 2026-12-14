"""OpenAI CLIP (ViT-B/16, ViT-B/32) built to match the official .pt state dicts.

The class layout mirrors the OpenAI ``clip.py`` model exactly, so the official
TorchScript checkpoints (``ViT-B-16.pt`` / ``ViT-B-32.pt``, or a plain state dict
converted from HuggingFace) load with ``strict=True``::

    visual.{conv1, class_embedding, positional_embedding, ln_pre, ln_post, proj,
           transformer.resblocks.N.{attn, ln_1, mlp.c_fc, mlp.c_proj, ln_2}}
    token_embedding, positional_embedding, ln_final, text_projection,
    transformer.resblocks.N.{attn, ln_1, mlp.c_fc, mlp.c_proj, ln_2}
    logit_scale

Both towers are trained end to end (no frozen backbone, no projection head):
the native 512-d CLIP joint space IS the shared embedding space. The ViT always
emits (CLS, patches) without coalescing them; the CLS token is used for every
text<->image loss and the patch tokens feed the region loss wherever masks are
given. The text tower pools at the EOS token (right padding, pad == EOS == 49407).
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "3")

from collections import OrderedDict
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)

    def attention(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        return self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)[0]

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        x = x + self.attention(self.ln_1(x), attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        for block in self.resblocks:
            x = block(x, attn_mask)
        return x


class VisionTransformer(nn.Module):
    """The CLIP ViT. Always emits patch tokens (never coalesced into one vector).

    ``forward`` returns the projected CLS token (B, output_dim); with
    ``return_patches=True`` it returns (cls, patches) where patches are the
    (B, grid^2, output_dim) patch tokens in the same joint space.
    """

    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int,
                 heads: int, in_channels: int, output_dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=width,
                               kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor, return_patches: bool = False):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)

        if return_patches:
            # LayerNorm is per token, so ln_post(x)[:, 0] == ln_post(x[:, 0]): the CLS output is unchanged.
            x = self.ln_post(x)
            x = x @ self.proj
            return x[:, 0], x[:, 1:]  # (B, D) CLS, (B, grid^2, D) patch tokens in the joint space

        x = self.ln_post(x[:, 0, :])
        x = x @ self.proj
        return x


class OpenAICLIP(nn.Module):
    """OpenAI CLIP with a flat (official) layout that matches the .pt state dict.

    ``forward_image`` returns the CLS embedding (B, D) or, with
    ``return_patches=True``, a (cls, patches) tuple. ``forward_text`` encodes
    tokenized text (right-padded, pad == EOS) and pools at the EOS token, i.e. the
    last non-padding position. Both outputs live in the native joint space (D).
    """

    def __init__(
        self,
        embed_dim: int = 512,
        image_resolution: int = 224,
        vision_layers: int = 12,
        vision_width: int = 768,
        vision_patch_size: int = 16,
        in_channels: int = 3,
        vocab_size: int = 49408,
        context_length: int = 77,
        transformer_width: int = 512,
        transformer_heads: int = 8,
        transformer_layers: int = 12,
        logit_scale_init: float = float(np.log(1 / 0.07)),
        logit_bias_init: Optional[float] = None,  # None -> official CLIP (no bias); set for SigLIP
    ):
        super().__init__()

        self.visual = VisionTransformer(
            input_resolution=image_resolution,
            patch_size=vision_patch_size,
            width=vision_width,
            layers=vision_layers,
            heads=vision_width // 64,
            output_dim=embed_dim,
            in_channels=in_channels,
        )

        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.transformer = Transformer(transformer_width, transformer_layers, transformer_heads)

        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init)
        # SigLIP-style learnable bias; None keeps the official CLIP layout (no bias in the .pt)
        self.logit_bias = (nn.Parameter(torch.ones([]) * logit_bias_init)
                           if logit_bias_init is not None else None)

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.eos_token_id = vocab_size - 1  # 49407: the <EOT> token, also the CLIP pad token
        self._causal_mask: dict = {}

        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(self.text_projection, std=0.02)

    # ------------------------------------------------------------------ vision
    def forward_image(self, image: torch.Tensor, return_patches: bool = False):
        """CLS embedding (B, D); with return_patches a (cls, patches) tuple."""
        return self.visual(image.type(self.visual.proj.dtype), return_patches=return_patches)

    # ------------------------------------------------------------------- text
    def _causal_attn_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Official CLIP text mask: additive, -inf strictly above the diagonal
        (query i may attend to keys j <= i), 0 elsewhere — see clip.py
        ``CLIP.build_attention_mask``."""
        key = (seq_len, device)
        mask = self._causal_mask.get(key)
        if mask is None:
            mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
            mask.triu_(1)
            if len(self._causal_mask) > 8:
                self._causal_mask.clear()
            self._causal_mask[key] = mask
        return mask

    def forward_text(self, text: torch.Tensor,
                     attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Token ids (B, L) -> EOS-pooled embedding (B, D), unnormalised.

        Matches the official ``CLIP.encode_text``: causal text transformer, pool
        at the EOS token. ``text.argmax(-1)`` (official) == the last non-padding
        position under right padding with pad == EOS == 49407 (this impl), since
        49407 is the highest id in the CLIP vocabulary.
        """
        x = self.token_embedding(text)
        seq_len = x.shape[1]
        x = x + self.positional_embedding[:seq_len].to(x.dtype)

        x = x.permute(1, 0, 2)  # (L, B, D)
        causal = self._causal_attn_mask(seq_len, x.device)
        for block in self.transformer.resblocks:
            x = block(x, causal)
        x = x.permute(1, 0, 2)  # (B, L, D)

        x = self.ln_final(x)

        if attention_mask is None:
            idx = (text == self.eos_token_id).int().argmax(dim=-1)
        else:
            idx = attention_mask.sum(dim=1) - 1
        # Official order: pool the selected row, then project (per-token linear,
        # so projecting all tokens first is equivalent; this is the cheap path).
        x = x @ self.text_projection
        return x[torch.arange(x.shape[0], device=x.device), idx]

    # ----------------------------------------------------------------- logits
    def encode_image(self, image: torch.Tensor, return_patches: bool = False):
        return self.forward_image(image, return_patches=return_patches)

    def encode_text(self, text: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        # accept a dict / BatchEncoding (input_ids + attention_mask) or bare token ids
        if isinstance(text, torch.Tensor):
            return self.forward_text(text, attention_mask)
        return self.forward_text(text["input_ids"], text.get("attention_mask"))

    def logits(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """exp(scale) * <img, txt> (+ bias) for already L2-normalised features, (N_img, N_txt)."""
        out = self.logit_scale.exp() * image_features @ text_features.t()
        if self.logit_bias is not None:
            out = out + self.logit_bias
        return out

    def forward(self, image: torch.Tensor, text: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None):
        image_features = F.normalize(self.forward_image(image), dim=-1)
        text_features = F.normalize(self.forward_text(text, attention_mask), dim=-1)
        logits_per_image = self.logits(image_features, text_features)
        return logits_per_image, logits_per_image.t()


# =============================================================================
# Checkpoint loading: official OpenAI TorchScript .pt files (or converted plain
# state dicts), with the architecture inferred from the weights themselves.
# =============================================================================

DEFAULT_WEIGHTS_DIR = Path("/data/ssarkar/vlm/weights/openai-clip")

# CLIP variants the user trains; both are 512-d joint space, ViT-B/16 -> 14x14
# patches and ViT-B/32 -> 7x7 patches at 224px.
CLIP_VARIANTS = {
    "ViT-B/16": "ViT-B-16.pt",
    "ViT-B/32": "ViT-B-32.pt",
}


def load_clip_state_dict(path: Union[str, Path]) -> dict:
    """Load a CLIP state dict from a TorchScript .pt or a plain state-dict file."""
    path = str(path)
    try:
        module = torch.jit.load(path, map_location="cpu")
        sd = module.state_dict()
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict) or "visual.conv1.weight" not in sd:
        raise ValueError(f"{path}: not a CLIP state dict "
                         f"(expected keys like 'visual.conv1.weight'; got "
                         f"{list(sd)[:5] if isinstance(sd, dict) else type(sd)})")
    sd = dict(sd)
    # scalar config buffers carried by the TorchScript module; the pytorch module
    # stores them as plain attributes instead
    for key in ("input_resolution", "context_length", "vocab_size"):
        sd.pop(key, None)
    return sd


def build_model_from_state_dict(sd: dict,
                                logit_scale_init: float = float(np.log(1 / 0.07)),
                                logit_bias_init: Optional[float] = None) -> OpenAICLIP:
    """Build the OpenAI CLIP architecture whose dimensions are inferred from ``sd`` and
    load the weights strictly.

    Every architectural dimension (patch size, grid, widths, layer counts, vocab,
    context length) is inferred from the weights, so the same call handles B/16
    and B/32. A SigLIP-style ``logit_bias`` may be present in ``sd`` (a fine-tuned
    checkpoint) or absent (an official .pt): when it is absent and ``logit_bias_init``
    is given, the parameter is created (its init value stands); when ``sd`` carries
    it, the loaded value always wins.
    """
    if "visual.conv1.weight" not in sd:
        raise ValueError(f"{list(sd)[:5]}: no 'visual.conv1.weight'; only ViT CLIP variants are supported")

    vision_width = sd["visual.conv1.weight"].shape[0]
    vision_patch_size = int(sd["visual.conv1.weight"].shape[-1])
    grid = int(round((sd["visual.positional_embedding"].shape[0] - 1) ** 0.5))
    image_resolution = vision_patch_size * grid
    vision_layers = max(int(k.split(".")[3]) for k in sd if k.startswith("visual.transformer.resblocks.")) + 1

    embed_dim = sd["text_projection"].shape[1]
    context_length = sd["positional_embedding"].shape[0]
    vocab_size = sd["token_embedding.weight"].shape[0]
    transformer_width = sd["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = max(int(k.split(".")[2]) for k in sd
                             if k.startswith("transformer.resblocks.")) + 1

    if "logit_bias" in sd and logit_bias_init is None:
        # create the parameter so the strict load can fill it; the init value is
        # irrelevant because load_state_dict overwrites it
        logit_bias_init = 0.0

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
    model.load_state_dict(sd, strict=True)
    return model.eval()


def load_clip_checkpoint_state_dict(path: Union[str, Path]) -> dict:
    """Model weights of a Lightning checkpoint (``model.*`` / ``module.*`` prefixed)
    or a plain CLIP state-dict file, returned with the wrapper prefixes stripped."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        sd = obj["state_dict"]
    else:
        sd = obj
    if not isinstance(sd, dict) or "visual.conv1.weight" not in sd:
        # the Lightning wrapper adds a "model." (or "module.") prefix
        if isinstance(sd, dict) and any(k.startswith("model.visual.conv1.weight") for k in sd):
            sd = {k: v for k, v in sd.items() if k.startswith("model.")}
            sd = {k[len("model."):]: v for k, v in sd.items()}
        elif isinstance(sd, dict) and any(k.startswith("module.visual.conv1.weight") for k in sd):
            sd = {k: v for k, v in sd.items() if k.startswith("module.")}
            sd = {k[len("module."):]: v for k, v in sd.items()}
        elif not isinstance(sd, dict) or "visual.conv1.weight" not in sd:
            raise ValueError(f"{path}: not a CLIP (Lightning) checkpoint "
                             f"(expected 'visual.conv1.weight' or 'model.visual.conv1.weight' in the state dict)")
    return sd


def build_model(weight_path: Union[str, Path],
                logit_scale_init: float = float(np.log(1 / 0.07)),
                logit_bias_init: Optional[float] = None) -> OpenAICLIP:
    """Build the OpenAI CLIP from an official .pt / state-dict file (dimensions inferred)."""
    return build_model_from_state_dict(load_clip_state_dict(weight_path), logit_scale_init, logit_bias_init)


def resolve_weight_path(image_model_name: Union[str, Path],
                        weights_dir: Optional[Union[str, Path]] = None) -> Path:
    """Variant name (ViT-B/16, ViT-B/32) -> .pt path; a path is accepted as-is."""
    name = str(image_model_name)
    if name in CLIP_VARIANTS:
        return Path(weights_dir or DEFAULT_WEIGHTS_DIR) / CLIP_VARIANTS[name]
    p = Path(name)
    if p.is_file():
        return p
    # last resort: a bare filename under the weights dir
    p2 = Path(weights_dir or DEFAULT_WEIGHTS_DIR) / name
    if p2.is_file():
        return p2
    raise FileNotFoundError(
        f"CLIP weights not found for {name!r}: expected one of {sorted(CLIP_VARIANTS)} "
        f"under {weights_dir or DEFAULT_WEIGHTS_DIR} or a path to a .pt file")


def get_clip(image_model_name: Union[str, Path] = "ViT-B/16",
             weights_dir: Optional[Union[str, Path]] = None,
             logit_scale_init: float = float(np.log(1 / 0.07)),
             logit_bias_init: Optional[float] = None) -> OpenAICLIP:
    """Load an unfrozen OpenAI CLIP (both towers trainable) from its .pt checkpoint."""
    return build_model(resolve_weight_path(image_model_name, weights_dir),
                       logit_scale_init, logit_bias_init)


def clip_variant_info(image_model_name: Union[str, Path] = "ViT-B/16") -> dict:
    """Static per-variant metadata used by the data pipeline (grid, tokenizer, ...).

    The tokenizer is the same CLIP BPE for both variants (vocab 49408, ctx 77,
    EOS/pad 49407); only the patch size differs.
    """
    name = str(image_model_name)
    if name == "ViT-B/16":
        patch_size, grid = 16, 14
    elif name == "ViT-B/32":
        patch_size, grid = 32, 7
    else:
        raise ValueError(f"unknown CLIP variant {name!r}; expected one of {sorted(CLIP_VARIANTS)}")
    return {
        "name": name,
        "patch_size": patch_size,
        "grid": grid,
        "embed_dim": 512,
        "context_length": 77,
        "vocab_size": 49408,
        "eos_token_id": 49407,
        "pad_token_id": 49407,
        "tokenizer_name": "openai/clip-vit-base-patch16",
    }
