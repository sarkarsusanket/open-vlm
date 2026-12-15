"""OpenAI CLIP (ViT-B/16, ViT-B/32) built to match the official .pt state dicts,
and SigLIP2 (google/siglip2-*) built on the HuggingFace implementation.

The OpenAI CLIP layout mirrors the official ``clip.py`` model exactly, so the
official TorchScript checkpoints (``ViT-B-16.pt`` / ``ViT-B-32.pt``, or a plain
state dict converted from HuggingFace) load with ``strict=True``::

    visual.{conv1, class_embedding, positional_embedding, ln_pre, ln_post, proj,
           transformer.resblocks.N.{attn, ln_1, mlp.c_fc, mlp.c_proj, ln_2}}
    token_embedding, positional_embedding, ln_final, text_projection,
    transformer.resblocks.N.{attn, ln_1, mlp.c_fc, mlp.c_proj, ln_2}
    logit_scale

Both backbones are trained end to end (no frozen backbone). The shared embedding
space is the model's native joint space (512-d for OpenAI CLIP); SigLIP2's native
space is 768-d, so a single shared learnable head (768 -> embed_dim, default 256)
maps both towers into the 256-d joint space (the full width, matching the 256-d
image embeddings). The CLS / pooled summary is used for every text<->image loss
and the patch tokens feed the region loss wherever masks are given. The OpenAI
text tower pools at the EOS token (right padding, pad == EOS == 49407); the
SigLIP2 text tower is bidirectional and pools at the last position (its trained
readout slot with right padding).
"""
import math
import os
import re
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "5")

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
        if isinstance(text, dict) or hasattr(text, "input_ids"):  # plain dict or a tokenizer BatchEncoding
            mask = text.get("attention_mask") if isinstance(text, dict) else getattr(text, "attention_mask", None)
            return self.forward_text(text["input_ids"], mask)
        return self.forward_text(text, attention_mask)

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


class SigLIP2(nn.Module):
    """SigLIP2 (google/siglip2-*) with the exact same interface as ``OpenAICLIP``.

    Wraps the HuggingFace ``SiglipModel`` implementation (the ``google/siglip2-*``
    checkpoints are stored under the ``siglip`` model type), both towers unfrozen:

    * bidirectional text encoder (no causal mask), pooled at the last position —
      the readout slot SigLIP2 is trained with (right padding to max_length);
    * ViT without a CLS token: the image summary is a multi-head attention pooling
      head over the patch tokens;
    * ``logit_scale`` / ``logit_bias`` come from the checkpoint (sigmoid / SigLIP loss).

    The native joint space is 768-d (base) on both sides. A single shared learnable
    ``joint_head`` (768 -> ``joint_dim``, default 256) maps both towers into the
    shared embedding space this repo trains in — the 256-d space of the downstream
    image embeddings. ``joint_dim == native_dim`` trains in the native space
    (``joint_head`` is an identity).

    ``forward_image`` returns the joint-space summary (B, D); with
    ``return_patches=True`` it returns (cls, patches) where patches are the
    (B, grid^2, D) joint-space patch tokens that feed the region loss.
    """

    def __init__(self, base: "nn.Module", joint_dim: int = 256):
        super().__init__()
        native_dim = base.vision_model.embeddings.embed_dim
        self.native_dim = native_dim
        self.embed_dim = joint_dim if joint_dim not in (None, 0) else native_dim
        self.vision_tower = base.vision_model
        self.text_tower = base.text_model
        self.logit_scale = base.logit_scale
        self.logit_bias = base.logit_bias
        # one shared head for both towers: a single joint embedding space.
        self.joint_head = (nn.Identity() if self.embed_dim == native_dim
                           else nn.Linear(native_dim, self.embed_dim))

    # ------------------------------------------------------------------ vision
    def forward_image(self, image: torch.Tensor, return_patches: bool = False):
        """Summary embedding (B, D); with return_patches a (cls, patches) tuple."""
        out = self.vision_tower(pixel_values=image)
        cls = self.joint_head(out.pooler_output)
        if return_patches:
            return cls, self.joint_head(out.last_hidden_state)
        return cls

    # ------------------------------------------------------------------- text
    def forward_text(self, text: torch.Tensor,
                     attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Token ids (B, L) -> joint-space embedding (B, D), unnormalised.

        Pooled at the last position, as SigLIP2 is trained (right padding; the last
        slot is the learned readout). ``attention_mask`` (0/1, same layout as
        ``input_ids``) masks the padded positions inside the bidirectional encoder.
        """
        out = self.text_tower(input_ids=text, attention_mask=attention_mask)
        return self.joint_head(out.pooler_output)

    # ----------------------------------------------------------------- logits
    def encode_image(self, image: torch.Tensor, return_patches: bool = False):
        return self.forward_image(image, return_patches=return_patches)

    def encode_text(self, text: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        if isinstance(text, dict) or hasattr(text, "input_ids"):  # plain dict or a tokenizer BatchEncoding
            mask = text.get("attention_mask") if isinstance(text, dict) else getattr(text, "attention_mask", None)
            return self.forward_text(text["input_ids"], mask)
        return self.forward_text(text, attention_mask)

    def logits(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """exp(scale) * <img, txt> + bias for already L2-normalised features, (N_img, N_txt)."""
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
# state dicts), with the architecture inferred from the weights themselves; and
# SigLIP2 from the HuggingFace Hub (or a local model directory).
# =============================================================================

DEFAULT_WEIGHTS_DIR = Path("/data/ssarkar/vlm/weights/openai-clip")

# CLIP variants the user trains; both are 512-d joint space, ViT-B/16 -> 14x14
# patches and ViT-B/32 -> 7x7 patches at 224px.
CLIP_VARIANTS = {
    "ViT-B/16": "ViT-B-16.pt",
    "ViT-B/32": "ViT-B-32.pt",
}

# SigLIP2 variants the user trains (bare name -> HF repo). The trailing number is
# the image resolution in pixels; the native joint space of the base models is 768-d
# and the trained shared space is 256-d (see SigLIP2 / `embed_dim` in config.yaml).
SIGLIP2_VARIANTS = {
    "siglip2-base-patch32-256": "google/siglip2-base-patch32-256",
    "siglip2-base-patch16-256": "google/siglip2-base-patch16-256",
    "siglip2-large-patch16-256": "google/siglip2-large-patch16-256",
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


def build_model(weight_path: Union[str, Path],
                logit_scale_init: float = float(np.log(1 / 0.07)),
                logit_bias_init: Optional[float] = None) -> OpenAICLIP:
    """Build the OpenAI CLIP architecture from a checkpoint's state dict.

    Every architectural dimension (patch size, grid, widths, layer counts, vocab,
    context length) is inferred from the weights, so the same call handles B/16
    and B/32.
    """
    sd = load_clip_state_dict(weight_path)
    if "visual.conv1.weight" not in sd:
        raise ValueError(f"{weight_path}: no 'visual.conv1.weight'; only ViT CLIP variants are supported")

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
    # A SigLIP-style bias is added on top of the checkpoint (which has none), so it is the
    # only key the state dict may legitimately lack.
    if logit_bias_init is not None:
        missing = set(model.state_dict()) - set(sd)
        assert missing == {"logit_bias"}, f"unexpected missing keys: {missing}"
        model.load_state_dict(sd, strict=False)
    else:
        model.load_state_dict(sd, strict=True)
    return model.eval()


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


def is_siglip2(image_model_name: Union[str, Path]) -> bool:
    """True for any SigLIP2 name (bare variant, google/siglip2-... or a local dir)."""
    return "siglip" in str(image_model_name).lower()


def resolve_siglip2_name(image_model_name: Union[str, Path]) -> str:
    """Bare variant name -> HF repo id; repo ids and local model dirs pass through."""
    name = str(image_model_name)
    if name in SIGLIP2_VARIANTS:
        return SIGLIP2_VARIANTS[name]
    if "/" in name:  # an HF repo id like google/siglip2-base-patch32-256
        return name
    p = Path(name)
    if (p / "config.json").is_file():
        return str(p)
    raise FileNotFoundError(
        f"SigLIP2 weights not found for {name!r}: expected one of {sorted(SIGLIP2_VARIANTS)}, "
        f"an HF repo id (e.g. google/siglip2-base-patch32-256) or a local model directory")


def build_siglip2(image_model_name: Union[str, Path],
                  joint_dim: int = 256,
                  pretrained: bool = True) -> SigLIP2:
    """Load an unfrozen SigLIP2 (both towers trainable) and add the shared joint head.

    ``joint_dim`` is the shared embedding space dimension (default 256 — the whole
    256-d space, matching the 256-d image embeddings). Set it to the tower's native
    dimension (768 for base) to train in the native space instead (no head).
    """
    name = resolve_siglip2_name(image_model_name)
    from transformers import AutoConfig, AutoModel  # lazy: model.py imports without transformers
    if pretrained:
        base = AutoModel.from_pretrained(name)
    else:  # random weights (tests / scratch architectures)
        base = AutoModel.from_config(AutoConfig.from_pretrained(name))
    return SigLIP2(base, joint_dim=joint_dim).eval()


def get_model(image_model_name: Union[str, Path] = "ViT-B/16",
              weights_dir: Optional[Union[str, Path]] = None,
              joint_dim: Optional[int] = None,
              logit_scale_init: float = float(np.log(1 / 0.07)),
              logit_bias_init: Optional[float] = None):
    """Load the unfrozen backbone selected by ``image_model_name`` (both towers trainable).

    * ``"ViT-B/16"`` / ``"ViT-B/32"`` / a .pt path -> ``OpenAICLIP`` (native 512-d joint space).
    * ``"siglip2-base-patch32-256"`` / ``google/siglip2-...`` -> ``SigLIP2``; the shared joint
      space is ``joint_dim`` (default 256 — the full 256-d space; 768 = the native space).
    """
    name = str(image_model_name)
    if is_siglip2(name):
        return build_siglip2(name, joint_dim=joint_dim if joint_dim else 256)
    return build_model(resolve_weight_path(name, weights_dir),
                       logit_scale_init, logit_bias_init)


# back-compat alias (older scripts / load.py expect get_clip)
get_clip = get_model


def clip_variant_info(image_model_name: Union[str, Path] = "ViT-B/16") -> dict:
    """Static per-variant metadata used by the data pipeline (grid, tokenizer, ...).

    OpenAI CLIP: same BPE tokenizer for both variants (vocab 49408, ctx 77,
    EOS/pad 49407); only the patch size differs. SigLIP2 (parsed from the name
    ``siglip2-<size>-patch<P>-<R>``): Gemma-style tokenizer (vocab 256000, ctx 64,
    pad 0 / eos 1), grid = R/P, and the 0.5/0.5 image normalisation (OpenAI CLIP uses
    its own statistics). ``embed_dim`` is the native tower output (the trained shared
    space is set by the model's ``embed_dim`` hparam, 256 for SigLIP2).
    """
    name = str(image_model_name)
    if name == "ViT-B/16":
        patch_size, grid = 16, 14
    elif name == "ViT-B/32":
        patch_size, grid = 32, 7
    elif is_siglip2(name):
        m = re.search(r"siglip2-[a-z0-9]+-patch(\d+)-(\d+)", name.lower())
        if not m:
            raise ValueError(
                f"cannot parse SigLIP2 variant {name!r} (expected 'siglip2-<size>-patch<P>-<R>', "
                f"e.g. siglip2-base-patch32-256 or google/siglip2-base-patch32-256)")
        patch_size, image_size = int(m.group(1)), int(m.group(2))
        if image_size % patch_size != 0:
            raise ValueError(f"{name}: image size {image_size} is not divisible by patch size {patch_size}")
        return {
            "name": name,
            "patch_size": patch_size,
            "grid": image_size // patch_size,
            "image_resolution": image_size,
            "embed_dim": 768,
            "context_length": 64,
            "vocab_size": 256000,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "tokenizer_name": resolve_siglip2_name(name),
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }
    else:
        raise ValueError(
            f"unknown variant {name!r}; expected one of {sorted(CLIP_VARIANTS)} "
            f"or a SigLIP2 name (siglip2-<size>-patch<P>-<R> / google/siglip2-...)")
    return {
        "name": name,
        "patch_size": patch_size,
        "grid": grid,
        "embed_dim": 512,
        "image_resolution": 224,
        "context_length": 77,
        "vocab_size": 49408,
        "eos_token_id": 49407,
        "pad_token_id": 49407,
        "tokenizer_name": "openai/clip-vit-base-patch16",
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
