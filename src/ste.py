"""Spatio-temporal encoder (STE) with 3D RoPE, for bi-temporal change captioning.

Design
------
The base CLIP vision tower encodes each time frame (before / after) into a CLS token
plus patch tokens, in the joint embedding space. The STE fuses the two time frames::

    input sequence : [R]  [CLS_b, P_b (g x g)]  [CLS_a, P_a (g x g)]
                     ^ learnable readout token, positioned at the centre of the volume

Every token carries a 3D position (t, h, w): t in {0, 1} is the time step, (h, w) the
patch-grid coordinates (the CLS of a frame sits at the spatial centre of that frame).
3D RoPE splits each attention head into three even-sized groups and applies the usual
1D rotary rotations with frequencies for (t), (h) and (w) respectively, so attention
is relative-position aware in all three axes.

After N blocks the readout token R is the bi-temporal CLS embedding; it is the only
STE output used for the CLIP contrastive loss (the patch tokens only provide
spatio-temporal context).
"""
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def even_split(total: int, parts: int = 3) -> List[int]:
    """Split ``total`` into ``parts`` even chunks, as equal as possible (sum preserved)."""
    if total % 2:
        raise ValueError(f"head_dim {total} must be even for 3D RoPE group sizes")
    base = (total // parts) // 2 * 2          # largest even <= total/parts
    sizes = [base] * parts
    rem = total - sum(sizes)
    i = 0
    while rem > 0:
        sizes[i % parts] += 2
        rem -= 2
        i += 1
    assert sum(sizes) == total and all(s % 2 == 0 for s in sizes)
    return sizes


class Rotary3D(nn.Module):
    """3D rotary embeddings: per-axis (t, h, w) RoPE over even-sized head-dim groups.

    For coordinate value ``v`` of an axis whose group has ``d`` dims, pair ``i``
    (0 <= i < d/2) is rotated by ``v * base^(-2i/d)`` — exactly 1D RoPE, applied
    independently to the temporal / height / width slices of the head.
    """

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.sizes = even_split(head_dim, 3)
        self.inv_freqs: List[torch.Tensor] = []
        for d in self.sizes:
            i = torch.arange(0, d, 2, dtype=torch.float64)
            self.inv_freqs.append((base ** (-i / d)).float())

    def forward(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """positions (N, 3) int/float (t, h, w) -> cos, sin (N, head_dim)."""
        cos_parts, sin_parts = [], []
        for a, (d, inv) in enumerate(zip(self.sizes, self.inv_freqs)):
            v = positions[:, a:a + 1].to(torch.float32)          # (N, 1) coordinate of axis a
            ang = v * inv.to(positions.device).unsqueeze(0)      # (N, d/2), angle per pair
            c, s = ang.cos(), ang.sin()
            # interleaved so element 2i and 2i+1 share angle i (see apply_rope)
            cos_parts.append(torch.repeat_interleave(c, 2, dim=-1))   # (N, d)
            sin_parts.append(torch.repeat_interleave(s, 2, dim=-1))   # (N, d)
        return torch.cat(cos_parts, -1), torch.cat(sin_parts, -1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (..., head_dim) with even last dim; cos/sin (..., head_dim) (paired halves equal)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos[..., 0::2] - x2 * sin[..., 0::2]
    out[..., 1::2] = x1 * sin[..., 1::2] + x2 * cos[..., 1::2]
    return out


class STEBlock(nn.Module):
    """Pre-LN transformer block; RoPE applied to queries and keys of the self-attention."""

    def __init__(self, width: int, heads: int, rope: Rotary3D, mlp_mult: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.ln_1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * mlp_mult),
            nn.GELU(),
            nn.Linear(width * mlp_mult, width),
        )
        self.rope = rope

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(self.ln_1(x)).reshape(B, L, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)      # each (B, H, L, hd)
        cos, sin = cos[:, None], sin[:, None]               # (B, 1, L, hd) for the head axis
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln_2(x))
        return x


class SpatioTemporalEncoder(nn.Module):
    """Fuses the (CLS, patches) of two time frames into one bi-temporal CLS embedding.

    ``tokens`` (B, 2 + 2*g*g, D) laid out as [CLS_b, P_b, CLS_a, P_a];
    ``positions`` (1, L, 3) the (t, h, w) of every token. Returns (B, D).
    """

    def __init__(self, width: int = 512, layers: int = 4, heads: int = 8,
                 mlp_mult: int = 4, rope_base: float = 10000.0):
        super().__init__()
        assert width % heads == 0 and (width // heads) % 2 == 0
        self.readout = nn.Parameter(0.02 * torch.randn(width))
        self.rope = Rotary3D(width // heads, base=rope_base)
        self.blocks = nn.ModuleList(
            [STEBlock(width, heads, self.rope, mlp_mult=mlp_mult) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self._init_weights()

    def _init_weights(self):
        # readout is a normal parameter; blocks use PyTorch defaults (Kaiming-uniform
        # for linears, ones/zeros for LayerNorm) — small residual blocks, stable init.
        with torch.no_grad():
            self.readout.mul_(0.5)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        B, L, D = tokens.shape
        dev = tokens.device
        # readout token at the volume centre (mean position of the token cloud)
        centre = positions.float().mean(dim=1, keepdim=True)          # (1, 1, 3)
        r = self.readout.to(tokens.dtype).view(1, 1, D).expand(B, 1, D)
        x = torch.cat([r, tokens], dim=1)
        pos = torch.cat([centre.to(dev).expand(B, 1, 3), positions.expand(B, L, 3)], dim=1)
        cos, sin = self.rope(pos.reshape(-1, 3))
        cos, sin = cos.reshape(B, L + 1, -1), sin.reshape(B, L + 1, -1)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.ln_post(x[:, 0])
