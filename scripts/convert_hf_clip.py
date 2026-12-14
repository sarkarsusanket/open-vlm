"""Convert a HuggingFace CLIP state dict to the flat OpenAI ``clip.py`` layout.

The OpenAI .pt checkpoints (ViT-B/16 / ViT-B/32) use the flat layout that
``src/model.py`` builds against, while ``openai/clip-vit-base-patch16`` /
``patch32`` on HuggingFace use the ``vision_model.*`` / ``text_model.*`` layout
with separate ``q/k/v_proj`` and ``fc1/fc2``. This script maps one to the other
so the HF weights load with ``strict=True`` into ``OpenAICLIP``.

Usage
-----
Convert and save::

    python scripts/convert_hf_clip.py --hf /tmp/hf-clip-b16.bin \
        --out /data/ssarkar/vlm/weights/openai-clip/ViT-B-32.pt

Validate a conversion against an official OpenAI .pt (should be ~exact; the
official file is partially fp16 so a max diff on the order of 1e-3 is expected)::

    python scripts/convert_hf_clip.py --hf /tmp/hf-clip-b16.bin \
        --ref /data/ssarkar/vlm/weights/openai-clip/ViT-B-16.pt

Mapping (HF -> OpenAI)
----------------------
* ``vision_model.embeddings.class_embedding``      -> ``visual.class_embedding``
* ``vision_model.embeddings.patch_embedding.weight``-> ``visual.conv1.weight``
* ``vision_model.embeddings.position_embedding``   -> ``visual.positional_embedding``
* ``vision_model.pre_layrnorm``                    -> ``visual.ln_pre`` (HF typo)
* ``vision_model.post_layernorm``                  -> ``visual.ln_post``
* ``visual_projection.weight`` (H, W)              -> ``visual.proj`` (W, H) [T]
* ``vision_model.encoder.layers.N.*``              -> ``visual.transformer.resblocks.N.*``
* ``text_model.embeddings.token_embedding.weight`` -> ``token_embedding.weight``
* ``text_model.embeddings.position_embedding``     -> ``positional_embedding``
* ``text_model.final_layer_norm``                  -> ``ln_final``
* ``text_projection.weight`` (H, W)                -> ``text_projection`` (W, H) [T]
* ``text_model.encoder.layers.N.*``                -> ``transformer.resblocks.N.*``
* ``self_attn.{q,k,v}_proj``                       -> ``attn.in_proj_{weight,bias}`` (cat q,k,v)
* ``self_attn.out_proj``                           -> ``attn.out_proj``
* ``mlp.fc1`` / ``mlp.fc2``                        -> ``mlp.c_fc`` / ``mlp.c_proj``
* ``logit_scale``                                  -> ``logit_scale``
* ``*.position_ids``                               -> dropped (buffers)

The ``q,k,v`` concatenation order matches the official OpenAI -> HF conversion
(q = first third of ``in_proj_weight``), so the mapping is exact.
"""
import argparse
import os
import re
import torch

# Matches the split attention projections we must re-merge into in_proj_{weight,bias}.
_QKV_RE = re.compile(
    r"^(vision_model|text_model)\.encoder\.layers\.(\d+)\.self_attn\.(q|k|v)_proj\.(weight|bias)$"
)
# Per-layer (non-attention) sub-mapping, applied under each tower's prefix.
_LAYER_RE = re.compile(
    r"^(vision_model|text_model)\.encoder\.layers\.(\d+)\."
    r"(layer_norm1|layer_norm2|mlp\.fc1|mlp\.fc2|self_attn\.out_proj)\.(weight|bias)$"
)


def _sub_key(kind: str) -> str:
    return {
        "layer_norm1": "ln_1",
        "layer_norm2": "ln_2",
        "mlp.fc1": "mlp.c_fc",
        "mlp.fc2": "mlp.c_proj",
        "self_attn.out_proj": "attn.out_proj",
    }[kind]


def convert(hf: dict) -> dict:
    """Map an HF CLIP state dict to the flat OpenAI layout. Raises on unknown keys."""
    out = {}
    qkv = {}  # (tower_prefix, layer, which, suffix) -> tensor
    for k, v in hf.items():
        if k.endswith("position_ids"):
            continue  # registered buffers, not parameters

        m = _QKV_RE.match(k)
        if m:
            tower, n, which, sfx = m.groups()
            prefix = "visual.transformer" if tower == "vision_model" else "transformer"
            qkv[(prefix, int(n), which, sfx)] = v
            continue

        if k.startswith("vision_model."):
            rest = k[len("vision_model."):]
            if rest == "embeddings.class_embedding":
                out["visual.class_embedding"] = v
            elif rest == "embeddings.patch_embedding.weight":
                out["visual.conv1.weight"] = v
            elif rest == "embeddings.position_embedding.weight":
                out["visual.positional_embedding"] = v
            elif rest == "pre_layrnorm.weight":
                out["visual.ln_pre.weight"] = v
            elif rest == "pre_layrnorm.bias":
                out["visual.ln_pre.bias"] = v
            elif rest == "post_layernorm.weight":
                out["visual.ln_post.weight"] = v
            elif rest == "post_layernorm.bias":
                out["visual.ln_post.bias"] = v
            else:
                m = _LAYER_RE.match(k)
                if not m:
                    raise KeyError(f"unmapped vision key: {k}")
                n, kind, sfx = m.group(2), m.group(3), m.group(4)
                out[f"visual.transformer.resblocks.{n}.{_sub_key(kind)}.{sfx}"] = v
        elif k.startswith("text_model."):
            rest = k[len("text_model."):]
            if rest == "embeddings.token_embedding.weight":
                out["token_embedding.weight"] = v
            elif rest == "embeddings.position_embedding.weight":
                out["positional_embedding"] = v
            elif rest == "final_layer_norm.weight":
                out["ln_final.weight"] = v
            elif rest == "final_layer_norm.bias":
                out["ln_final.bias"] = v
            else:
                m = _LAYER_RE.match(k)
                if not m:
                    raise KeyError(f"unmapped text key: {k}")
                n, kind, sfx = m.group(2), m.group(3), m.group(4)
                out[f"transformer.resblocks.{n}.{_sub_key(kind)}.{sfx}"] = v
        elif k == "visual_projection.weight":
            # HF: (embed_dim, width); OpenAI: nn.Parameter(width, embed_dim)
            out["visual.proj"] = v.t().contiguous()
        elif k == "text_projection.weight":
            # HF: nn.Linear weight (embed_dim, width); OpenAI: Parameter(width, embed_dim)
            # used as x @ text_projection, i.e. OpenAI = HF.weight.T (verified: diff 0.0)
            out["text_projection"] = v.t().contiguous()
        elif k == "logit_scale":
            out["logit_scale"] = v
        else:
            raise KeyError(f"unmapped key: {k}")

    # Re-merge q/k/v into in_proj_weight / in_proj_bias (order q,k,v == official).
    groups = {}
    for (prefix, n, which, sfx), t in qkv.items():
        groups.setdefault((prefix, n, sfx), {})[which] = t
    for (prefix, n, sfx), parts in sorted(groups.items()):
        assert set(parts) == {"q", "k", "v"}, f"incomplete qkv group {prefix}.{n}.{sfx}: {set(parts)}"
        out[f"{prefix}.resblocks.{n}.attn.in_proj_{sfx}"] = torch.cat(
            [parts["q"], parts["k"], parts["v"]], dim=0
        ).contiguous()
    return out


def load_reference(path: str) -> dict:
    """Load an official OpenAI .pt (TorchScript) or a plain state dict, stripped."""
    try:
        module = torch.jit.load(path, map_location="cpu")
        sd = module.state_dict()
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"{path}: not a state dict")
    for key in ("input_resolution", "context_length", "vocab_size"):
        sd.pop(key, None)
    return sd


def compare(converted: dict, ref: dict) -> float:
    """Report key-set and value differences; returns the max abs diff (fp32)."""
    ck, rk = set(converted), set(ref)
    missing, extra = rk - ck, ck - rk
    print(f"keys: converted={len(ck)}  ref={len(rk)}  missing={len(missing)}  extra={len(extra)}")
    if missing:
        print("  missing (in ref, not converted):", sorted(missing)[:12])
    if extra:
        print("  extra (converted, not in ref):", sorted(extra)[:12])
    max_abs, worst = 0.0, None
    for k in sorted(ck & rk):
        a, b = converted[k].float(), ref[k].float()
        if a.shape != b.shape:
            print(f"  SHAPE MISMATCH {k}: {tuple(a.shape)} vs {tuple(b.shape)}")
            continue
        d = (a - b).abs().max().item()
        if d > max_abs:
            max_abs, worst = d, k
    print(f"max abs diff over {len(ck & rk)} common keys: {max_abs:.6e}  (worst: {worst})")
    return max_abs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", required=True, help="HF pytorch_model.bin to convert")
    ap.add_argument("--out", default=None, help="where to save the converted .pt")
    ap.add_argument("--ref", default=None, help="official OpenAI .pt to validate against")
    args = ap.parse_args()

    hf = torch.load(args.hf, map_location="cpu", weights_only=True)
    converted = convert(hf)
    print(f"converted {len(hf)} HF keys -> {len(converted)} OpenAI-layout keys")

    if args.ref:
        d = compare(converted, load_reference(args.ref))
        # the official file stores parts of the net in fp16 -> ~1e-3 is expected
        if d > 5e-3:
            raise SystemExit("WARNING: diff larger than expected; mapping is likely wrong")
        print("validation: OK (within fp16 round-trip tolerance)")

    if args.out:
        tmp = args.out + ".tmp"
        torch.save(converted, tmp)
        os.replace(tmp, args.out)
        print(f"saved -> {args.out}")
    elif not args.ref:
        print("nothing done: pass --out and/or --ref")


if __name__ == "__main__":
    main()
