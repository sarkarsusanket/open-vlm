"""Definitive forward check: src/model.py vs the official OpenAI CLIP (clip/model.py).

Loads the official .pt weights into BOTH my OpenAICLIP and the official CLIP class
(fetched from openai/CLIP), then compares encode_image / encode_text / forward on
identical inputs. Text is shaped like real tokenizer output: [SOT, tokens..., EOT,
EOT pad...] so both pooling rules (official argmax == my last-non-pad) coincide.
"""
import importlib.util
import sys

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("clip_official", "/tmp/clip_model_ref.py")
clip_official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clip_official)

sys.path.insert(0, "/home/ssarkar/open-vlm/src")
from model import build_model  # noqa: E402

torch.manual_seed(0)
B = 3
img = torch.randn(B, 3, 224, 224)
fails = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        fails.append(name)

# Text rows shaped like real CLIP tokenizer output (SOT, content, EOT, EOT-pad...).
EOS = 49407
SOT = 49406
ids = torch.full((B, 77), EOS, dtype=torch.long)
content0 = torch.randint(1000, 49407, (12,))
content1 = torch.randint(1000, 49407, (30,))
content2 = torch.randint(1000, 49407, (75,))
ids[0] = torch.cat([torch.tensor([SOT]), content0, torch.full((77 - 13,), EOS).long()])
ids[1] = torch.cat([torch.tensor([SOT]), content1, torch.full((77 - 31,), EOS).long()])
ids[2] = torch.cat([torch.tensor([SOT]), content2, torch.tensor([EOS]).long()])
# EOS positions (first EOT after content): 13, 31, 76
eos_idx = [13, 31, 76]
# attention mask: 1 through the real EOS (inclusive), 0 on padding (pad == EOS)
mask = torch.zeros(B, 77, dtype=torch.long)
mask[0, :14] = 1
mask[1, :32] = 1
mask[2, :77] = 1

def check_variant(label, path, arch, expect_patches):
    print(f"\n=== {label} ===")
    ref = clip_official.CLIP(**arch)
    sd = torch.jit.load(path, map_location="cpu").state_dict()
    for k in ("input_resolution", "context_length", "vocab_size"):
        sd.pop(k, None)
    ref.load_state_dict(sd, strict=True)
    ref.eval()

    m = build_model(path)
    with torch.no_grad():
        ref_img = ref.encode_image(img)
        ref_txt = ref.encode_text(ids)
        ref_li, ref_lt = ref(img, ids)

        my_img, my_pat = m.forward_image(img, return_patches=True)
        my_txt = m.forward_text(ids, mask)
        my_li = m.logits(F.normalize(my_img), F.normalize(my_txt))

    mi = (my_img - ref_img).abs().max().item()
    mt = (my_txt - ref_txt).abs().max().item()
    lg = (my_li - ref_li).abs().max().item()
    check(f"{label}: encode_image == official", mi < 1e-5, f"(maxdiff {mi:.2e})")
    check(f"{label}: encode_text == official", mt < 1e-5, f"(maxdiff {mt:.2e})")
    check(f"{label}: logits == official forward", lg < 1e-5, f"(maxdiff {lg:.2e})")
    check(f"{label}: patch shape {tuple(expect_patches)}",
          tuple(my_pat.shape) == (B, *expect_patches), f"(got {tuple(my_pat.shape)})")

    official_idx = ids.argmax(dim=-1).tolist()
    mine_idx = (mask.sum(1) - 1).tolist()
    check(f"{label}: EOS pool index == official argmax", official_idx == mine_idx,
          f"official={official_idx} (expected {eos_idx})")


ARCH_B16 = dict(embed_dim=512, image_resolution=224, vision_layers=12, vision_width=768,
                vision_patch_size=16, context_length=77, vocab_size=49408,
                transformer_width=512, transformer_heads=8, transformer_layers=12)
ARCH_B32 = dict(ARCH_B16, vision_patch_size=32)

W = "/data/ssarkar/vlm/weights/openai-clip"
check_variant("ViT-B/16", f"{W}/ViT-B-16.pt", ARCH_B16, (196, 512))
check_variant("ViT-B/32", f"{W}/ViT-B-32.pt", ARCH_B32, (49, 512))

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("ALL CHECKS PASSED (matches official OpenAI CLIP)")
