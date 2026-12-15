"""Render the ST-CLIP top-5 text->image-pair retrieval showcase (from showcase.json).

Style matches /data/susanket/vlm/data-change-v2/final_montage.png:
white background, before|after with red divider, red query caption, gray meta line.

Usage:  python scripts/render_showcase.py
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from showcase_retrieval import DATA_ROOT, OUT_DIR, load_rows  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

W = 500                      # cell width
M = 14                       # side margin
HALF = 234                   # half-size of the before|after image
DIV = 3                      # red divider width
RED = (206, 32, 32)
DARK = (25, 25, 25)
GRAY = (118, 118, 118)
LIGHT = (150, 150, 150)
HILITE = (233, 247, 233)
WHITE = (255, 255, 255)

F_LABEL = ImageFont.truetype(FONT, 11)
F_CAP = ImageFont.truetype(FONTB, 15)
F_ENTRY = ImageFont.truetype(FONT, 13)
F_RANK = ImageFont.truetype(FONTB, 13)
F_SIM = ImageFont.truetype(FONT, 12)
F_META = ImageFont.truetype(FONT, 11)
F_TITLE = ImageFont.truetype(FONTB, 20)
F_SUB = ImageFont.truetype(FONT, 12)


def wrap(draw, text, font, maxw, maxlines):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > maxlines:
        lines = lines[:maxlines]
        while lines and draw.textlength(lines[-1] + " …", font=font) > maxw:
            lines[-1] = lines[-1][:-2].rstrip()
        lines[-1] = lines[-1].rstrip() + " …"
    return lines


def pair_image(rows, idx) -> Image.Image:
    r = rows[idx]
    pre = Image.open(DATA_ROOT / r["pre_image"]).convert("RGB").resize((HALF, HALF), Image.Resampling.BICUBIC)
    post = Image.open(DATA_ROOT / r["post_image"]).convert("RGB").resize((HALF, HALF), Image.Resampling.BICUBIC)
    im = Image.new("RGB", (2 * HALF + DIV, HALF), WHITE)
    im.paste(pre, (0, 0))
    im.paste(post, (HALF + DIV, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([HALF, 0, HALF + DIV - 1, HALF - 1], fill=RED)
    return im


def render_cell(rows, s) -> Image.Image:
    """One showcase cell: query caption, top-1 pair image, ranked top-5, meta."""
    tmp = Image.new("RGB", (10, 10), WHITE)
    d = ImageDraw.Draw(tmp)
    textw = W - 2 * M
    qcap = s["cap"].strip()

    # --- measure everything first
    q_lines = wrap(d, qcap, F_CAP, textw, 3)
    entry_lines = []
    for t in s["top5"]:
        leadw = 18 + d.textlength(f"cos {t['sim']:+.4f}", font=F_SIM) + 10
        if t["correct"]:
            leadw += d.textlength("★", font=F_RANK) + 6
        cap_lines = wrap(d, t["caption"], F_ENTRY, max(60, textw - leadw - 2), 2)
        entry_lines.append((t, cap_lines))
    meta = meta_text(s)
    m_lines = wrap(d, meta, F_META, textw, 2)

    y = 10
    y += 14                                   # "QUERY" label
    y += len(q_lines) * 20 + 10               # query caption
    y_img = y
    y += HALF + 12                            # image
    y += 20                                   # "TOP-5" label
    entry_h = [0] * len(entry_lines)
    for i, (t, cl) in enumerate(entry_lines):
        entry_h[i] = 18 if len(cl) == 1 else 35
        y += entry_h[i] + (5 if i < 4 else 0)
    y += 10
    y += len(m_lines) * 14 + 12               # meta + bottom pad
    H = max(y, 620)

    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    y = 10
    d.text((M, y), "QUERY CAPTION  (text input)", font=F_LABEL, fill=LIGHT)
    badge = badge_text(s)
    d.text((W - M - d.textlength(badge, font=F_RANK), y - 1), badge, font=F_RANK, fill=RED)
    y += 24
    for ln in q_lines:
        d.text((M, y), ln, font=F_CAP, fill=RED)
        y += 20
    y += 10

    pimg = pair_image(rows, s["top5"][0]["pair"])
    im.paste(pimg, ((W - (2 * HALF + DIV)) // 2, y_img))
    y = y_img + HALF + 12

    d.text((M, y), f"TOP-5 RETRIEVED IMAGE PAIRS  (bank: {len(rows):,} val pairs)", font=F_LABEL, fill=LIGHT)
    y += 20
    for i, (t, cl) in enumerate(entry_lines):
        if t["correct"]:
            d.rectangle([M - 4, y - 2, W - M + 4, y + entry_h[i] - 3], fill=HILITE)
        d.text((M, y), f"{i + 1}", font=F_RANK, fill=RED)
        sim = f"cos {t['sim']:+.4f}"
        d.text((M + 18, y + 1), sim, font=F_SIM, fill=GRAY)
        leadw = 18 + d.textlength(sim, font=F_SIM) + 10
        if t["correct"]:
            star = "★"
            d.text((M + leadw, y), star, font=F_RANK, fill=RED)
            leadw += d.textlength(star, font=F_RANK) + 6
        for j, ln in enumerate(cl):
            d.text((M + leadw if j == 0 else M + leadw - 2, y + j * 17), ln, font=F_ENTRY, fill=DARK)
        y += entry_h[i] + (5 if i < 4 else 0)
    y += 8
    for ln in m_lines:
        d.text((M, y), ln, font=F_META, fill=GRAY)
        y += 14
    return im


def badge_text(s) -> str:
    if s["kind"] == "change":
        return f"correct pair ranked #{s['rank']} of 2,523"
    return f"top-5 all no-change  ({int(s['nc_frac'] * 5)}/5)"


def meta_text(s) -> str:
    if s["kind"] == "change":
        return (f"query pair: {s['id']} ({s['dataset']}, changed) · "
                f"★ = the pair this caption describes · chance of #1 ≈ 1/2,523")
    return (f"no-change query · {int(s['nc_frac'] * 5)}/5 of the top-5 retrieved pairs are no-change "
            f"({s['n_correct']:,} correct pairs in bank) · pre ≡ after")


def main():
    data = json.loads((OUT_DIR / "showcase.json").read_text())
    rows = load_rows(DATA_ROOT, "val")
    samples = data["samples"]

    # individual cells
    cells = []
    for i, s in enumerate(samples, 1):
        cell = render_cell(rows, s)
        cells.append(cell)
        tag = "change" if s["kind"] == "change" else "nochange"
        fn = OUT_DIR / f"sample_{i:02d}_{tag}_{s['top5'][0]['id'].replace('/', '_')}.png"
        cell.save(fn)
    print(f"saved {len(cells)} individual samples")

    # montage: 3 cols x 4 rows + title banner
    cols = 3
    rows_n = (len(cells) + cols - 1) // cols
    gap = 26
    title_h = 64
    cw = max(c.width for c in cells)
    ch = max(c.height for c in cells)
    MW = cols * cw + (cols + 1) * gap
    MH = title_h + rows_n * ch + (rows_n + 1) * gap
    mont = Image.new("RGB", (MW, MH), WHITE)
    d = ImageDraw.Draw(mont)
    d.text((gap, 16), "ST-CLIP — top-5 text → image-pair retrieval (final model)", font=F_TITLE, fill=DARK)
    d.text((gap, 44), "query caption (red) → ranked image pairs from the 2,523-pair / 5,299-caption val bank · "
                      "★ + highlight = the pair the query describes · no-change queries retrieve no-change pairs",
           font=F_SUB, fill=GRAY)
    for i, c in enumerate(cells):
        r, col = divmod(i, cols)
        x = gap + col * (cw + gap) + (cw - c.width) // 2
        y = title_h + gap + r * (ch + gap) + (ch - c.height) // 2
        mont.paste(c, (x, y))
    out = OUT_DIR / "showcase_montage.png"
    mont.save(out)
    print(f"saved montage {out}  ({MW}x{MH})")


if __name__ == "__main__":
    main()
