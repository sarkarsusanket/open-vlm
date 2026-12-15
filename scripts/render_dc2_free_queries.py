"""Render the data-change-v2 free-text query showcase (dc2_free_queries.json).

Same clean card layout as render_free_queries.py: each query as a search box,
its top-5 retrieved pairs as cards (before | after side-by-side, thin white
gap, no divider line). Card text: rank + cos, type · direction, region · years,
the pair's own caption.

Usage:  python scripts/render_dc2_free_queries.py
"""
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# dc2 captions were written by a VLM on before|after composites that carried a red
# divider line, so they sometimes describe "the red line" as if it were a change.
# In this dataset every "red line" mention is that artifact — drop the sentence/clause.
_REDLINEMENTION = re.compile(r"red (?:vertical )?line|vertical red line", re.I)


def clean_caption(text: str) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    keep = [s for s in sents if not _REDLINEMENTION.search(s)]
    text = " ".join(keep)
    text = re.sub(r",\s*with the [^.]*red (?:vertical )?line[^,]*", "", text, flags=re.I)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
    return text if text else "See the image pair."

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from showcase_retrieval import OUT_DIR  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

W = 1440
M = 30
NGAP = 14
NCARDS = 5
CARD_W = (W - 2 * M - (NCARDS - 1) * NGAP) // NCARDS
GAP = 2
HALF = (CARD_W - GAP) // 2
IMG_H = HALF
CAP_LINES = 4
CARD_H = IMG_H + 8 + 16 + 18 + 15 + CAP_LINES * 15 + 10
QUERY_BOX_H = 42
PANEL_H = QUERY_BOX_H + 14 + CARD_H

INK = (28, 32, 42)
NAVY = (35, 52, 105)
GRAY = (118, 122, 130)
BOX_BG = (238, 241, 248)
CARD_BORDER = (224, 227, 233)
WHITE = (255, 255, 255)

F_TITLE = ImageFont.truetype(FONTB, 21)
F_SUB = ImageFont.truetype(FONT, 12)
F_QUERY = ImageFont.truetype(FONTB, 17)
F_BOXNOTE = ImageFont.truetype(FONT, 12)
F_LABEL = ImageFont.truetype(FONT, 9)
F_RANK = ImageFont.truetype(FONTB, 15)
F_SIM = ImageFont.truetype(FONT, 12)
F_TD = ImageFont.truetype(FONTB, 13)
F_META = ImageFont.truetype(FONT, 10)
F_CAP = ImageFont.truetype(FONT, 12)

_HALF_CACHE = {}


def pair_half(path: str) -> Image.Image:
    key = (path, HALF)
    if key not in _HALF_CACHE:
        im = Image.open(path).convert("RGB")
        if im.size != (HALF, HALF):
            im = im.resize((HALF, HALF), Image.Resampling.BICUBIC)
        _HALF_CACHE[key] = im
    return _HALF_CACHE[key]


def wrap(d, text, font, maxw, maxlines):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > maxlines:
        lines = lines[:maxlines]
        tail = lines[-1]
        while len(tail) > 1 and d.textlength(tail + " …", font=font) > maxw:
            tail = tail[:-1].rstrip()
        lines[-1] = tail.rstrip() + " …"
    return lines


def render_panel(d, im, x0, y0, res, note):
    d.rounded_rectangle([x0, y0, x0 + W - 2 * M, y0 + QUERY_BOX_H], radius=9, fill=BOX_BG)
    d.text((x0 + 16, y0 + 11), f"query:  {res['query']}", font=F_QUERY, fill=NAVY)
    d.text((x0 + W - 2 * M - 16 - d.textlength(note, font=F_BOXNOTE), y0 + 15), note,
           font=F_BOXNOTE, fill=GRAY)

    cy = y0 + QUERY_BOX_H + 14
    for i, t in enumerate(res["top5"]):
        cx = x0 + i * (CARD_W + NGAP)
        d.rectangle([cx, cy, cx + CARD_W - 1, cy + CARD_H - 1], fill=WHITE, outline=CARD_BORDER)
        im.paste(pair_half(t["before"]), (cx, cy))
        im.paste(pair_half(t["after"]), (cx + HALF + GAP, cy))
        d.text((cx + HALF / 2 - d.textlength("before", font=F_LABEL) / 2, cy + IMG_H - 11),
               "before", font=F_LABEL, fill=GRAY, stroke_width=2, stroke_fill=WHITE)
        d.text((cx + HALF + GAP + HALF / 2 - d.textlength("after", font=F_LABEL) / 2, cy + IMG_H - 11),
               "after", font=F_LABEL, fill=GRAY, stroke_width=2, stroke_fill=WHITE)
        # rank + similarity
        yy = cy + IMG_H + 8
        d.text((cx + 8, yy - 1), str(i + 1), font=F_RANK, fill=NAVY)
        d.text((cx + 27, yy + 1), f"cos {t['sim']:+.4f}", font=F_SIM, fill=GRAY)
        # type · direction
        yy += 18
        d.text((cx + 8, yy), f"{t['type']} · {t['direction']}", font=F_TD, fill=INK)
        # region · years · pixdiff
        yy += 17
        meta = f"{t['region']} · {t['years']} · Δpix {t['pixdiff']:.1f}"
        d.text((cx + 8, yy), meta, font=F_META, fill=GRAY)
        # caption (divider-line references removed)
        yy += 15
        for ln in wrap(d, clean_caption(t["caption"]), F_CAP, CARD_W - 18, CAP_LINES):
            d.text((cx + 8, yy), ln, font=F_CAP, fill=INK)
            yy += 15


def main():
    data = json.loads((OUT_DIR / "dc2_free_queries.json").read_text())
    bank = data["bank"]
    note = f"top-5 of {bank['sampled']:,} sampled from {bank['total']:,} final pairs"
    results = data["results"]

    for i, r in enumerate(results, 1):
        im = Image.new("RGB", (W, 96 + PANEL_H), WHITE)
        d = ImageDraw.Draw(im)
        d.text((M, 14), f"query {i:02d}", font=F_QUERY, fill=INK)
        d.text((W - M - d.textlength(note, font=F_BOXNOTE), 19), note, font=F_BOXNOTE, fill=GRAY)
        d = ImageDraw.Draw(im)
        render_panel(d, im, M, 96, r, note)
        im.save(OUT_DIR / f"dc2_query_{i:02d}.png")

    title_h = 88
    gap = 26
    MH = title_h + len(results) * PANEL_H + (len(results) + 1) * gap
    mont = Image.new("RGB", (W, MH), WHITE)
    d = ImageDraw.Draw(mont)
    d.text((M, 22), "ST-CLIP — free-text query  →  top-5 retrieved image pairs  (data-change-v2 final set)",
           font=F_TITLE, fill=INK)
    d.text((M, 54), f"queries are made-up free text · retrieved from {bank['sampled']:,} pairs sampled from "
                    f"the {bank['total']:,}-pair final set (all 28 type·direction combos) · each card: before | after "
                    "+ type·direction + the pair's own caption", font=F_SUB, fill=GRAY)
    y = title_h + gap
    for r in results:
        d = ImageDraw.Draw(mont)
        render_panel(d, mont, M, y, r, note)
        y += PANEL_H + gap
    out = OUT_DIR / "dc2_free_query_showcase.png"
    mont.save(out)
    print(f"saved {out} ({W}x{MH})")
    print(f"saved {len(results)} per-query PNGs in {OUT_DIR}")


if __name__ == "__main__":
    main()
