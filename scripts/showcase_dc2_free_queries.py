"""Free-text query showcase on the DATA-CHANGE-V2 final image pairs.

Loads the final ST-CLIP, builds a stratified retrieval bank (8,000 pairs covering
all 28 type·direction combos of the 828,186-pair final set), encodes it once, and
retrieves the top-5 pairs for a set of made-up free-text queries (not from the
caption bank). Writes dc2_free_queries.json for the downstream renderer and
saves a modern, minimalist scientific showcase figure (dc2_free_queries.png).

Usage:  CUDA_VISIBLE_DEVICES=2 python scripts/showcase_dc2_free_queries.py
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parent
SRC = REPO.parent / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(REPO))

from ste import SpatioTemporalEncoder                # noqa: E402
from ste_clip import STCLIP, load_base_clip          # noqa: E402
from showcase_retrieval import OUT_DIR, load_img_t    # noqa: E402

CKPT = (
    "/data/susanket/vlm/checkpoints/open-vlm/"
    "OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
)
FINAL = (
    "/data/susanket/vlm/checkpoints/open-vlm/"
    "STE-CLIP-b32-50pct-3drope/final/ste_clip_state.pt"
)
DC2_FINAL = Path("/data/susanket/vlm/data-change-v2/final")
TOPK = 5
BANK_K = 15000

QUERIES = [
    # Buildings, Urban & Infrastructure
    "new buildings",
    "warehouses were built",
    "empty land was developed",
    "houses added along a river",
    "a house with a swimming pool",
    "apartment blocks appeared",
    "a new housing estate was constructed",
    "industrial sheds were built",
    "construction began on bare ground",
    "buildings were demolished",

    # Roads, Parking & Transit
    "a road was built",
    "a highway through fields",
    "a parking lot appeared",
    "new roads branched into open land",
    "an intersection or roundabout was added",
    "a bridge or overpass appeared",
    "paved surfaces replaced dirt or grass",

    # Vegetation, Forests & Agriculture
    "trees were cut down",
    "a green field was converted",
    "forests cleared for development",
    "new trees or vegetation grew",
    "fields turned green with crops",
    "farmland was cleared or plowed",
    "orchards or plantations appeared",
    "dense trees thinned out",

    # Water, Coastlines & Terrain
    "a lake or pond appeared",
    "a reservoir or dam basin filled up",
    "water levels dropped or dried up",
    "a river or stream shifted course",
    "coastal or shoreline land changed",

    # Mining, Earthworks & Mixed Land Use
    "a quarry or mining site appeared",
    "excavation or earthmoving took place",
    "solar panels were installed",
    "open fields became suburban streets",
    "storage yards or containers appeared",
    "sand or soil covered green ground",
]


def build_model() -> STCLIP:
    state = torch.load(FINAL, map_location="cpu", weights_only=True)
    m = state["meta"]
    base = load_base_clip(CKPT)
    base.load_state_dict(state["base"], strict=True)
    ste = SpatioTemporalEncoder(
        width=m["ste_width"],
        layers=m["ste_layers"],
        heads=m["ste_heads"],
        mlp_mult=4,
    )
    ste.load_state_dict(state["ste"], strict=True)
    return STCLIP(base, ste, train_frac=m["train_frac"]).eval().cuda()


def load_final_rows():
    rows = []
    for fname in ("train.jsonl", "val.jsonl", "test.jsonl"):
        with open(DC2_FINAL / fname) as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows, k, seed=0):
    """Proportional sample over type·direction combos, min 4 per combo."""
    rng = random.Random(seed)
    combos = {}
    for r in rows:
        combos.setdefault(f"{r['type']}|{r['direction']}", []).append(r)

    total = len(rows)
    picked, seen = [], set()
    for key in sorted(combos):
        grp = combos[key]
        n = max(4, round(k * len(grp) / total))
        for r in rng.sample(grp, min(n, len(grp))):
            if r["id"] not in seen:
                picked.append(r)
                seen.add(r["id"])

    if len(picked) < k:
        for r in rows:
            if len(picked) >= k:
                break
            if r["id"] not in seen:
                picked.append(r)
                seen.add(r["id"])
    elif len(picked) > k:
        picked = rng.sample(picked, k)

    return picked


def _safe_load_rgb(path_str: str, size: int = 512):
    try:
        with Image.open(path_str) as im:
            return im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    except Exception:
        return Image.new("RGB", (size, size), color=(241, 245, 249))


def render_showcase_plot(results: list[dict], out_path: Path) -> None:
    """Render a modern, minimalist scientific grid on a crisp white background."""
    n_queries = len(results)
    n_top = TOPK

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig_width = 30.0
    row_height = 4.05
    fig_height = n_queries * row_height + 2.2

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=200, facecolor="#FFFFFF")

    # Minimalist scientific figure header
    fig.text(
        0.018,
        0.988,
        "ST-CLIP Zero-Shot Free-Text Change Retrieval (DATA-CHANGE-V2)",
        fontsize=20,
        fontweight="bold",
        color="#0F172A",
        va="top",
        ha="left",
    )
    fig.text(
        0.018,
        0.981,
        f"Top-{TOPK} bi-temporal retrieval pairs from a stratified {BANK_K:,}-pair gallery  |  "
        "Left: Pre-change ($t_0$)   •   Right: Post-change ($t_1$)",
        fontsize=12.5,
        color="#475569",
        va="top",
        ha="left",
    )

    outer = gridspec.GridSpec(
        nrows=n_queries,
        ncols=1,
        figure=fig,
        hspace=0.68,
        top=0.962,
        bottom=0.014,
        left=0.018,
        right=0.982,
    )

    for q_idx, item in enumerate(results):
        row_spec = gridspec.GridSpecFromSubplotSpec(
            nrows=1,
            ncols=n_top,
            subplot_spec=outer[q_idx],
            wspace=0.14,
        )

        # Clean scientific query header above each row
        header_ax = fig.add_subplot(row_spec[0, :])
        header_ax.set_axis_off()

        # Subtle hairline divider above every row except the first
        if q_idx > 0:
            divider = mlines.Line2D(
                [0.0, 1.0],
                [1.46, 1.46],
                transform=header_ax.transAxes,
                color="#E2E8F0",
                linewidth=1.0,
                clip_on=False,
            )
            header_ax.add_line(divider)

        header_ax.text(
            0.0,
            1.15,
            f"Q{q_idx + 1:02d}",
            transform=header_ax.transAxes,
            fontsize=11.5,
            fontweight="bold",
            color="#1E3A8A",
            va="bottom",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#EFF6FF",
                edgecolor="#BFDBFE",
                linewidth=0.8,
            ),
        )
        header_ax.text(
            0.024,
            1.14,
            f"\"{item['query']}\"",
            transform=header_ax.transAxes,
            fontsize=15,
            fontweight="bold",
            color="#0F172A",
            va="bottom",
            ha="left",
        )

        for k_idx, match in enumerate(item["top5"]):
            pair_spec = gridspec.GridSpecFromSubplotSpec(
                nrows=1,
                ncols=2,
                subplot_spec=row_spec[0, k_idx],
                wspace=0.03,
            )

            before_img = _safe_load_rgb(match["before"], size=512)
            after_img = _safe_load_rgb(match["after"], size=512)
            sim_val = float(match["sim"])

            # Clean scientific emphasis for top-1 vs remaining ranks
            is_top1 = k_idx == 0
            pill_bg = "#ECFDF5" if is_top1 else "#F8FAFC"
            pill_edge = "#6EE7B7" if is_top1 else "#CBD5E1"
            pill_fg = "#065F46" if is_top1 else "#1E293B"

            ax_b = fig.add_subplot(pair_spec[0, 0])
            ax_a = fig.add_subplot(pair_spec[0, 1])

            ax_b.imshow(before_img)
            ax_a.imshow(after_img)

            for ax, tag in ((ax_b, "t₀"), (ax_a, "t₁")):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#94A3B8" if is_top1 else "#CBD5E1")
                    spine.set_linewidth(1.2 if is_top1 else 0.9)

                # Translucent light badge in top-left corner
                ax.text(
                    0.04,
                    0.94,
                    tag,
                    transform=ax.transAxes,
                    fontsize=9,
                    fontweight="bold",
                    color="#0F172A",
                    va="top",
                    ha="left",
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        facecolor="#FFFFFF",
                        edgecolor="#CBD5E1",
                        linewidth=0.6,
                        alpha=0.88,
                    ),
                )

            # Minimalist rank + cosine score pill centered below the image pair
            ax_b.text(
                1.015,
                -0.075,
                f"#{k_idx + 1}   cos = {sim_val:+.4f}",
                transform=ax_b.transAxes,
                fontsize=10.5,
                fontweight="bold" if is_top1 else "medium",
                color=pill_fg,
                va="top",
                ha="center",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor=pill_bg,
                    edgecolor=pill_edge,
                    linewidth=0.85,
                ),
            )

    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = build_model()
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    rows = load_final_rows()
    bank = stratified_sample(rows, BANK_K)
    n_total = len(rows)
    print(f"final set: {n_total:,} pairs  ->  stratified bank: {len(bank):,}")
    print(
        "combo counts:",
        dict(Counter(f"{r['type']}:{r['direction']}" for r in bank).most_common(6)),
        "...",
    )

    def load_pair(r):
        return (load_img_t(Path(r["before"]), 224), load_img_t(Path(r["after"]), 224))

    # Encode the bank once
    img = []
    batch_size = 96
    for i in range(0, len(bank), batch_size):
        chunk = bank[i : i + batch_size]
        with ThreadPoolExecutor(max_workers=8) as ex:
            pairs = list(ex.map(load_pair, chunk))
        pre = torch.stack([p[0] for p in pairs]).to(dev)
        post = torch.stack([p[1] for p in pairs]).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb = F.normalize(model.encode_image_pair(pre, post), dim=-1)
        img.append(emb.float().cpu())
        if i % (batch_size * 10) == 0:
            print(f"  encoded {i + len(chunk):,}/{len(bank):,}", flush=True)
    img = torch.cat(img, 0)  # (N, 512)
    print(f"bank embeddings: {tuple(img.shape)}")

    # Encode free-text queries
    enc = tok(QUERIES, padding=True, truncation=True, max_length=77, return_tensors="pt")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        q = F.normalize(
            model.encode_text(
                enc["input_ids"].to(dev),
                enc["attention_mask"].to(dev),
            ),
            dim=-1,
        )
    q = q.float().cpu()  # (Q, 512)

    sims = q @ img.T  # (Q, N)
    top_vals, top_idx = sims.topk(TOPK, dim=1)

    def slim(r):
        return {
            "id": r["id"],
            "before": r["before"],
            "after": r["after"],
            "caption": r["caption"],
            "type": r["type"],
            "direction": r["direction"],
            "region": r.get("region_id", ""),
            "years": f"{r.get('before_year')}→{r.get('after_year')}",
            "pixdiff": r.get("pixdiff"),
        }

    out = {
        "bank": {
            "sampled": len(bank),
            "total": n_total,
            "source": "data-change-v2 final",
        },
        "results": [
            {
                "query": QUERIES[i],
                "top5": [
                    {**slim(bank[j]), "sim": float(top_vals[i, k].item())}
                    for k, j in enumerate(top_idx[i].tolist())
                ],
            }
            for i in range(len(QUERIES))
        ],
    }

    # Preserve dc2_free_queries.json intact for any downstream individual-plot renderer
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "dc2_free_queries.json"
    json_path.write_text(json.dumps(out, indent=1))

    plot_path = OUT_DIR / "dc2_free_queries.png"
    render_showcase_plot(out["results"], plot_path)

    # Print only query and cosine similarity scores
    for i, r in enumerate(out["results"], 1):
        scores = ", ".join(f"{t['sim']:+.4f}" for t in r["top5"])
        print(f"{i:2d}. {r['query']}  ->  cos: [{scores}]")

    print(f"\nwrote {json_path}")
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()