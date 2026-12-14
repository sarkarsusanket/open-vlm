#!/usr/bin/env python
"""Enrich a folder of caption parquets with vLLM + Qwen.

Input
-----
A directory of ``*.parquet`` files. Every file must contain a column
(default: ``caption``) holding a descriptive caption for an image.

What the script does (using ONLY the caption text, not the image)
------------------------------------------------------------------
For every row it produces, in a single vLLM call:
  * ``summary``         -- a one-line summary of the caption
  * ``objects_list``    -- a comma-separated list of key objects/keywords
  * ``cf_dense_caption``-- a counterfactual rewrite: for EVERY sentence in the
                           caption, exactly one *fundamental* element (a core
                           object, attribute, action or relationship) is
                           changed to something plausible-but-counterfactual,
                           the rest of each sentence is kept. All sentences,
                           in order.

Then it:
  * renames the ``caption`` column -> ``dense_caption``
  * fills ``translated_col`` with a translation of the ``summary`` for a
    deterministic, seeded 30% of the samples (other rows get an empty string).

Output
------
One parquet file per input file (same filename) in ``--output-dir``, preserving
all other original columns.

Usage
-----
    python scripts/enrich_captions.py --input-dir /data/ssarkar/vlm/datav0/sft/ --output-dir /data/ssarkar/vlm/datav0/ --model Qwen/Qwen2.5-7B-Instruct --target-language French --translate-fraction 0.30
    python scripts/enrich_captions.py \
        --input-dir  /path/to/parquets \
        --output-dir /path/to/out \
        --model      Qwen/Qwen2.5-7B-Instruct \
        --target-language French \
        --translate-fraction 0.30

Dependencies: vllm, pandas, pyarrow (see requirements.txt).
"""

from __future__ import annotations

import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "2,3,4,5,7")

# FlashInfer JIT-compiles its kernels at runtime, which requires the CUDA
# toolkit (nvcc). If nvcc / /usr/local/cuda is absent (common on inference
# hosts), the FlashInfer top-k/top-p sampler crashes vLLM's warm-up with
# "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist".
# Disable it by default so vLLM falls back to the native (torch) sampler,
# which needs no nvcc. Re-enable with --flashinfer-sampler on (or by exporting
# VLLM_USE_FLASHINFER_SAMPLER=1) on hosts that have nvcc.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is a soft dependency
    def tqdm(iterable, **_kwargs):  # type: ignore
        return iterable


# --------------------------------------------------------------------------- #
# Column names
# --------------------------------------------------------------------------- #
DENSE_COL = "dense_caption"
SUMMARY_COL = "summary"
OBJECTS_COL = "objects_list"
CF_COL = "cf_dense_caption"
TRANSLATED_COL = "translated_col"


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
# We use a single placeholder token (<<...>>) and str.replace so that the
# literal JSON braces in the template never need escaping.
MAIN_SYSTEM = (
    "You are a precise image-caption assistant. "
    "You only ever return a single valid JSON object, nothing else."
)

MAIN_USER = """Given the descriptive image caption below, return a JSON object with EXACTLY these keys:

- "summary": a single one-line summary of the caption. One sentence, at most 25 words.
- "objects_list": a comma-separated list of the key objects/nouns/keywords present in the caption. Lowercase, no quotes, no trailing comma.
- "cf_dense_caption": a counterfactual rewrite of the WHOLE caption. For EVERY sentence in the input, change exactly ONE fundamental element (a core object, an attribute such as color/size/material, an action/verb, or a relationship/location) to something plausible but counterfactual, and keep the rest of that sentence the same. Apply this to all sentences and return them in the original order as a single string.

Respond with raw JSON only. No code fences, no markdown, no commentary.

Caption:
<<CAPTION>>"""

TRANSLATE_SYSTEM = "You are a professional translator. You return only the translation."

TRANSLATE_USER = """Translate the following text into {lang}.
Return ONLY the translation, with no quotes, no labels, and no commentary.

Text:
<<TEXT>>"""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> dict | None:
    """Best-effort parse of a JSON object out of a model response.

    Tolerates surrounding code fences, stray prose, and leading/trailing junk.
    """
    if not text:
        return None
    text = text.strip()

    # Strip ```json ... ``` style fences if present.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        pass

    # Fall back to the first balanced {...} block in the text.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except (ValueError, TypeError):
            return None
    return None


def select_translate_indices(n_valid: int, fraction: float, seed: int) -> list[int]:
    """Deterministically pick ~`fraction` of the `n_valid` valid samples.

    Returns positions (0-based, into the list of *valid* rows).
    """
    n_valid = max(0, int(n_valid))
    if n_valid == 0:
        return []
    k = max(1, int(round(fraction * n_valid)))
    k = min(k, n_valid)
    rng = random.Random(seed)
    return sorted(rng.sample(range(n_valid), k))


def build_main_conversations(captions: list[str]) -> list[list[dict]]:
    convs = []
    for cap in captions:
        user = MAIN_USER.replace("<<CAPTION>>", (cap or "").strip())
        convs.append(
            [
                {"role": "system", "content": MAIN_SYSTEM},
                {"role": "user", "content": user},
            ]
        )
    return convs


def build_translate_conversations(texts: list[str], lang: str) -> list[list[dict]]:
    convs = []
    for t in texts:
        user = TRANSLATE_USER.replace("{lang}", lang).replace("<<TEXT>>", (t or "").strip())
        convs.append(
            [
                {"role": "system", "content": TRANSLATE_SYSTEM},
                {"role": "user", "content": user},
            ]
        )
    return convs


def chat_batch(llm, conversations, sampling_params, batch_size: int, desc: str = "") -> list[str]:
    """Run a chunked batch of chat conversations through vLLM.

    vLLM does the continuous batching internally; we chunk here to bound memory
    and to get per-chunk progress. Output order matches input order.
    """
    texts: list[str] = []
    total = len(conversations)
    if total == 0:
        return texts

    pbar = tqdm(total=total, desc=desc or "vllm", disable=None)
    for i in range(0, total, batch_size):
        chunk = conversations[i : i + batch_size]
        outputs = llm.chat(chunk, sampling_params=sampling_params, use_tqdm=False)
        texts.extend(o.outputs[0].text for o in outputs)
        if pbar is not None:
            pbar.update(len(chunk))
    if pbar is not None:
        pbar.close()
    return texts


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


# --------------------------------------------------------------------------- #
# Per-file pipeline
# --------------------------------------------------------------------------- #
def process_file(
    llm,
    sp_main,
    sp_translate,
    src: Path,
    dst: Path,
    args: argparse.Namespace,
) -> None:
    df = read_parquet(src)
    if df.shape[0] == 0:
        print(f"[skip] {src.name}: 0 rows")
        return

    if args.caption_col not in df.columns:
        raise SystemExit(
            f"ERROR: column {args.caption_col!r} not found in {src}. "
            f"Available columns: {list(df.columns)}"
        )

    # Cap rows for quick smoke tests (0/None => all rows).
    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    # Normalise captions to strings; empty/NaN -> "" (these rows are skipped).
    raw = df[args.caption_col]
    captions = [("" if pd.isna(v) else str(v).strip()) for v in raw.tolist()]

    valid_positions = [i for i, c in enumerate(captions) if c]
    if not valid_positions:
        print(f"[skip] {src.name}: no non-empty captions")
    else:
        # ---------------------------- Main pass ---------------------------- #
        convs = build_main_conversations([captions[i] for i in valid_positions])
        texts = chat_batch(
            llm, convs, sp_main, batch_size=args.batch_size, desc=f"{src.name} main"
        )

        parsed = [extract_json(t) for t in texts]
        summaries = [str((p or {}).get(SUMMARY_COL, "")).strip() for p in parsed]
        objects = [str((p or {}).get(OBJECTS_COL, "")).strip() for p in parsed]
        cf = [str((p or {}).get(CF_COL, "")).strip() for p in parsed]

        # ------------------------- Selection (30%) ------------------------- #
        sel_positions = select_translate_indices(
            len(valid_positions), args.translate_fraction, args.seed
        )
        # Map valid-list positions -> dataframe row indices.
        sel_rows = [valid_positions[j] for j in sel_positions]

        # -------------------------- Translate pass ------------------------- #
        if sel_rows:
            sel_texts = chat_batch(
                llm,
                build_translate_conversations([summaries[j] for j in sel_positions], args.target_language),
                sp_translate,
                batch_size=args.batch_size,
                desc=f"{src.name} translate",
            )
        else:
            sel_texts = []

        # ------------------------- Assemble output ------------------------- #
        n = df.shape[0]
        summary_arr = [""] * n
        objects_arr = [""] * n
        cf_arr = [""] * n
        for row, s, o, c in zip(valid_positions, summaries, objects, cf):
            summary_arr[row] = s
            objects_arr[row] = o
            cf_arr[row] = c

        translated_arr = [""] * n
        for row, t in zip(sel_rows, sel_texts):
            translated_arr[row] = (t or "").strip()

        # Rename caption -> dense_caption (in place), then append new columns.
        out = df.rename(columns={args.caption_col: DENSE_COL}).copy()
        out[SUMMARY_COL] = summary_arr
        out[OBJECTS_COL] = objects_arr
        out[CF_COL] = cf_arr
        out[TRANSLATED_COL] = translated_arr

    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst, index=False)
    n_trans = sum(1 for v in out[TRANSLATED_COL].tolist() if v)
    print(
        f"[done] {src.name}: {out.shape[0]} rows -> {dst} "
        f"(translated {n_trans}/{out.shape[0]})"
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # I/O
    p.add_argument("--input-dir", required=True, type=Path, help="Folder of input *.parquet files.")
    p.add_argument("--output-dir", type=Path, default=None, help="Where to write outputs (default: <input-dir>_enriched).")
    p.add_argument("--caption-col", default="caption", help="Input caption column (default: caption).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output files (default: skip existing).")
    p.add_argument("--limit", type=int, default=0, help="Process only the first N rows per file (0 = all). Handy for smoke tests.")

    # Model / vLLM
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Model id or local path (Qwen or any fast instruct model).")
    p.add_argument("--tensor-parallel-size", type=int, default=1, help="vLLM tensor-parallel size.")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM gpu_memory_utilization.")
    p.add_argument("--max-model-len", type=int, default=None, help="vLLM max_model_len (default: model's max).")
    p.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"], help="Model dtype.")
    p.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code to vLLM.")
    p.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graphs (faster startup, slower runtime).")
    p.add_argument(
        "--flashinfer-sampler",
        choices=["off", "on"],
        default="off",
        help=(
            "Use FlashInfer's JIT top-k/top-p sampler (faster, but requires nvcc/"
            "CUDA toolkit on this host). Default: off, so the native torch sampler is "
            "used and no nvcc is needed. Set 'on' (or VLLM_USE_FLASHINFER_SAMPLER=1) "
            "on hosts that have nvcc."
        ),
    )

    # Generation
    p.add_argument("--batch-size", type=int, default=256, help="Chunk size for vLLM chat calls (bounded for memory/progress).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = deterministic).")
    p.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling.")
    p.add_argument("--max-tokens", type=int, default=600, help="Max tokens for the main pass.")
    p.add_argument("--max-tokens-translate", type=int, default=160, help="Max tokens for the translate pass.")

    # Translation
    p.add_argument("--target-language", default="French", help="Target language for translated_col (default: French).")
    p.add_argument("--translate-fraction", type=float, default=0.30, help="Fraction of summary samples to translate (default: 0.30).")
    p.add_argument("--seed", type=int, default=42, help="Seed for the deterministic sample selection.")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    input_dir: Path = args.input_dir
    if not input_dir.is_dir():
        raise SystemExit(f"ERROR: input dir not found: {input_dir}")

    sources = sorted(input_dir.glob("*.parquet"))
    if not sources:
        raise SystemExit(f"ERROR: no *.parquet files found in {input_dir}")

    output_dir: Path = args.output_dir or input_dir.parent / f"{input_dir.name}_enriched"

    # Print the work plan, then load the model once (it's expensive).
    work = []
    for src in sources:
        dst = output_dir / src.name
        if dst.exists() and not args.overwrite:
            print(f"[skip] {dst.name}: already exists (use --overwrite to redo)")
            continue
        work.append((src, dst))

    if not work:
        print("Nothing to do (all outputs exist). Use --overwrite to redo.")
        return 0

    print(f"Model:      {args.model}")
    print(f"Input dir:  {input_dir}  ({len(sources)} parquet file(s))")
    print(f"Output dir: {output_dir}")
    print(f"Caption col:{args.caption_col}")
    print(f"Translate:  {args.translate_fraction:.0%} of samples -> {args.target_language!r}")
    print(f"To do:      {len(work)} file(s)")

    # Apply the sampler choice BEFORE vLLM is imported (it reads envs on import).
    # "off" -> native torch sampler (no nvcc needed). "on" -> FlashInfer JIT sampler.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if args.flashinfer_sampler == "on" else "0"

    # ---- vLLM (imported lazily so --help works without vllm installed) ----
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        raise SystemExit(
            "ERROR: vllm is not installed. Install it (see scripts/requirements.txt) "
            "or point --model at your preferred engine."
        )

    print(
        "Sampler:    "
        + ("FlashInfer JIT (needs nvcc)" if args.flashinfer_sampler == "on" else "native torch (no nvcc)")
    )
    print("Loading model into vLLM ... (this can take a minute)")
    llm_kwargs: dict = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "trust_remote_code": args.trust_remote_code,
        "enforce_eager": args.enforce_eager,
        "seed": args.seed,
    }
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len

    llm = LLM(**llm_kwargs)

    sp_main = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    sp_translate = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens_translate,
    )

    # ---- Run the pipeline over every file ----
    for src, dst in work:
        process_file(llm, sp_main, sp_translate, src, dst, args)

    print("All done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
