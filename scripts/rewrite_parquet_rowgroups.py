#!/usr/bin/env python3
"""One-off rewrite: split each single-row-group ``block_XX.parquet`` into
~10k-row row groups so the dataloader can stream them instead of loading a
15-78GB row group.

Stages (run in order, each idempotent):
  rewrite  Read each file with ParquetFile.iter_batches (memory bounded to one
           row group), write a new file with one row group per ROWS_PER_GROUP
           batch. SNAPPY, same schema + pandas metadata. Output goes to
           --out (default: <datadir>_rewritten).
  validate Check row counts match and spot-check row bytes (image + strings)
           against the original.
  swap     Move originals to <datadir>/single_rowgroup_backup and the rewritten
           files into <datadir>, atomically per file.

Usage:
  python rewrite_parquet_rowgroups.py rewrite
  python rewrite_parquet_rowgroups.py validate
  python rewrite_parquet_rowgroups.py swap
"""
import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROWS_PER_GROUP = 10_000
MAX_WORKERS = 4


def block_files(datadir: Path):
    return sorted(datadir.glob("block_*.parquet"))


def process_file(src: Path, dst: Path) -> dict:
    """Stream src into dst with ROWS_PER_GROUP row groups. Returns stats."""
    pf = pq.ParquetFile(src)
    schema = pf.schema_arrow
    n_in = pf.metadata.num_rows
    writer = pq.ParquetWriter(dst, schema=schema, compression="snappy")
    n_out = 0
    n_groups = 0
    for batch in pf.iter_batches(batch_size=ROWS_PER_GROUP, columns=None):
        writer.write_batch(batch)
        n_out += batch.num_rows
        n_groups += 1
    writer.close()
    return {"src": str(src), "dst": str(dst), "rows_in": n_in, "rows_out": n_out,
            "groups_out": n_groups, "bytes_out": dst.stat().st_size}


def _verify_file(src: Path, dst: Path) -> dict:
    """Full value-level check: every row of src must equal the same row of dst.

    Streams src in ROWS_PER_GROUP batches and compares each batch, value by
    value (``Array.equals`` is C-speed and safe on sliced views), against the
    corresponding dst row group. Bounded memory (one src row group + one dst
    row group in flight).
    """
    pf_s = pq.ParquetFile(src)
    pf_d = pq.ParquetFile(dst)
    names = pf_s.schema_arrow.names
    n_s = pf_s.metadata.num_rows
    n_d = pf_d.metadata.num_rows
    n_grp_d = pf_d.metadata.num_row_groups
    expect_groups = (n_s + ROWS_PER_GROUP - 1) // ROWS_PER_GROUP

    batch_no = 0
    bad_cols = 0
    for b_s in pf_s.iter_batches(batch_size=ROWS_PER_GROUP, columns=names):
        if batch_no >= n_grp_d:
            break  # dst ran out of groups
        t_d = pf_d.read_row_group(batch_no)
        if b_s.num_rows != t_d.num_rows:
            print(f"    batch {batch_no}: row count {b_s.num_rows} != {t_d.num_rows}")
            bad_cols += 1
        else:
            for i, nm in enumerate(names):
                if not b_s.column(i).equals(t_d.column(nm).combine_chunks()):
                    bad_cols += 1
                    print(f"    col {nm}: value mismatch at batch {batch_no}")
        batch_no += 1

    ok = (n_s == n_d and n_grp_d == expect_groups and bad_cols == 0
          and batch_no == expect_groups)
    return {"ok": ok, "rows_src": n_s, "rows_dst": n_d, "groups_dst": n_grp_d,
            "expect_groups": expect_groups, "batches": batch_no, "bad": bad_cols}


def cmd_rewrite(args):
    files = block_files(args.datadir)
    if not files:
        sys.exit(f"no block_*.parquet under {args.datadir}")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"rewriting {len(files)} files -> {args.out} "
          f"({ROWS_PER_GROUP} rows/group, workers={MAX_WORKERS})")
    with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_file, f, args.out / f.name): f for f in files}
        for fut in cf.as_completed(futs):
            f = futs[fut]
            try:
                st = fut.result()
                status = "OK " if st["rows_in"] == st["rows_out"] else "BAD"
                print(f"  {status} {f.name}: {st['rows_in']} rows -> "
                      f"{st['groups_out']} groups, {st['bytes_out']/1e9:.1f} GB")
            except Exception as e:  # noqa: BLE001
                print(f"  ERR {f.name}: {e!r}")
                raise
    print("rewrite stage done")


def cmd_validate(args):
    files = block_files(args.datadir)
    allok = True
    for f in files:
        dst = args.out / f.name
        if not dst.exists():
            print(f"  MISS {f.name}: not rewritten")
            allok = False
            continue
        st = _verify_file(f, dst)
        print(f"  {'OK ' if st['ok'] else 'BAD '} {f.name}: rows {st['rows_src']}/"
              f"{st['rows_dst']}, groups {st['groups_dst']} (expect "
              f"{st['expect_groups']}), {st['batches']} batches compared, "
              f"{st['bad']} mismatches")
        if not st["ok"]:
            allok = False
    print("validate:", "ALL OK" if allok else "FAILURES PRESENT")
    sys.exit(0 if allok else 1)


def cmd_swap(args):
    files = block_files(args.datadir)
    backup = args.datadir / "single_rowgroup_backup"
    backup.mkdir(exist_ok=True)
    for f in files:
        dst = args.out / f.name
        if not dst.exists():
            sys.exit(f"missing rewritten {dst}; refusing to swap")
        bak = backup / f.name
        f.rename(bak)
        dst.rename(f)
        print(f"  swapped {f.name} (original -> {bak.name})")
    print("swap stage done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rewrite", "validate", "swap"])
    ap.add_argument("--datadir", default="/data/ssarkar/vlm/datav0", type=Path)
    ap.add_argument("--out", default="/data/ssarkar/vlm/datav0_rewritten", type=Path)
    args = ap.parse_args()
    {"rewrite": cmd_rewrite, "validate": cmd_validate, "swap": cmd_swap}[args.stage](args)


if __name__ == "__main__":
    main()
