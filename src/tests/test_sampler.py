"""RowGroupSampler DDP-correctness + locality tests (no GPU needed). Run: python tests/test_sampler.py

Builds the small two-block repo from test_data_io (20 rows, 5 row groups of uneven size)
and checks:
  * world size 1: every row exactly once, in shuffled group order;
  * simulated world size 3: identical lengths on every rank (the DDP no-deadlock
    invariant), the ranks partition the rows (every row served by >= 1 rank, only the
    padding copies repeated);
  * locality: each rank's sequence stays inside whole row groups (at most one contiguous
    block per group, i.e. far fewer group switches than a flat random permutation);
  * set_epoch reproducibility (same epoch -> same order, different epoch -> different);
  * shuffle=False yields the groups in file order.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import AerialClipDataset, RowGroupSampler  # noqa: E402
from shards import SampleConfig  # noqa: E402
from test_data_io import make_repo  # noqa: E402


def build_dataset(root: Path) -> AerialClipDataset:
    from shards import BlockIndex
    import numpy as np
    idx = BlockIndex(str(root), use_masks=False, row_group_cache=2, verbose=False)
    return AerialClipDataset(idx, np.arange(len(idx)), SampleConfig(train=False))


def group_of(dataset: AerialClipDataset) -> dict:
    """global row id -> (block, row_group)"""
    out = {}
    for b, rg, rows in dataset.groups():
        for r in rows:
            out[int(r)] = (b, rg)
    return out


def switches(dataset: AerialClipDataset, rows) -> int:
    g = group_of(dataset)
    return sum(1 for a, b in zip(rows, rows[1:]) if g[a] != g[b])


def test_world1(dataset: AerialClipDataset):
    s = RowGroupSampler(dataset, num_replicas=1, rank=0, shuffle=True)
    rows = list(s)
    assert len(rows) == len(dataset)
    assert sorted(rows) == list(range(len(dataset)))  # every row exactly once
    # locality: at most one contiguous block per group (a random order would switch ~19x)
    assert switches(dataset, rows) <= len(dataset.groups())
    # same epoch -> same order; different epoch -> a different one
    assert list(s) == rows
    s.set_epoch(1)
    assert list(s) != rows


def test_world3(dataset: AerialClipDataset):
    world = 3
    n = len(dataset)
    shared_len = -(-n // world)  # ceil(n / world), the base DistributedSampler.__len__
    counts = {r: 0 for r in range(n)}
    for rank in range(world):
        s = RowGroupSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
        assert len(s) == shared_len, (rank, len(s), shared_len)  # DDP: equal lengths
        rows = list(s)
        assert len(rows) == shared_len
        assert switches(dataset, rows) <= len(dataset.groups())  # whole-group locality
        for r in rows:
            counts[r] += 1
    # every row is served by at least one rank; the only repeats are the padding copies
    assert all(c >= 1 for c in counts.values())
    assert sum(counts.values()) == shared_len * world


def test_val_order(dataset: AerialClipDataset):
    s = RowGroupSampler(dataset, num_replicas=1, rank=0, shuffle=False)
    rows = list(s)
    expected = [int(r) for _, _, g in dataset.groups() for r in g]
    assert rows == expected  # owned groups in file order, rows in order


def run_all():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_repo(root)
        ds = build_dataset(root)
        print(f"fixture: {len(ds)} rows, {len(ds.groups())} row groups")
        for fn in (test_world1, test_world3, test_val_order):
            fn(ds)
            print("PASS", fn.__name__)


if __name__ == "__main__":
    run_all()
