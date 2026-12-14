"""ClipCollator batch-layout tests (needs torch + lightning). Run: python tests/test_collator.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from data import ClipCollator  # noqa: E402


class StubTokenizer:
    """Enough of the tokenizer surface for ClipCollator: one token per word, right-padded."""

    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        n = max((len(t.split()) for t in texts), default=1)
        ids = []
        for t in texts:
            toks = [i + 1 for i, _ in enumerate(t.split())]
            ids.append(toks + [0] * (n - len(toks)))
        mask = [[1] * len(t.split()) + [0] * (n - len(t.split())) for t in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long)}


def base(i: int, **kw):
    s = {"image": torch.full((3, 8, 8), float(i)),
         "summary": f"sum{i}",  # one word -> one stub token
         "dense": [], "dense_text": "", "hard_negs": [], "cf_cap": None,
         "translated": None,
         "keywords": [f"kw{i}a", f"kw{i}b"],
         "region_kws": [], "region_cov": np.zeros((0, 4, 4), np.float32)}
    s.update(kw)
    return s


def test_basic_groups():
    """Every image gets global + cap tokens; the batch always has images."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    batch = coll([base(0, keywords=[]), base(1, keywords=[])])
    assert batch["images"].shape == (2, 3, 8, 8)
    assert batch["global_tokens"]["input_ids"].shape == (2, 1)
    assert batch["cap_tokens"]["input_ids"].shape == (2, 1)
    # no dense / translated / cf / region content -> those groups are absent
    for k in ("dense_tokens", "translated_tokens", "cf_cap_tokens", "region_tokens", "kw_pos"):
        assert k not in batch, k


def test_translated_compact_bank():
    """Translations are a compact bank with a row->image mapping; missing ones are dropped."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    s0 = base(0, translated="resumen en espanol uno")
    s1 = base(1)  # no translation
    s2 = base(2, translated="resumen en espanol dos")
    batch = coll([s0, s1, s2])
    assert batch["translated_tokens"]["input_ids"].shape == (2, 4)
    assert batch["translated_img"].tolist() == [0, 2]

    batch2 = coll([base(9)])
    assert "translated_tokens" not in batch2 and "translated_img" not in batch2


def test_cf_cap_pure_negative_bank():
    """Whole-paragraph cf states are a compact bank of pure negatives (one row per non-empty cf)."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    s0 = base(0, cf_cap="counterfactual paragraph zero")
    s1 = base(1)  # no cf paragraph
    s2 = base(2, cf_cap="counterfactual paragraph two")
    batch = coll([s0, s1, s2])
    assert batch["cf_cap_tokens"]["input_ids"].shape == (2, 3)  # compact: 2 of 3 rows, 3 words
    # dense_cap_cf needs the positive side too: cap is always present
    assert "cap_tokens" in batch

    batch2 = coll([base(9)])
    assert "cf_cap_tokens" not in batch2


def test_dense_group_with_cf_negatives():
    """Shared positive sentences collapse to one column; cf negatives are owned, not global."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    s0 = base(0, dense_text="sent a. sent b.", dense=["sent a.", "sent b."],
              hard_negs=["cf neg a."])
    s1 = base(1, dense_text="sent b.", dense=["sent b."],
              hard_negs=["cf neg a.", "sent b."])  # cf twin == a real positive -> dropped
    batch = coll([s0, s1])

    assert "dense_tokens" in batch and "dense_emb" not in batch
    ids = batch["dense_tokens"]["input_ids"]
    assert ids.shape[0] == 3  # "sent a.", "sent b.", "cf neg a." (first-seen order)
    pos, neg = batch["dense_pos"], batch["dense_neg"]
    assert pos.shape == (2, 3) and neg.shape == (2, 3)
    assert pos[0, 0] and not pos[1, 0]          # "sent a." is image 0's positive only
    assert pos[0, 1] and pos[1, 1]              # "sent b." is a positive for both
    assert neg[0, 2] and neg[1, 2]              # "cf neg a." owned as a negative by both images
    assert not neg[:, :2].any()                 # a real positive is never a negative
    assert int(pos.sum()) == 3 and int(neg.sum()) == 2


def test_dense_empty_group():
    """No dense rows at all -> no dense group (loss silently skipped)."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    batch = coll([base(0, keywords=[]), base(1, keywords=[])])
    assert "dense_tokens" not in batch and "dense_pos" not in batch


def test_keyword_groups():
    """Keyword combos are positives for every owner; absent/swapped sets are negatives only."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4,
                        keyword_subsets=1, keyword_negs=1, keyword_hard_negs=1)
    s0 = base(0, keywords=["road", "red building"])
    s1 = base(1, keywords=["road", "solar panel"])
    batch = coll([s0, s1])
    pos, neg = batch["kw_pos"], batch["kw_neg"]
    assert pos.shape[0] == 2 and neg.shape[0] == 2
    # every image has at least one positive and one negative keyword column
    assert pos[0].any() and pos[1].any() and neg[0].any() and neg[1].any()
    # no column is both positive and negative for the same image
    assert not (pos & neg).any()
    # the shared keyword "road" is a positive for both images (content-based owners)
    assert pos[0].sum() >= 1 and pos[1].sum() >= 1


def test_region_group():
    """Regions: one slot per region, coverage grid + a text target index into unique keywords."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4)
    cov0 = np.zeros((2, 4, 4), np.float32)
    cov0[0, :, :2] = 1.0   # 'road' left half
    cov0[1, 2:, 2:] = 1.0  # 'red building' bottom-right
    s0 = base(0, region_kws=["road", "red building"], region_cov=cov0)
    s1 = base(1, region_kws=["road"],
              region_cov=np.array([np.ones((4, 4), np.float32)]))
    batch = coll([s0, s1])
    assert batch["region_cov"].shape == (2, 2, 4, 4)
    assert batch["region_txt"].shape == (2, 2)
    assert int(batch["region_txt"][1, 1]) == -1  # image 1 has no second region
    # unique keywords: "red building", "road"
    assert batch["region_tokens"]["input_ids"].shape[0] == 2
    txt = batch["region_txt"]
    assert txt[0, 0] != txt[0, 1]               # the two different keywords
    assert txt[1, 0] in (txt[0, 0], txt[0, 1])  # "road" is one of them
    assert float(batch["region_cov"][0, 0, 0, 0]) == 1.0
    assert float(batch["region_cov"][1, 1, 0, 0]) == 0.0


def test_deterministic_keyword_sampling():
    """Keyword sampling is seeded from the batch content: same batch -> same groups."""
    coll = ClipCollator(StubTokenizer(), context_length=8, grid=4,
                        keyword_subsets=2, keyword_negs=2, keyword_hard_negs=2)
    samples = [base(0, keywords=["a", "b", "c"]), base(1, keywords=["b", "d"])]
    b1, b2 = coll([s.copy() for s in samples]), coll([s.copy() for s in samples])
    assert torch.equal(b1["kw_pos"], b2["kw_pos"]) and torch.equal(b1["kw_neg"], b2["kw_neg"])


def run_all():
    for fn in (test_basic_groups, test_translated_compact_bank, test_cf_cap_pure_negative_bank,
               test_dense_group_with_cf_negatives, test_dense_empty_group, test_keyword_groups,
               test_region_group, test_deterministic_keyword_sampling):
        fn()
        print("PASS", fn.__name__)


if __name__ == "__main__":
    run_all()
