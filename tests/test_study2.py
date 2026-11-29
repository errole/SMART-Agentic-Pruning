"""Study 2 (docs/study2_plan.md): the registered rules and the pre-confirmation helpers. CPU only."""
import random

import numpy as np
import pytest
import torch

from capprune import study2 as s2
from capprune.data.prepare import _calibration_pool


def test_level_names_have_one_decimal():
    assert [s2.level_name(x) for x in (0.05, 0.10, 0.175, 0.225, 0.275, 0.325, 0.40)] == \
        ["s05.0", "s10.0", "s17.5", "s22.5", "s27.5", "s32.5", "s40.0"]
    grid = [0.05, 0.10, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.40]
    assert len({s2.level_name(x) for x in grid}) == len(grid)


def test_seed_windows_keep_seed_0_and_are_disjoint():
    w = s2.seed_windows(256, 384, 128, 2026112810)
    rng = np.random.default_rng([0, 7_919])  # PreparedData.calibration_indices(0, 128) on the 256-window pool
    assert w[0] == sorted(rng.choice(256, size=128, replace=False).tolist())
    assert all(len(v) == 128 and len(set(v)) == 128 for v in w.values())
    assert not (set(w[0]) & set(w[1])) and not (set(w[0]) & set(w[2])) and not (set(w[1]) & set(w[2]))
    assert set(w[0]) | set(w[1]) | set(w[2]) == set(range(384))
    assert w == s2.seed_windows(256, 384, 128, 2026112810)       # deterministic
    with pytest.raises(ValueError):
        s2.seed_windows(256, 300, 128, 1)


def test_the_continued_pool_starts_with_the_smaller_pool():
    """The generator draws windows one at a time from one seeded stream, so a larger pool continues a smaller one."""
    rng = random.Random(7)
    docs = [" ".join(str(rng.randrange(1000)) for _ in range(rng.randrange(5, 60))) for _ in range(200)]

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [int(t) for t in text.split()]}

    small = _calibration_pool(len(docs), docs.__getitem__, Tok(), 20, 8, 1234)
    large = _calibration_pool(len(docs), docs.__getitem__, Tok(), 30, 8, 1234)
    assert torch.equal(large[:20], small)


def test_matched_checkpoints_take_the_largest_share_not_above_each_level_and_collapse_to_the_lowest_position():
    u = [0.0423, 0.0847, 0.1271, 0.1483, 0.1696]
    ck = [0.030, 0.050, 0.060, 0.1483, 0.1600, 0.2500]
    m = s2.matched_checkpoints(u, ck)
    assert [(d["checkpoint"], d["position"], d["positions"]) for d in m] == [(0, 1, [1]), (2, 2, [2, 3]), (3, 4, [4]), (4, 5, [5])]
    for d in m:  # a checkpoint at position k has share in (u_{k-1}, u_k]
        k = d["position"]
        assert d["share"] <= u[k - 1] + 1e-15 and (k == 1 or d["share"] > u[k - 2])
    assert s2.matched_checkpoints(u, [0.05, 0.05]) == [{"checkpoint": 0, "share": 0.05, "position": 2,
                                                        "positions": [2, 3, 4, 5]}]   # ties: the earlier checkpoint
    assert s2.matched_checkpoints(u, [0.5]) == []                                    # nothing at or below any level


def test_claims_and_the_hypotheses():
    assert s2.sequence_position([True, True, False, True], [1, 2, 4, 5]) == 2
    assert s2.sequence_position([False, True], [1, 2]) == 0
    assert s2.sequence_position([True, True], [2, 4]) == 4
    assert s2.h1_support([0.25, 0.25, 0.30], [0.30, 0.25, 0.30], [0.30, 0.275, 0.35])
    assert not s2.h1_support([0.25], [0.30], [0.25])            # 14B must be strictly above 4B
    assert not s2.h1_support([0.30], [0.25], [0.35])            # 8B below 4B
    assert not s2.h1_support([0.40], [0.40], [0.40])            # 4B at the top: 14B cannot be strictly higher
    assert s2.h4_support([5, 6, 3], [4, 6, 2]) and not s2.h4_support([5, 6, 3], [4, 6, 4])


def test_the_token_counter_uses_the_scorers_encoding():
    from capprune.eval.mmlu import MMLUScorer

    class Tok:
        pad_token_id, eos_token_id = 0, 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) % 997 + 1 for c in text]}

    few = [{"subject": "anatomy", "question": f"q{i}?", "choices": ["a", "b", "c", "d"], "answer": i % 4} for i in range(5)]
    rows = [{"subject": "anatomy", "question": "x" * n, "choices": ["a", "b", "c", "d"], "answer": 1} for n in (10, 300, 3000)]
    model = torch.nn.Linear(2, 2)
    for shots in (0, 5):
        ref = MMLUScorer(model, Tok(), few, shots, 2048, {}, "k")
        enc = s2._encoder(Tok(), few, shots, 2048)
        assert [enc.encode(r) for r in rows] == [ref.encode(r) for r in rows]
