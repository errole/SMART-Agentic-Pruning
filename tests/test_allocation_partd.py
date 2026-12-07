"""Allocation headroom, Part D (docs/allocation_headroom_plan.md): the reach, the stopping rule and the readings."""
import numpy as np

from capprune import allocation_partd as pd
from capprune.confirmatory import CATS


def test_reach_is_the_last_step_of_the_unbroken_run_within_the_limit():
    assert pd.reach([], 0.02) == 0
    assert pd.reach([0.03], 0.02) == 0
    assert pd.reach([0.01, 0.02, 0.019, 0.021, 0.0], 0.02) == 3   # a later recovery does not count
    assert pd.reach([0.01] * 30, 0.02) == 30


def test_scoring_stops_two_steps_past_the_reach_or_at_the_cap():
    lim, past, L = 0.02, 2, 30
    assert pd.steps_to_score([], lim, past, L) == 30
    assert pd.steps_to_score([0.01] * 7, lim, past, L) == 30           # no step over the limit yet
    assert pd.steps_to_score([0.03], lim, past, L) == 2                # reach 0: score steps 1 and 2
    assert pd.steps_to_score([0.01] * 5 + [0.03], lim, past, L) == 7   # reach 5: steps 6 and 7 are the two past it
    assert pd.steps_to_score([0.01] * 29 + [0.03], lim, past, L) == 30  # capped at 30
    # the loop the score phase runs: steps scored = reach + 2
    worst_all = [0.01] * 9 + [0.025, 0.04] + [0.05] * 19
    t, seen = 0, []
    while t < pd.steps_to_score(seen, lim, past, L):
        t += 1
        seen.append(worst_all[t - 1])
    assert t == 11 and pd.reach(seen, lim) == 9


def test_readings_use_the_share_of_all_parameters():
    assert pd.reading(0.0799, 0.08, 0.127) == "route stays closed"
    assert pd.reading(0.08, 0.08, 0.127) == "modest"
    assert pd.reading(0.1269, 0.08, 0.127) == "modest"
    assert pd.reading(0.127, 0.08, 0.127) == "worth a study"
    # Qwen3-8B: 3,328 channels x (gate row + up row + down column of 4,096) per step
    per_step, total = 3328 * 3 * 4096, 8_190_735_360
    assert per_step == 40_894_464 and abs(30 * per_step / total - 0.1498) < 5e-4
    assert pd.reading(16 * per_step / total, 0.08, 0.127) == "route stays closed"
    assert pd.reading(17 * per_step / total, 0.08, 0.127) == "modest"
    assert pd.reading(26 * per_step / total, 0.08, 0.127) == "worth a study"


def test_counts_and_worst_loss():
    cats = np.array([c for c in CATS for _ in range(100)])
    dense = np.ones(400, bool)
    cand = dense.copy()
    cand[:3] = False                       # STEM loses 3 of 100
    cand[100] = False                      # Humanities loses 1
    dense[200] = False                     # Social Sciences: one wrong-dense item now right: gains 1
    cn = pd.counts(dense, cand, cats)
    assert cn["STEM"] == (100, 3, 0) and cn["Humanities"] == (100, 1, 0) and cn["Social Sciences"] == (100, 0, 1)
    assert abs(pd.worst_loss(cn) - 0.03) < 1e-12
