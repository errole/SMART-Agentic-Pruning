"""Allocation headroom (docs/allocation_headroom_plan.md): CPU, a toy Qwen3 (random weights) and synthetic records."""
import copy

import numpy as np
import pytest
import torch

from capprune import allocation_analysis as aa
from capprune import allocation_headroom as ah
from capprune import unstructured_feasibility as uf
from capprune.confirmatory import CATS
from capprune.model import build_units
from capprune.pruning import wanda
from capprune.pruning.masks import DenseStore, LiveDenseStore, PruneState

ELIG = list(ah.KINDS)
CFG = {"pruning": {"mode": "unstructured", "max_unit_sparsity": 0.9, "unstructured_count": "floor"}}
S = {"trials": 12, "init_trials": 4, "seed": 7, "init_box": 0.1, "box": 0.15, "sigma0": 0.03, "sigma_up": 1.5,
     "sigma_min": 0.005, "sigma_max": 0.1}


def _toy(seed: int = 0, layers: int = 6):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=192, num_hidden_layers=layers, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=128, tie_word_embeddings=True)
    m = Qwen3ForCausalLM(c).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.config.use_cache = False
    return m


def _calib():
    return torch.randint(0, 97, (8, 32), generator=torch.Generator().manual_seed(123))


def _shapes(units):
    return [ah.Shape(u.name, u.layer, u.kind, int(u.weight.shape[0]), int(u.weight.shape[1])) for u in units]


def _hash_after(model, target, cached: bool):
    units = build_units(model, "unstructured", ELIG)
    if cached:
        st = PruneState(units, "unstructured", mask_device="cpu")
        wanda.sequential_wanda(model, st, LiveDenseStore(units), _calib(), target, CFG, batch_size=4, cache_inputs=True,
                               offload_masks=True)
    else:
        st = PruneState(units, "unstructured")
        wanda.sequential_wanda(model, st, DenseStore(units), _calib(), target, CFG, batch_size=4)
    return uf.mask_hash(st.masks), st, units


@pytest.mark.parametrize("cached", [True, False])
def test_uniform_through_the_allocation_path_gives_the_float_paths_mask(cached):
    """A2 on a toy model: every matrix at the uniform level, through exact_allocation and a ratio per matrix, gives the
    same mask hash as Study 2's one-ratio call."""
    m0 = _toy()
    h_float, _, units = _hash_after(copy.deepcopy(m0), 0.35, cached)
    shapes = _shapes(units)
    al = ah.exact_allocation({s.name: 0.0 for s in shapes}, shapes, 0.35)
    assert al["shift"] == 0.0 and al["deviation"] == 0 and al["adjusted_matrices"] == 0
    assert all(al["k"][s.name] == int(s.cols * 0.35) for s in shapes)
    h_dict, _, _ = _hash_after(copy.deepcopy(m0), al["wanda_ratio"], cached)
    assert h_dict == h_float


def test_a_ratio_per_matrix_prunes_exactly_k_per_row_and_matches_the_count():
    m = _toy()
    units = build_units(m, "unstructured", ELIG)
    shapes = _shapes(units)
    al = ah.exact_allocation(ah.family_offsets(ah.fixed_theta("ramp_up_10"), shapes, 6), shapes, 0.35)
    h, st, units = _hash_after(m, al["wanda_ratio"], True)
    for u in units:
        assert torch.all((~st.masks[u.name]).sum(dim=1) == al["k"][u.name]), u.name
    assert sum(int((~st.masks[u.name]).sum()) for u in units) == al["achieved"]
    # the deeper blocks are pruned more
    assert al["by_layer"][-1] > al["by_layer"][0]


def _qwen4b_like_shapes(layers=36):
    out = []
    dims = {"q_proj": (4096, 2560), "k_proj": (1024, 2560), "v_proj": (1024, 2560), "o_proj": (2560, 4096),
            "gate_proj": (9728, 2560), "up_proj": (9728, 2560), "down_proj": (2560, 9728)}
    for L in range(layers):
        for k in ah.KINDS:
            out.append(ah.Shape(f"L{L}.{k}", L, k, *dims[k]))
    return out


@pytest.mark.parametrize("name", ["uniform", "ramp_up_5", "ramp_down_10", "attn_up_5", "attn_down_5"])
def test_every_fixed_candidate_hits_the_uniform_count_within_the_tolerance(name):
    sh = _qwen4b_like_shapes()
    al = ah.exact_allocation(ah.family_offsets(ah.fixed_theta(name), sh, 36), sh, 0.35, (0.05, 0.65), 1e-4)
    assert al["target"] == ah.uniform_count(sh, 0.35)
    assert abs(al["deviation"]) <= 1e-4 * al["prunable"]
    assert abs(al["deviation"]) <= max(s.rows for s in sh) // 2 + 1      # in practice far tighter than the tolerance
    assert al["ratio_min"] >= 0.05 - 1 / 2560 and al["ratio_max"] <= 0.65   # the per-row floor: at most one weight below
    if name == "attn_up_5":
        assert al["by_kind"]["q_proj"] - al["by_kind"]["gate_proj"] == pytest.approx(0.05, abs=0.002)


def test_random_settings_stay_in_bounds_and_hit_the_count():
    sh = _qwen4b_like_shapes()
    rng = np.random.default_rng(0)
    for _ in range(20):
        th = ah.canonical(rng.uniform(-0.15, 0.15, ah.DIM))
        al = ah.exact_allocation(ah.family_offsets(th, sh, 36), sh, 0.35)
        assert abs(al["deviation"]) <= 1e-4 * al["prunable"]
        assert al["ratio_min"] >= 0.05 - 1 / 2560 and al["ratio_max"] <= 0.65   # the per-row floor: at most one weight below
        # 37.5 %: the same offsets, the uniform 37.5 % count
        al2 = ah.exact_allocation(ah.family_offsets(th, sh, 36), sh, 0.375)
        assert abs(al2["achieved"] - ah.uniform_count(sh, 0.375)) <= 1e-4 * al2["prunable"]


def test_canonical_form_removes_the_constant_directions():
    sh = _qwen4b_like_shapes(12)
    th = ah.canonical(np.linspace(-0.05, 0.08, ah.DIM))
    shifted = th + np.r_[np.full(6, 0.02), np.full(7, -0.01)]
    a = ah.exact_allocation(ah.family_offsets(th, sh, 12), sh, 0.35)
    b = ah.exact_allocation(ah.family_offsets(shifted, sh, 12), sh, 0.35)
    assert a["k"] == b["k"]
    assert np.allclose(ah.canonical(shifted), th)


def test_depth_profile_interpolates_six_knots_across_the_layers():
    d = ah.depth_offsets([0, 1, 2, 3, 4, 5], 36)
    assert d[0] == 0 and d[35] == 5 and d[7] == 1 and d[14] == 2
    assert d[3] == pytest.approx(3 / 7)


def test_owl_formula_is_the_official_codes():
    r = [1.0, 2.0, 3.0, 5.0]
    s = ah.owl_layer_sparsity(r, 0.35, 0.08)
    a = (np.array(r) - 1) * (1 / 4 * 0.08 * 2)
    assert np.allclose(s, 1 - (a - a.mean() + 0.65))
    assert s.mean() == pytest.approx(0.35) and s[0] > s[-1]           # more outliers: less pruning
    assert ah.outlier_ratio(torch.tensor([1.0, 1.0, 1.0, 10.0]), 2) == 25.0


def test_owl_ratios_on_a_toy_model_use_dense_activations():
    m = _toy(layers=3)
    units = build_units(m, "unstructured", ELIG)
    before = [u.weight.clone() for u in units]
    r = ah.owl_outlier_ratios(m, units, _calib(), 4, 5)
    assert len(r) == 3 and all(0 <= x <= 100 for x in r)
    assert all(torch.equal(b, u.weight) for b, u in zip(before, units))   # nothing is pruned


def _fake_objective(theta):
    t = np.asarray(theta)
    return float(((t - 0.02) ** 2).sum())


def _fixed():
    return [{"name": n, "theta": list(ah.fixed_theta(n)), "objective": _fake_objective(ah.fixed_theta(n))}
            for n in ("uniform", "ramp_up_5", "ramp_down_5", "ramp_up_10", "ramp_down_10", "attn_up_5", "attn_down_5")]


def test_search_batches_depend_only_on_complete_earlier_batches():
    fx = _fixed()
    done = {}
    seen = []
    while True:
        props = ah.plan_batches(S, fx, done)
        frontier = [p for p in props if p["trial"] not in done]
        if not frontier:
            break
        k = frontier[0]["batch"]
        assert {p["batch"] for p in frontier} == {k} and len(frontier) == 2
        # half of the batch finished: the proposals of this batch are unchanged and the next batch is not proposed
        done[frontier[0]["trial"]] = _fake_objective(frontier[0]["theta"])
        props_half = ah.plan_batches(S, fx, done)
        assert [p for p in props_half if p["batch"] == k] == [p for p in props if p["batch"] == k]
        assert max(p["batch"] for p in props_half) == k
        done[frontier[1]["trial"]] = _fake_objective(frontier[1]["theta"])
        seen += frontier
    assert len(done) == S["trials"] and sorted(done) == list(range(1, S["trials"] + 1))
    # replaying from scratch gives the identical sequence (the restart rule)
    assert ah.plan_batches(S, fx, done) == ah.plan_batches(S, copy.deepcopy(fx), dict(done))
    assert [p["stage"] for p in seen[:4]] == ["lhs"] * 4 and seen[4]["stage"] == "es"
    # the order in which the two cards finish does not matter
    done2 = {}
    for t in sorted(done, key=lambda t: (-(t % 2), t)):
        pass
    assert ah.plan_batches(S, fx, {t: done[t] for t in reversed(sorted(done))}) == ah.plan_batches(S, fx, done)


def test_es_trials_are_mirrored_around_the_best_setting():
    fx = _fixed()
    done = {t: 1.0 for t in range(1, 5)}                               # the LHS trials are worse than every fixed one
    props = ah.plan_batches(S, fx, done)
    es = [p for p in props if p["batch"] == 3]
    best = min(fx, key=lambda f: f["objective"])
    assert es[0]["parent"] == best["name"]
    mid = (np.array(es[0]["theta"]) + np.array(es[1]["theta"])) / 2
    assert np.allclose(mid, ah.canonical(best["theta"]), atol=1e-12)   # no clipping at this sigma


def _rows(n_per=40):
    rows = []
    for c in CATS:
        for src in ("mmlu/test", "mmlu-cf/validation"):
            for subj in ("a", "b", "c"):
                for i in range(n_per // 6 + (1 if subj == "a" else 0)):
                    rows.append({"qid": f"{c}/{src}/{subj}/{i}", "category": c, "source": src, "subject": subj})
    return rows


def test_halves_are_stratified_disjoint_and_independent_of_input_order():
    rows = _rows()
    s1, g1, _ = ah.stratified_halves(rows, 5)
    s2, g2, _ = ah.stratified_halves(list(reversed(rows)), 5)
    assert [r["qid"] for r in s1] == [r["qid"] for r in s2] and [r["qid"] for r in g1] == [r["qid"] for r in g2]
    assert not ({r["qid"] for r in s1} & {r["qid"] for r in g1}) and len(s1) + len(g1) == len(rows)
    for c in CATS:
        assert abs(sum(r["category"] == c for r in s1) - sum(r["category"] == c for r in g1)) <= 1
        for src in ("mmlu/test", "mmlu-cf/validation"):
            for subj in ("a", "b", "c"):
                a = sum(1 for r in s1 if (r["category"], r["source"], r["subject"]) == (c, src, subj))
                b = sum(1 for r in g1 if (r["category"], r["source"], r["subject"]) == (c, src, subj))
                assert abs(a - b) <= 1
    s3, _, _ = ah.stratified_halves(rows, 6)
    assert [r["qid"] for r in s3] != [r["qid"] for r in s1]


def test_bootstrap_D_and_the_verdict_rule():
    rng = np.random.default_rng(0)
    cats = np.array([c for c in CATS for _ in range(400)])
    ref = [((rng.random(len(cats)) < 0.10).astype(float) - (rng.random(len(cats)) < 0.04)) for _ in range(3)]
    sel = [x * 0.3 for x in ref]                                        # a clearly better allocation
    b = ah.bootstrap_D(cats, ref, sel, 2000, 1)
    assert b["D"] > 0.01 and b["ci95"][0] > 0 and all(d > 0 for d in b["D_per_seed"])
    assert ah.verdict(b) == "GO"
    same = ah.bootstrap_D(cats, ref, ref, 500, 1)
    assert same["D"] == 0 and same["se"] == 0 and ah.verdict(same) == "NO-GO"
    worse = ah.bootstrap_D(cats, sel, ref, 500, 1)
    assert ah.verdict(worse) == "NO-GO"
    assert ah.verdict({"D": 0.015, "D_per_seed": [0.01, -0.001, 0.02], "ci95": [0.001, 0.03]}) == "INCONCLUSIVE"
    assert ah.verdict({"D": 0.009, "D_per_seed": [0.01, 0.01, 0.01], "ci95": [0.001, 0.009]}) == "NO-GO"
    avg = ah.bootstrap_D(cats, ref, sel, 500, 1, stat="avg4")
    assert avg["D"] > 0


def test_soft_probability_is_renormalised_over_the_four_letters():
    lp = np.log(np.array([[0.1, 0.2, 0.3, 0.1], [0.5, 0.25, 0.125, 0.125]]))
    assert np.allclose(ah.soft_correct(lp, np.array([2, 0])), [0.3 / 0.7, 0.5])


def test_ridge_cv_finds_a_linear_signal_and_none_in_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 13))
    y = X @ rng.normal(size=13) * 0.01 + rng.normal(size=120) * 0.001
    out = aa.ridge_cv(X, {"y": y, "noise": rng.normal(size=120)}, 5, 0, [0.01, 1, 100])
    assert out["y"]["r2_out_of_fold"] > 0.9 and out["noise"]["r2_out_of_fold"] < 0.1
