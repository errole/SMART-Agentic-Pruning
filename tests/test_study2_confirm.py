"""Study 2 confirmation (docs/study2_plan.md sections 3-7): CPU tests on a toy Qwen3 with the real Wanda (cached path,
masks on the CPU), the real restore from a safetensors snapshot with the bit fingerprint, and the real mask hash. The
scorer is synthetic but reads the live weights (their zero fraction), so scoring a wrong model state shows."""
import json
import zlib

import numpy as np
import pytest
import torch

from capprune import study2 as s2
from capprune import study2_confirm as sc
from capprune.confirmatory import CATS
from capprune.model import build_units
from capprune.pruning.masks import LiveDenseStore
from capprune.pruning.reload import weight_keys

ELIG = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CFG = {"pruning": {"mode": "unstructured", "max_unit_sparsity": 0.9, "unstructured_count": "floor"}}
LEVELS = [0.05, 0.25, 0.60]
SEEDS = [0, 1]
MBT = 4096


# ============================================================================ the toy world
def _toy():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=192, num_hidden_layers=3, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=128, tie_word_embeddings=True)
    m = Qwen3ForCausalLM(c).eval().to(torch.bfloat16)
    for p in m.parameters():
        p.requires_grad_(False)
    m.config.use_cache = False
    return m


def _items(per_cat=500):
    rows = []
    for c in CATS:
        for i in range(per_cat):
            q = f"{c[:3].lower()}-{i:04d}"
            rows.append({"qid": q, "category": c, "subject": "x", "question": q, "choices": ["a", "b", "c", "d"],
                         "answer": int(zlib.crc32(q.encode()) % 4), "source": "mmlu-cf/validation" if i % 3 == 0 else "mmlu/test"})
    return rows


class World:
    """The toy model, its snapshot on disk, the calibration windows, the frozen hashes, and a scorer."""

    def __init__(self, tmp, shrink=None):
        from safetensors.torch import save_file

        self.model = _toy()
        self.units = build_units(self.model, "unstructured", ELIG)
        snap = tmp / "snap"
        snap.mkdir(parents=True, exist_ok=True)
        params = dict(self.model.named_parameters())
        save_file({k: params[k].detach().clone().contiguous() for k in weight_keys(self.model, self.units).values()},
                  str(snap / "model.safetensors"))
        self.live = LiveDenseStore(self.units)
        self.restore = sc.make_restore(self.model, self.units, snap, self.live)
        pool = torch.randint(0, 97, (24, 16), generator=torch.Generator().manual_seed(5))
        self.win = {0: list(range(0, 8)), 1: list(range(8, 16))}
        total = sum(p.numel() for p in self.model.parameters())
        self.prune = sc.make_prune(self.model, self.units, self.live, pool, self.win, CFG, 4, total)
        self.prunable = sum(u.weight.numel() for u in self.units)
        self.shrink = shrink or {}
        self.calls = 0
        self.crash_at = None

    def zero_fraction(self) -> float:
        return float(sum(int((u.weight == 0).sum()) for u in self.units)) / self.prunable

    def freeze(self) -> dict[int, list[dict]]:
        out = {}
        dirty = False
        for s in SEEDS:
            seq = []
            for x in LEVELS:
                if dirty:
                    self.restore()
                info = self.prune(s, x)
                dirty = True
                seq.append({"level": x, "name": s2.level_name(x), "mask_hash": info["mask_hash"], "zeroed": info["zeroed"],
                            "layer_sparsity": info["zeroed"] / self.prunable, "share_of_all": info["share_of_all"]})
            out[s] = seq
        self.restore()
        return out

    def scorer(self, shots):
        def score(rows, budget):
            self.calls += 1
            if self.crash_at is not None and self.calls == self.crash_at:
                raise RuntimeError("simulated crash")
            z = self.zero_fraction()
            key = (rows[0]["category"], rows[0]["qid"], z > 0)
            used = int(self.shrink.get(key, {}).get(int(budget), budget))
            out = {}
            for r in rows:
                rng = np.random.default_rng([zlib.crc32(r["qid"].encode()), shots])
                base = rng.normal(size=4)
                base[r["answer"]] += 1.2
                lg = base + np.array([0.0, 0.0, 0.0, 3.0 * max(0.0, z - 0.3)])   # above 30 % zeros: a shift towards D
                lp = lg - np.log(np.exp(lg).sum())
                pred = int(np.argmax(lp))
                out[r["qid"]] = {"logp": [float(v) for v in lp], "pred": pred, "correct": int(pred == r["answer"])}
            return out, used

        return score


def _engine(w, out, frozen, loader, s3=5):
    return sc.Engine(out, frozen, SEEDS, loader, w.prune, w.restore, {0: w.scorer(0), 5: w.scorer(5)}, MBT, 0.05, 0.03,
                     2026, 100, s3)


class Loader:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return _items()


@pytest.fixture(scope="module")
def frozen_ref(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("ref"))
    return w.freeze()


# ============================================================================ pure rules
def test_the_fixed_sequence_stops_at_the_first_failure_and_claims_the_last_pass():
    n = 3000
    ok, bad = (n, 10, 5), (n, 200, 5)
    lv = [{"name": f"L{k}", "level": 0.05 * k, "zeroed": k, "counts": {c: (ok if k in (1, 2, 4) else bad) for c in CATS}}
          for k in range(1, 6)]
    r = sc.sequence(lv, sc.cp_test(0.05, 0.03))
    assert (r["position"], r["claim"], r["first_failure"]) == (2, "L2", "L3")
    assert [t["name"] for t in r["tested"]] == ["L1", "L2", "L3"]          # L4 passes but is never tested
    lv[0]["counts"] = {c: bad for c in CATS}
    assert sc.sequence(lv, sc.cp_test(0.05, 0.03))["position"] == 0       # nothing claimed if the first level fails
    with pytest.raises(ValueError):
        sc.sequence(list(reversed(lv)), sc.cp_test(0.05, 0.03))


def test_the_iut_needs_every_category():
    good = {c: (3000, 10, 5) for c in CATS}
    assert sc.cp_test(0.05, 0.03)(good)["pass"]
    one_bad = {**good, "Other": (3000, 120, 5)}
    r = sc.cp_test(0.05, 0.03)(one_bad)
    assert not r["pass"] and r["upper"]["Other"] > 0.03 and all(r["upper"][c] <= 0.03 for c in CATS if c != "Other")
    assert all(r["upper_bonferroni_descriptive"][c] >= r["upper"][c] for c in CATS)   # description only, wider


def test_s1_exact_test_uses_the_score_statistic_against_the_certified_critical_value():
    from capprune import bounds as B

    zc = lambda n, tol, alpha: -1.6449  # noqa: E731 (a stub of the certified z*)
    counts = {c: (3000, 40, 10) for c in CATS}
    r = sc.exact_test(0.05, 0.03, zc)(counts)
    z = float(B.score_z(3000, np.array([40]), np.array([10]), 0.03)[0])
    assert r["pass"] == (z <= -1.6449) and r["z"]["STEM"] == pytest.approx(z)
    lv = [{"name": f"L{k}", "level": k / 10, "zeroed": k, "counts": {c: (3000, 10 * k * k, 5) for c in CATS}} for k in range(1, 6)]
    s1 = sc.sequence(lv, sc.exact_test(0.05, 0.03, zc))
    primary = sc.sequence(lv, sc.cp_test(0.05, 0.03))
    assert s1["position"] >= primary["position"]                         # the exact test is less conservative here
    assert sc.sequence(lv, sc.cp_test(0.05, 0.02))["position"] <= primary["position"]   # S2: a 2-point limit


def test_s6_draws_take_the_given_fraction_of_each_category_seeded():
    qids = [f"q{i:05d}" for i in range(1000)]
    cats = np.array([CATS[i % 4] if i < 900 else "Other" for i in range(1000)])
    d = sc.s6_draws(qids, cats, [0.5, 0.25], 5, 20261124)
    assert set(d) == {"0.5", "0.25"}
    for f, lst in d.items():
        for idx in lst:
            for c in CATS:
                assert int((cats[idx] == c).sum()) == int(np.floor(float(f) * (cats == c).sum()))
            assert len(set(idx.tolist())) == len(idx)
    assert not np.array_equal(d["0.5"][0], d["0.5"][1])
    again = sc.s6_draws(qids, cats, [0.5, 0.25], 5, 20261124)
    assert all(np.array_equal(a, b) for a, b in zip(d["0.5"], again["0.5"]))


def test_s7_explains_a_pure_letter_bias_shift_completely():
    rng = np.random.default_rng(0)
    n = 2000
    answer = rng.integers(0, 4, n)
    base = rng.normal(size=(n, 4))
    base[np.arange(n), answer] += 1.0
    dlogp = base - np.log(np.exp(base).sum(1, keepdims=True))
    dense = dlogp.argmax(1) == answer
    shifted = dlogp + np.array([-1.5, -1.5, -1.5, 0.0])                   # on the fit grid
    cpred = shifted.argmax(1)
    cand = cpred == answer
    r = sc.s7_category(dlogp, answer, dense, cand, cpred)
    assert r["observed"] > 0.01 and r["explained"] == pytest.approx(r["observed"]) and abs(r["remainder"]) < 1e-12
    noise = cand.copy()
    noise[rng.choice(n, 100, replace=False)] = False                       # extra losses no bias explains
    r2 = sc.s7_category(dlogp, answer, dense, noise, np.where(noise, answer, (answer + 1) % 4))
    assert r2["remainder"] > 0.01
    assert sum(r["pruned_predicted_letters"].values()) == n


def test_s5_disagreement_and_the_hypotheses():
    m = lambda lv: {"runs": {str(s): {"claim_level": x} for s, x in enumerate(lv)}}  # noqa: E731
    h = sc.hypotheses({"qwen3-4b": m([0.15, 0.15, 0.10]), "qwen3-8b": m([0.20, 0.25, 0.20]), "qwen3-14b": m([0.25, 0.25, 0.20]),
                       "granite-3.3-8b": m([0.15, 0.10, 0.175])}, [0, 1, 2])
    assert h["H1"]["supported"] and h["H2"]["supported"] and not h["H3"]["supported"]
    assert h["H4"] == {"result": "not evaluated", "reason": sc.ARM_A["decision"]}
    h2 = sc.hypotheses({"qwen3-4b": m([0.40, 0.15, 0.10]), "qwen3-8b": m([0.40, 0.25, 0.20]), "qwen3-14b": m([0.40, 0.25, 0.20])}, [0, 1, 2])
    assert not h2["H1"]["supported"] and h2["H3"] == {"result": "incomplete"}
    assert s2.matched_checkpoints([0.04, 0.08], [0.03, 0.05, 0.09]) == [{"checkpoint": 0, "share": 0.03, "position": 1, "positions": [1]},
                                                                       {"checkpoint": 1, "share": 0.05, "position": 2, "positions": [2]}]


# ============================================================================ the engine on the toy model
def test_the_engine_scores_every_level_persists_and_claims(tmp_path, frozen_ref):
    w = World(tmp_path)
    frozen = w.freeze()
    assert frozen == frozen_ref                                            # the toy masks are reproducible
    ld = Loader()
    rec = _engine(w, tmp_path / "out", frozen, ld).run()
    assert ld.calls == 1
    out = tmp_path / "out"
    from capprune.screen_confirm import fixed_sequence

    for s in SEEDS:
        res = [json.loads((out / "runs" / f"seed{s}" / e["name"] / "result.json").read_text()) for e in frozen[s]]
        for r, e in zip(res, frozen[s]):
            with np.load(out / "runs" / f"seed{s}" / e["name"] / "outcomes.npz") as z:
                assert z["dense_logp"].shape == (2000, 4) and z["cand_logp"].shape == (2000, 4)
                assert np.array_equal(z["cand"], z["cand_pred"] == z["answer"])
                assert np.array_equal(z["dense"], z["dense_pred"] == z["answer"])
                # the scorer saw the pruned weights: D gains with the level's sparsity
                assert (z["cand_pred"] == 3).sum() >= (z["dense_pred"] == 3).sum()
            assert r["mask_hash"] == e["mask_hash"] and r["batches_shrunk"] == 0
        fs = fixed_sequence([{"id": r["name"], "params_removed": r["zeroed"], "counts": {c: tuple(r["counts"][c]) for c in CATS}}
                             for r in res], 0.05, 0.03)
        assert rec["claims"][str(s)]["claim"] == fs["claim"] == "s25.0"     # 60 % shifts the letters: it fails
        s3 = out / "runs" / f"seed{s}" / "s3_5shot.json"
        assert s3.exists() == bool(rec["claims"][str(s)]["position"])
    with np.load(out / "dense0.npz") as z:
        assert z["correct"].dtype == bool and z["logp"].shape == (2000, 4)
    inv = [json.loads(x) for x in (out / "invocations.jsonl").read_text().splitlines()]
    assert [x["event"] for x in inv] == ["items_read", "finished"]


def test_the_first_mask_is_checked_before_any_item_is_read(tmp_path, frozen_ref):
    w = World(tmp_path)
    bad = {s: [dict(e) for e in v] for s, v in frozen_ref.items()}
    bad[0][0]["mask_hash"] = "0" * 64
    ld = Loader()
    with pytest.raises(SystemExit, match="differs from the frozen"):
        _engine(w, tmp_path / "out", bad, ld).run()
    assert ld.calls == 0 and not (tmp_path / "out" / "dense0.npz").exists()


def test_a_later_level_whose_mask_differs_is_not_scored(tmp_path, frozen_ref):
    w = World(tmp_path)
    bad = {s: [dict(e) for e in v] for s, v in frozen_ref.items()}
    bad[1][1]["mask_hash"] = "f" * 64
    ld = Loader()
    with pytest.raises(SystemExit, match="seed 1 s25.0"):
        _engine(w, tmp_path / "out", bad, ld).run()
    runs = tmp_path / "out" / "runs"
    assert (runs / "seed1" / "s05.0" / "result.json").exists() and not (runs / "seed1" / "s25.0").exists()
    assert ld.calls == 1


def test_a_crash_resumes_from_the_cache_with_identical_results(tmp_path, frozen_ref):
    ref = tmp_path / "ref"
    w0 = World(tmp_path / "w0")
    _engine(w0, ref, frozen_ref, Loader()).run()
    w = World(tmp_path / "w1")
    w.crash_at = 70                                                       # inside seed 0's second level
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="simulated crash"):
        _engine(w, out, frozen_ref, Loader()).run()
    w2 = World(tmp_path / "w2")
    rec = _engine(w2, out, frozen_ref, Loader()).run()
    assert rec["work"]["batches_replayed"] > 0
    for s in SEEDS:
        for e in frozen_ref[s]:
            a = json.loads((ref / "runs" / f"seed{s}" / e["name"] / "result.json").read_text())
            b = json.loads((out / "runs" / f"seed{s}" / e["name"] / "result.json").read_text())
            assert a["counts"] == b["counts"] and a["upper"] == b["upper"]
            with np.load(ref / "runs" / f"seed{s}" / e["name"] / "outcomes.npz") as za, \
                    np.load(out / "runs" / f"seed{s}" / e["name"] / "outcomes.npz") as zb:
                assert all(np.array_equal(za[k], zb[k]) for k in za.files)
    inv = [json.loads(x)["event"] for x in (out / "invocations.jsonl").read_text().splitlines()]
    assert inv == ["items_read", "items_read", "finished"]               # the second read is recorded


def test_an_out_of_memory_shrink_is_applied_to_both_sides(tmp_path, frozen_ref):
    rows = _items()
    first = sc.make_batches(rows, 2026, 100)[0]
    k = (first[0], first[2][0]["qid"])
    # the pruned side shrinks 4096 -> 2048; then the dense side shrinks 2048 -> 1024; the pruned side follows
    shrink = {(*k, True): {MBT: MBT // 2}, (*k, False): {MBT // 2: MBT // 4}}
    w = World(tmp_path, shrink=shrink)
    rec = _engine(w, tmp_path / "out", frozen_ref, Loader(), s3=None).run()
    r = json.loads((tmp_path / "out" / "runs" / "seed0" / "s05.0" / "result.json").read_text())
    assert r["batches_shrunk"] == len(first[2]) and r["dense_rescore_rounds"] == 1
    with np.load(tmp_path / "out" / "runs" / "seed0" / "s05.0" / "outcomes.npz") as z:
        i = list(z["qids"]).index(first[2][0]["qid"])
        assert z["budget"][i] == MBT // 4 and z["first_budget"][i] == MBT
    assert rec["work"]["dense_rescored_batches"] >= 2


# ============================================================================ the refusals before any row is read
def _cfg(tmp, sha):
    return {"_config_dir": str(tmp), "study2": {"out_dir": str(tmp / "study2"), "plan_file": "x",
                                                "confirmation": {"freeze_list_sha256": sha}}}


def _freeze_list(tmp, regs):
    from capprune.utils.io import atomic_write_json, sha256_file

    p = tmp / "study2" / "freeze_list.json"
    atomic_write_json(p, {"plan": {"registrations": regs}, "models": {"qwen3-8b": {"registration_sha256": regs["qwen3-8b"]}}})
    return sha256_file(p)


def test_preflight_refuses_a_dirty_tree_an_unregistered_plan_and_a_wrong_freeze_list(tmp_path, monkeypatch):
    regs = {"qwen3-8b": "a" * 64, "qwen3-4b": "b" * 64}
    sha = _freeze_list(tmp_path, regs)
    plan = {"plan": "docs/study2_plan.md", "plan_commit": "c" * 40, "registrations": regs}
    monkeypatch.setattr(sc, "_git", lambda *a: "")
    monkeypatch.setattr(s2, "require_registered_plan", lambda cfg: plan)
    assert sc.preflight(_cfg(tmp_path, sha), "qwen3-8b")["freeze_list_sha256"] == sha   # everything verifies
    monkeypatch.setattr(sc, "_git", lambda *a: " M capprune/x.py")
    with pytest.raises(SystemExit, match="not clean"):
        sc.preflight(_cfg(tmp_path, sha), "qwen3-8b")
    monkeypatch.setattr(sc, "_git", lambda *a: "")

    def unregistered(cfg):
        raise SystemExit("the plan does not record qwen3-14b's registration hash")

    monkeypatch.setattr(s2, "require_registered_plan", unregistered)
    with pytest.raises(SystemExit, match="registration hash"):
        sc.preflight(_cfg(tmp_path, sha), "qwen3-8b")
    monkeypatch.setattr(s2, "require_registered_plan", lambda cfg: plan)
    with pytest.raises(SystemExit, match="freeze list hashes to"):
        sc.preflight(_cfg(tmp_path, "0" * 64), "qwen3-8b")
    monkeypatch.setattr(s2, "require_registered_plan", lambda cfg: {**plan, "registrations": {**regs, "qwen3-8b": "d" * 64}})
    with pytest.raises(SystemExit, match="current registrations"):
        sc.preflight(_cfg(tmp_path, sha), "qwen3-8b")


def test_the_real_plan_check_refuses_an_uncommitted_or_unregistered_plan(tmp_path, monkeypatch):
    cfg = {"_config_dir": str(s2.REPO / "configs"), "study2": {"plan_file": "../docs/study2_plan.md", "models": {}}}
    monkeypatch.setattr(s2, "_git", lambda *a: "" if a[0] == "status" else "not a hash")
    with pytest.raises(SystemExit, match="commit"):
        s2.require_registered_plan(cfg)
    monkeypatch.setattr(s2, "_git", lambda *a: "" if a[0] == "status" else "e" * 40)
    monkeypatch.setattr(s2, "model_keys", lambda cfg: ["toy"])
    monkeypatch.setattr(s2, "model_rc", lambda cfg, key: {"_config_dir": str(tmp_path), "confirmatory": {"out_dir": str(tmp_path)}})
    (tmp_path / "registration.json").write_text("{\"not\": \"in the plan\"}")
    with pytest.raises(SystemExit, match="does not record toy"):
        s2.require_registered_plan(cfg)


# ============================================================================ the analysis on the toy run (S1-S7)
def test_the_analysis_rederives_every_claim_and_computes_s1_to_s7(tmp_path, frozen_ref, monkeypatch):
    from capprune.utils.io import atomic_write_json

    w = World(tmp_path)
    cdir = tmp_path / "confirm" / "toy"
    _engine(w, cdir, frozen_ref, Loader()).run()
    fz = tmp_path / "study2" / "toy" / "freeze"
    atomic_write_json(fz / "model.json", {"dense_ppl": {"value": 10.0}})
    for s in SEEDS:
        for e in frozen_ref[s]:
            atomic_write_json(fz / "levels" / f"seed{s}_{e['name']}.json", {"ppl": {"value": 10.0 + e["level"]}})
    cfg = {"_config_dir": str(tmp_path), "study2": {"out_dir": str(tmp_path / "study2"), "confirmation": {
        "alpha": 0.05, "tolerance": 0.03, "s2_tolerance": 0.02, "s3_shots": 5, "exact_test_record": str(tmp_path / "none.json"),
        "s6": {"fractions": [0.5, 0.25], "draws": 4, "seed": 20261124}}}}
    zc = lambda n, tol, alpha: -1.6449  # noqa: E731
    zc.table, zc.computed = {}, {}
    monkeypatch.setattr(sc, "_zcrit_factory", lambda cfg: zc)
    res = sc.analyze_model(cfg, "toy", cdir, SEEDS, LEVELS, tmp_path / "analysis.json")
    conf = json.loads((cdir / "confirm.json").read_text())
    for s in SEEDS:
        r = res["runs"][str(s)]
        assert r["claim"] == conf["claims"][str(s)]["claim"]
        assert len(r["levels"]) == len(LEVELS) and set(r["S7"]) == {s2.level_name(x) for x in LEVELS}
        assert r["S1"]["position"] >= 0 and r["S2"]["position"] <= r["position"]
        assert set(r["S6"]) == {"0.5", "0.25"} and len(r["S6"]["0.5"]["positions"]) == 4
        assert r["S4"]["every_level"]["s05.0"] == pytest.approx(10.05 / 10.0)
        for x in r["levels"]:
            for c in CATS:
                n, lost, gained = x["counts"][c]
                assert x["S5"][c]["disagreement"] == pytest.approx((lost + gained) / n)
        if r["position"]:
            assert r["S3"]["dense_equals_dense_record"] and r["S3"]["claim"] == r["claim"]
    # a changed outcome file is refused
    p = cdir / "runs" / "seed0" / "s05.0" / "outcomes.npz"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="changed after it was written"):
        sc.analyze_model(cfg, "toy", cdir, SEEDS, LEVELS)
