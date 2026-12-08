"""Proposal comparison (docs/proposal_compare_plan.md): CPU tests of the Part A analysis and the Part B replay."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from capprune import proposal_compare as pc
from capprune.config import load_config
from capprune.search import testing as T

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "proposal_compare.yaml"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_the_config_is_the_2x2_plus_one_extra_arm_and_the_four_testing_policies():
    cfg = load_config(str(CONFIG))
    A, B = cfg["proposal_compare"]["part_a"], cfg["proposal_compare"]["part_b"]
    kinds = {m: (cfg["methods"][m]["overrides"]["controller"]["kind"], cfg["methods"][m]["overrides"]["gate"]["kind"])
             for m in A["arms"]}
    assert sorted(kinds.values()) == sorted([("llm", "ppl"), ("llm", "capability"), ("heuristic", "ppl"),
                                             ("heuristic", "capability")])
    assert A["extra_arms"] == ["llm_cap_rr"] and cfg["matrix"]["targets"] == [0.2] and cfg["matrix"]["seeds"] == [0, 1, 2]
    # every LLM arm shares one controller block; the gate settings are the pilot's
    assert cfg["controller"]["model"] == "qwen2.5:7b-instruct" and cfg["search"]["max_iterations"] == 10
    assert cfg["gate"]["capability"]["budget"] == 5614 and cfg["gate"]["capability"]["tolerance"] == 0.03
    for (a, b) in A["comparisons"].values():
        assert a in A["arms"] and b in A["arms"]
    # the four policies exist in search/testing.py and share one decision rule
    for pol in B["policies"]:
        T.allocate(pol, ["x"], {"x": {"mean": 0.0, "sd": 0.1, "p_violate": 0.5}}, {}, {"x": 10}, 5, 0, 0.25)
    assert list(B["policies"]) == ["balanced", "loss_ranked", "neyman", "cap"]


def test_t_interval_matches_the_tabulated_quantile():
    r = pc.t_interval([1.0, 2.0, 3.0])
    assert r["mean"] == 2.0
    assert r["hi"] - r["mean"] == pytest.approx(4.302652729749464 / math.sqrt(3))
    assert pc.t_interval([5.0])["lo"] is None and pc.t_interval([])["mean"] is None


def test_category_losses_and_the_paired_bootstrap():
    rows = [{"qid": f"q{i}", "category": "STEM" if i < 50 else "Other"} for i in range(100)]
    dense = {f"q{i}": True for i in range(100)}
    a = {f"q{i}": i >= 5 for i in range(100)}            # STEM loses 5 of 50 = 10 points
    b = {f"q{i}": not (50 <= i < 52) for i in range(100)}  # Other loses 2 of 50 = 4 points
    cl = pc.category_losses(rows, dense, a)
    assert cl == {"Other": 0.0, "STEM": 10.0} and pc.worst(cl) == ("STEM", 10.0)
    same = pc.boot_worst_diff(rows, dense, a, a, 200, 1)
    assert same["lo"] == same["hi"] == 0.0
    d = pc.boot_worst_diff(rows, dense, a, b, 500, 1)
    assert d["lo"] <= 6.0 <= d["hi"]


def test_truth_labels():
    big = {c: [3000, 30, 30] for c in pc.CATS}                         # loss 0 on 3,000 items: certified
    assert pc.truth_label(big, 0.05, 0.03)[0] == "SAFE"
    harm = dict(big, STEM=[3000, 150, 30])                             # 4 points observed
    assert pc.truth_label(harm, 0.05, 0.03)[0] == "HARMFUL"
    bord = dict(big, STEM=[3000, 110, 30])                             # 2.67 points: not certified, not > 3
    assert pc.truth_label(bord, 0.05, 0.03)[0] == "BORDERLINE"


def _toy_checkpoint(n_per=300, lost=0, seed=0):
    rng = np.random.default_rng(seed)
    cats = np.repeat(np.array(pc.CATS), n_per)
    dense = rng.random(cats.size) < 0.6
    cand = dense.copy()
    stem = np.flatnonzero((cats == "STEM") & dense)[:lost]
    cand[stem] = False
    return dense, cand, cats


RULE = {"decision_rule": "per_domain", "accept_max_violation": 0.2, "reject_min_violation": 0.9, "min_fail_n": 60,
        "min_per_domain": 30, "round_size": 300, "limit": 0.03, "prior": [0.5, 4.0, 0.5], "mc_samples": 500,
        "alpha": 0.25}


def test_replay_shares_each_question_order_across_policies_and_budgets(monkeypatch):
    calls = []
    real = T.sequential_test

    def spy(**kw):
        calls.append((kw["policy"], kw["step_budget"], kw["seed"], kw["iteration"]))
        return real(**kw)

    monkeypatch.setattr(T, "sequential_test", spy)
    dense, cand, cats = _toy_checkpoint()
    out = pc.replay_checkpoint(dense, cand, cats, 7, RULE, ["balanced", "cap"], [300, 600], 3)
    assert out["decision"].shape == (2, 2, 3)
    orders = {}
    for pol, bud, s, it in calls:
        orders.setdefault((pol, bud), []).append((s, it))
    assert len({tuple(v) for v in orders.values()}) == 1 and orders[("cap", 600)] == [(0, 7), (1, 7), (2, 7)]
    again = pc.replay_checkpoint(dense, cand, cats, 7, RULE, ["balanced", "cap"], [300, 600], 3)
    assert np.array_equal(out["decision"], again["decision"]) and np.array_equal(out["used"], again["used"])
    assert (out["used"] <= np.array([300, 600])[None, :, None]).all()


def test_a_clearly_harmful_checkpoint_is_rejected_and_an_identical_one_never_is():
    dense, cand, cats = _toy_checkpoint(n_per=600, lost=120)  # STEM loses ~33 % of its correct answers
    bad = pc.replay_checkpoint(dense, cand, cats, 0, RULE, ["balanced", "loss_ranked", "neyman", "cap"], [1000], 3)
    assert (bad["decision"] == 1).all()
    dense, cand, cats = _toy_checkpoint(n_per=600, lost=0)
    same = pc.replay_checkpoint(dense, cand, cats, 1, RULE, ["balanced", "loss_ranked", "neyman", "cap"], [1000], 3)
    assert (same["decision"] != 1).all()


def test_summarize_group_counts_false_accepts_and_false_rejects():
    labels = np.array(["SAFE", "SAFE", "HARMFUL", "BORDERLINE"])
    dec = np.array([[0, 1], [0, 0], [0, 1], [2, 2]])   # seed 0: the harmful one accepted; seed 1: a safe one rejected
    used = np.array([[100, 200], [100, 100], [300, 300], [400, 400]])
    s = pc.summarize_group(dec, used, labels)
    assert s["false_accept_count"]["mean"] == 0.5 and s["false_accept_rate"]["mean"] == 0.5
    assert s["false_reject_rate"]["mean"] == 0.25 and s["undecided"]["mean"] == 0.25
    assert s["questions"]["mean"] == pytest.approx((225 + 250) / 2)
    assert (s["SAFE"], s["BORDERLINE"], s["HARMFUL"]) == (2, 1, 1)


def _fake_runs_root(root: Path) -> None:
    rng = np.random.default_rng(3)
    qids = np.array([f"q{i:04d}" for i in range(400)])
    cats = np.repeat(np.array(pc.CATS), 100)
    dense = rng.random(400) < 0.6
    # Study 2 layout: one level folder per checkpoint, with result.json holding the hash, counts and pass
    for lvl, lost in (("s05.0", 0), ("s10.0", 60)):
        cand = dense.copy()
        cand[np.flatnonzero((cats == "STEM") & dense)[:lost]] = False
        ld = root / "study2" / "confirm" / "toy-model" / "runs" / "seed0" / lvl
        ld.mkdir(parents=True)
        f = ld / "outcomes.npz"
        np.savez(f, qids=qids, category=cats, dense=dense, cand=cand)
        cnt = pc._counts(dense, cand, cats)
        from capprune.screen_confirm import iut_test

        res = {"outcomes_sha256": _sha(f), "counts": cnt,
               "pass": iut_test({c: tuple(v) for c, v in cnt.items()}, 0.05, 0.03)["pass"]}
        (ld / "result.json").write_text(json.dumps(res), encoding="utf-8")
    (root / "study2" / "confirm" / "toy-model" / "confirm.json").write_text("{}", encoding="utf-8")
    # paper A layout: one outcomes file per run with several positions, the records in confirm.json
    bd = root / "confirmatory" / "toy-2b" / "batches" / "main"
    bd.mkdir(parents=True)
    cands = np.stack([dense, dense.copy()])
    cands[1, np.flatnonzero((cats == "Other") & dense)[:5]] = False
    perm = rng.permutation(400)  # stored in another item order: the cache sorts by qid
    f = bd / "r1.outcomes.npz"
    np.savez(f, qids=qids[perm], category=cats[perm], dense=np.stack([dense, dense])[:, perm], cand=cands[:, perm],
             position=np.array([1, 2]))
    tested = [{"position": p, "counts": pc._counts(dense, cands[i], cats), "pass": False} for i, p in enumerate((1, 2))]
    from capprune.screen_confirm import iut_test

    for t in tested:
        t["pass"] = iut_test({c: tuple(v) for c, v in t["counts"].items()}, 0.05, 0.03)["pass"]
    conf = {"alpha": 0.05, "tolerance": 0.03,
            "runs": [{"run_id": "r1", "outcomes_file": f.name, "outcomes_sha256": _sha(f), "tested": tested[:1],
                      "scored_after_failure": tested[1:]}]}
    (bd / "confirm.json").write_text(json.dumps(conf), encoding="utf-8")


def _cfg(tmp_path: Path) -> dict:
    cfg = load_config(str(CONFIG))
    cfg["proposal_compare"]["out_dir"] = str(tmp_path / "out")
    B = cfg["proposal_compare"]["part_b"]
    B.update(runs_root=str(tmp_path / "runs"), budgets=[200, 400], replay_seeds=2, workers=1)
    B["rule"] = dict(B["rule"], mc_samples=300)
    return cfg


def test_build_replay_and_analyze_end_to_end(tmp_path):
    _fake_runs_root(tmp_path / "runs")
    cfg = _cfg(tmp_path)
    man = json.loads(pc.build_cache(cfg).read_text(encoding="utf-8"))
    assert len(man["checkpoints"]) == 4 and sum(man["labels"].values()) == 4
    assert {c["study"] for c in man["checkpoints"]} == {"study2", "paperA"}
    pc.replay(cfg, workers=1)
    shards = sorted((tmp_path / "out" / "partB" / "replay" / "shards").glob("*.npz"))
    assert len(shards) == 4
    mtimes = [p.stat().st_mtime_ns for p in shards]
    pc.replay(cfg, workers=1)                                     # resumable: nothing is replayed twice
    assert [p.stat().st_mtime_ns for p in shards] == mtimes
    R = json.loads(pc.analyze_b(cfg).read_text(encoding="utf-8"))
    assert set(R["results"]["all"]) == {f"{p}@{b}" for p in ("balanced", "loss_ranked", "neyman", "cap") for b in (200, 400)}
    assert "study2__toy-model" in R["results"] and "paperA__toy-2b" in R["results"]
    assert (tmp_path / "out" / "partB" / "analysis.md").exists()


def test_the_cache_refuses_a_changed_outcome_file(tmp_path):
    _fake_runs_root(tmp_path / "runs")
    f = tmp_path / "runs" / "study2" / "confirm" / "toy-model" / "runs" / "seed0" / "s05.0" / "outcomes.npz"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="SHA-256"):
        pc.build_cache(_cfg(tmp_path))


def _fake_part_a(root: Path, cfg: dict) -> None:
    rows = [{"qid": f"q{i}", "category": pc.CATS[i % 4]} for i in range(80)]
    dense_pq = {r["qid"]: True for r in rows}
    d = root / "dense" / "final"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"wall_seconds": 100.0, "freebaseqa": {"exact_match": 0.2},
                                                "wikitext2": {"perplexity": 16.7}, "gpu_seconds": 100.0}), encoding="utf-8")
    (d / "mmlu.json").write_text(json.dumps({"overall": 1.0, "per_question": dense_pq}), encoding="utf-8")
    for m, lose in (("llm_ppl", 8), ("llm_cap", 2), ("greedy_ppl", 6), ("greedy_cap", 1)):
        for s in (0, 1, 2):
            rd = root / f"{m}__t20__s{s}"
            (rd / "final").mkdir(parents=True)
            pq = {r["qid"]: not (r["category"] == "STEM" and int(r["qid"][1:]) < 4 * (lose + s)) for r in rows}
            (rd / "final" / "mmlu.json").write_text(json.dumps({"overall": sum(pq.values()) / 80, "per_question": pq}),
                                                     encoding="utf-8")
            (rd / "final" / "summary.json").write_text(json.dumps(
                {"achieved_sparsity": 0.01 * lose, "stop_reason": "max_iterations", "iterations": 10, "gpu_seconds": 50.0,
                 "wall_seconds": 60.0, "freebaseqa": {"exact_match": 0.19}, "wikitext2": {"perplexity": 17.0}}),
                encoding="utf-8")
            (rd / "DONE").write_text("{}", encoding="utf-8")
            with open(rd / "journal.jsonl", "w", encoding="utf-8") as fh:
                for it in range(1, 4):
                    fh.write(json.dumps({"type": "iteration", "iteration": it, "gate_decision": "accept",
                                         "gate": {"questions": 100 if "cap" in m else None},
                                         "controller": {"source": "llm"}, "timings": {"ppl_s": 1.0}}) + "\n")
    return rows


def test_part_a_records_and_paired_comparisons(tmp_path, monkeypatch):
    cfg = load_config(str(CONFIG))
    cfg["experiment"]["runs_dir"] = str(tmp_path / "partA")
    cfg["proposal_compare"]["out_dir"] = str(tmp_path / "out")
    cfg["proposal_compare"]["part_a"]["extra_arms"] = []
    cfg["proposal_compare"]["part_a"]["bootstrap"]["resamples"] = 200
    rows = _fake_part_a(tmp_path / "partA", cfg)
    monkeypatch.setattr(pc, "final_rows", lambda c: rows)
    R = json.loads(pc.part_a(cfg).read_text(encoding="utf-8"))
    runs = {(r["method"], r["seed"]): r for r in R["runs"]}
    assert runs[("llm_cap", 0)]["questions"] == 300 and runs[("llm_ppl", 0)]["questions"] == 0
    assert runs[("llm_ppl", 1)]["worst_category"] == "STEM" and runs[("llm_ppl", 1)]["early_stop"] is False
    g = R["comparisons"]["gate_llm"]
    assert [p["sparsity"]["diff"] for p in g["per_seed"]] == pytest.approx([-0.06] * 3)
    assert g["worst_loss_over_seeds"]["mean"] == pytest.approx(runs[("llm_cap", 0)]["worst_loss"] - runs[("llm_ppl", 0)]["worst_loss"])
    assert R["gpu_hours"]["controller_card_reserved"] == pytest.approx(6 * 60 / 3600)
    assert (tmp_path / "out" / "partA" / "analysis.md").exists()
