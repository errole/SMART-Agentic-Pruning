"""Study 3 (docs/study3_plan.md): CPU tests of the registered rules, the batch layout, and the engine on a toy model."""
import json
from pathlib import Path

import pytest

from capprune import study3 as s3
from capprune.config import load_config
from capprune.population_regate import population_bounds
from capprune.screen_confirm import iut_test

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "study3.yaml"
REPORT_SECTION_1 = {  # docs/study2_report.md section 1: the claims of seeds 0, 1, 2
    "qwen3-4b": ("s32.5", "s32.5", "s30.0"), "qwen3-8b": ("s32.5", "s32.5", "s30.0"),
    "qwen3-14b": ("s35.0", "s35.0", "s35.0"), "granite-3.3-8b": ("s30.0", "s30.0", "s22.5")}


def test_the_configured_mmlu_claims_are_study2_report_section_1():
    cfg = load_config(str(CONFIG))
    mc = cfg["study3"]["mmlu_claims"]
    assert {k: tuple(v[s] for s in ("0", "1", "2")) for k, v in mc.items()} == REPORT_SECTION_1
    on = [k for c in ("0", "1") for k in cfg["study3"]["cards"][c]]
    assert sorted(on) == sorted(mc) and len(on) == len(set(on))
    assert [cfg["study3"]["cards"][c][0] for c in ("0", "1")] == ["qwen3-4b", "qwen3-8b"]   # 4B and 8B first


def test_the_ladder_and_the_harm_test_use_study2s_bound():
    n, lost, gained = 3994, 260, 140
    lb, ub = population_bounds(n, lost, gained, 0.05, 0.05)
    lt = s3.ladder_test(n, lost, gained, 0.05, 0.03)
    assert lt["upper"] == pytest.approx(iut_test({"x": (n, lost, gained)}, 0.05, 0.03)["upper"]["x"]) == pytest.approx(ub)
    assert not lt["pass"] and ub > 0.03
    assert s3.lower_bound(n, lost, gained, 0.05) == pytest.approx(lb)
    assert not s3.harm_test(n, lost, gained, 0.05, 0.02)["shown"]
    assert s3.harm_test(n, 330, 120, 0.05, 0.02)["shown"]
    assert s3.ladder_test(n, 60, 40, 0.05, 0.03)["pass"]


def test_the_harm_p_value_inverts_the_lower_bound():
    n = 3994
    p_yes = s3.harm_p(n, 330, 120, 0.02)
    p_no = s3.harm_p(n, 260, 140, 0.02)
    assert p_yes < 0.05 < p_no
    assert s3.lower_bound(n, 330, 120, p_yes * 1.001) > 0.02 >= s3.lower_bound(n, 330, 120, p_yes * 0.999)
    assert s3.harm_p(n, 10, 50, 0.02) == 1.0


def test_holm():
    h = s3.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.2}, 0.05)
    assert h["a"]["p_holm"] == pytest.approx(0.04) and h["a"]["rejected"]
    assert h["c"]["p_holm"] == pytest.approx(0.09) and not h["c"]["rejected"]
    assert h["b"]["p_holm"] == pytest.approx(0.09) and not h["b"]["rejected"]
    assert h["d"]["p_holm"] == pytest.approx(0.2)


def test_a_sequence_over_scored_positions_stops_at_the_first_failure_or_is_censored():
    assert s3.sequence_over({1: True, 2: True, 3: False}, 12) == {"position": 2, "censored": False, "first_failure": 3}
    assert s3.sequence_over({1: False}, 12) == {"position": 0, "censored": False, "first_failure": 1}
    assert s3.sequence_over({1: True, 2: True, 5: True}, 12) == {"position": 2, "censored": True, "first_failure": None}
    assert s3.sequence_over({k: True for k in range(1, 13)}, 12) == {"position": 12, "censored": False, "first_failure": None}


def test_f1_and_f2():
    assert s3.f1_support({"a": 3, "b": 9}, {"a": 10, "b": 10})
    assert not s3.f1_support({"a": 3, "b": 10}, {"a": 10, "b": 10})
    model_of = {f"{m}/{s}": m for m in "wxyz" for s in range(3)}
    shown = {r: r[0] in "wx" for r in model_of}
    assert not s3.f2_support(shown, model_of)["supported"]          # 6 runs but 2 models
    shown["y/0"] = True
    assert s3.f2_support(shown, model_of)["supported"]
    shown = {r: r in ("w/0", "x/0", "y/0", "z/0", "w/1") for r in model_of}
    assert not s3.f2_support(shown, model_of)["supported"]          # 5 runs


def test_the_relaxed_scorer_accepts_a_gold_answer_as_whole_words():
    assert s3.relaxed_correct("The Beatles", ["beatles"])
    assert s3.relaxed_correct("los angeles lakers", ["Lakers"])
    assert not s3.relaxed_correct("lakers", ["los angeles lakers"])
    assert not s3.relaxed_correct("start", ["art"])
    assert s3.relaxed_correct("classical guitar", ["guitar"])


def test_the_batch_layout_is_the_scorers_own():
    rows = [{"qid": f"q{i:03d}", "question": "x"} for i in range(70)]
    lengths = [(i * 7) % 5 for i in range(70)]
    prompts = [(r, [0] * L) for r, L in zip(rows, lengths)]
    prompts.sort(key=lambda x: len(x[1]), reverse=True)       # eval.freebaseqa.evaluate's sort
    want = [[r["qid"] for r, _ in prompts[i : i + 32]] for i in range(0, 70, 32)]
    got = s3.batches_of(rows, lengths, 32)
    assert [[r["qid"] for r in b] for b in got] == want
    with pytest.raises(ValueError):
        s3.batches_of(rows[::-1], lengths, 32)


def test_the_exclusion_rule_option_b():
    sealed = [{"qid": "D-1", "question": "Who wrote Hamlet?"}, {"qid": "D-2", "question": "who wrote the hamlet"},
              {"qid": "D-3", "question": "Which planet is largest?"}, {"qid": "D-4", "question": "What is the capital of France?"},
              {"qid": "D-10", "question": "Which planet is the largest"}, {"qid": "D-6", "question": "Which river is longest in Africa?"}]
    others = ["Who wrote Hamlet", "What city is the capital of France?"]
    ex = s3.exclusion_list(sealed, others, 0.8)
    assert set(ex) == {"D-1", "D-2", "D-4", "D-10"}
    assert ex["D-1"].startswith("equal") and ex["D-4"].startswith("token Jaccard 0.833")
    assert ex["D-10"] == "a repeat of D-3 in the same file"      # the lowest numeric id is kept
    assert s3.max_jaccard(["Which river is longest in Africa?"], others)[0] < 0.8


def test_the_needed_losses():
    f1 = s3.needed_loss(3994, 0.10, 0.05, "upper", 0.03)
    hm = s3.needed_loss(3994, 0.10, 0.05, "lower", 0.02)
    assert 1.0 < f1 < 2.5 < 3.0 < hm < 4.0
    assert s3.needed_loss(3994, 0.06, 0.05, "lower", 0.02) < hm


# ============================================================================ the engine on a toy model
LEVELS = [0.05, 0.10, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.40]


def _frozen():
    return {s: [{"name": f"s{100 * x:04.1f}", "level": x, "zeroed": int(1000 * x), "share_of_all": x * 0.9,
                 "layer_sparsity": x, "mask_hash": f"h{s}-{x}"} for x in LEVELS] for s in (0, 1)}


class Toy:
    """Dense answers item i correctly iff i is even; pruned at level x loses the even items with i % 100 < 100 x - 20."""

    def __init__(self, crash_after=None):
        self.level, self.calls, self.crash_after = None, [], crash_after

    def prune(self, seed, level):
        self.level = (seed, level)
        return {"mask_hash": f"h{seed}-{level}"}

    def restore(self):
        self.level = None

    def score(self, rows):
        if self.crash_after is not None and len(self.calls) >= self.crash_after:
            raise RuntimeError("simulated crash")
        self.calls.append((self.level, tuple(r["qid"] for r in rows)))
        out = {}
        for r in rows:
            i = int(r["qid"][1:])
            ok = i % 2 == 0
            if self.level is not None and ok and i % 100 < 100 * self.level[1] - 20:
                ok = False
            out[r["qid"]] = {"pred": "a" if ok else "b", "correct": ok}
        return out


def _engine(tmp_path, toy, rows):
    return s3.Engine(tmp_path / "m", _frozen(), {0: 10, 1: 9}, lambda: list(rows),
                     lambda rs: s3.batches_of(sorted(rs, key=lambda r: r["qid"]), [1] * len(rs), 32),
                     toy.prune, toy.restore, toy.score, 0.05, 0.03, 0.02, {"model": "toy"}, "TEST")


def test_the_engine_ladder_harm_level_resume_and_single_read(tmp_path):
    rows = [{"qid": f"q{i:04d}", "question": "x", "answers": ["a"]} for i in range(400)]
    toy = Toy(crash_after=40)
    with pytest.raises(RuntimeError):
        _engine(tmp_path, toy, rows).run()
    done = list(toy.calls)
    toy2 = Toy()
    rec = _engine(tmp_path, toy2, rows).run()
    # no stored batch was scored again
    assert not set(done) & set(toy2.calls)
    ev = [json.loads(x)["event"] for x in (tmp_path / "m" / "invocations.jsonl").read_text().splitlines()]
    assert ev == ["items_read", "resumed", "finished"]
    for s, m in ((0, 10), (1, 9)):
        c = rec["claims"][str(s)]
        assert c["fqa_claim"]["position"] < m and c["first_failure"] is not None
        assert c["harm"]["position"] == m and c["harm"]["scored_as"] == "harm only"
        assert c["joint_claim"]["position"] == c["fqa_claim"]["position"]
        # only the ladder up to its first failure and the MMLU-claimed level were scored
        scored = sorted(p.parent.name for p in (tmp_path / "m" / "runs" / f"seed{s}").glob("*/result.json"))
        assert len(scored) == len(c["tested"]) + 1
    with pytest.raises(SystemExit):
        _engine(tmp_path, Toy(), rows).run()


def test_the_analysis_re_derives_the_claims_from_the_stored_outcomes(tmp_path):
    rows = [{"qid": f"q{i:04d}", "question": "x", "answers": ["a"]} for i in range(400)]
    rec = _engine(tmp_path, Toy(), rows).run()
    cfg = {"study3": {"rule": {"alpha": 0.05, "tolerance": 0.03, "harm_limit": 0.02},
                      "secondaries": {"limit2": 0.02, "half_draws": 5, "half_seed": 1}}}
    halves = s3.half_draws(400, 5, 1)
    assert all(len(h) == 200 for h in halves) and not (halves[0] == halves[1]).all()
    A = s3.analyze_model(cfg, tmp_path / "m", "toy", _frozen(), {0: 10, 1: 9}, None, halves)
    for s in ("0", "1"):
        r = A["runs"][s]
        assert r["fqa_claim"] == rec["claims"][s]["fqa_claim"]
        assert r["harm"]["shown"] == rec["claims"][s]["harm"]["shown"] and r["harm"]["scored_as"] == "harm only"
        assert r["S2_limit2"]["position"] <= r["fqa_claim"]["position"] and not r["S2_limit2"]["censored"]
        assert r["S1_exact_v2"] is None and len(r["S5_halves"]) == 5
        assert [d["role"] for d in r["levels"]][-1] == "harm only"


def test_analyze_and_render_run_end_to_end_on_the_toy(tmp_path, monkeypatch):
    rows = [{"qid": f"q{i:04d}", "question": "x", "answers": ["a"]} for i in range(400)]
    _engine(tmp_path, Toy(), rows).run()
    monkeypatch.setattr(s3, "freeze_list", lambda cfg: {})
    monkeypatch.setattr(s3, "frozen_runs", lambda cfg, fl, key: (_frozen(), {0: 10, 1: 9}))
    monkeypatch.setattr(s3, "dryrun_root", lambda cfg: tmp_path)
    monkeypatch.setattr(s3, "zcrit_value", lambda cfg, n: -1.65)
    cfg = {"study3": {"rule": {"alpha": 0.05, "tolerance": 0.03, "harm_limit": 0.02},
                      "secondaries": {"limit2": 0.02, "half_draws": 4, "half_seed": 1},
                      "hypotheses": {"f2_runs": 6, "f2_models": 3}, "mmlu_claims": {"m": {"0": "s32.5", "1": "s30.0"}}}}
    p = s3.analyze(cfg, dry=True)
    A = json.loads(Path(p).read_text())
    assert A["dry_run"] and not A["complete"] and A["hypotheses"]["F1"]["supported"] is None
    assert A["hypotheses"]["F1"]["runs_below"] == 2 and set(A["holm"]["tests"]) == {"m/seed0", "m/seed1"}
    assert all(r["S1_exact_v2"] is not None for r in A["models"]["m"]["runs"].values())
    md = (Path(p).parent / "analysis.md").read_text(encoding="utf-8")
    assert "| m/seed0 |" in md and "Secondaries" in md


def test_the_engine_refuses_a_mask_that_differs_from_its_frozen_hash(tmp_path):
    toy = Toy()
    toy.prune = lambda seed, level: {"mask_hash": "other"}
    with pytest.raises(SystemExit):
        _engine(tmp_path, toy, [{"qid": "q0001", "question": "x", "answers": ["a"]}]).run()
    assert not (tmp_path / "m" / "invocations.jsonl").exists()     # no row was read
