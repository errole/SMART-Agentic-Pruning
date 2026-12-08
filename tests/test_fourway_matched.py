"""Matched-sparsity follow-up to Part A (docs/fourway_matched_plan.md): CPU tests of selection and analysis."""
import json
from pathlib import Path

import pytest

from capprune import fourway_matched as fm
from capprune import proposal_compare as pc
from capprune.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "fourway_matched.yaml"


def test_the_config_matches_arms_a_and_b_against_arm_e():
    cfg = load_config(str(CONFIG))
    M = cfg["fourway_matched"]
    assert M["source_arm"] == "greedy_ppl" and M["matched_arms"] == ["llm_ppl", "llm_cap"] and M["seeds"] == [0, 1, 2]
    kind = lambda m: (cfg["methods"][m]["overrides"]["controller"]["kind"], cfg["methods"][m]["overrides"]["gate"]["kind"])  # noqa: E731
    assert kind("greedy_ppl") == ("heuristic", "ppl") and kind("llm_ppl") == ("llm", "ppl") and kind("llm_cap") == ("llm", "capability")
    # the Part A runs directory and the final audit's settings are inherited unchanged
    base = load_config(str(REPO / "configs" / "proposal_compare.yaml"))
    assert cfg["experiment"]["runs_dir"] == base["experiment"]["runs_dir"] and cfg["final_eval"] == base["final_eval"]
    assert M["gpu_hours_budget"] == 1.0


def test_match_takes_the_nearest_state_and_the_brackets():
    chain = [{"iteration": i + 1, "state_id": f"id{i + 1}", "rho": r} for i, r in enumerate([0.125, 0.25, 0.5])]
    m = fm.match(chain, 0.0625)
    assert m["nearest"]["iteration"] == 1 and m["lower"] is None and m["upper"]["iteration"] == 1
    m = fm.match(chain, 0.375)  # exact tie between 0.25 and 0.5: the earlier iteration
    assert m["nearest"]["iteration"] == 2 and m["lower"]["iteration"] == 2 and m["upper"]["iteration"] == 3
    m = fm.match(chain, 0.25)
    assert m["nearest"]["iteration"] == m["lower"]["iteration"] == m["upper"]["iteration"] == 2
    m = fm.match(chain, 0.9)
    assert m["nearest"]["iteration"] == 3 and m["upper"] is None
    with pytest.raises(ValueError):
        fm.match([], 0.1)


def _w(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def _run(root: Path, name: str, chain: list[tuple[int, str, float, str]], final_sid: str, rho: float) -> None:
    rd = root / name
    lines = [json.dumps({"type": "start", "attempt": 1})]
    for it, sid, r, dec in chain:
        lines.append(json.dumps({"type": "iteration", "iteration": it, "trial_id": sid, "rho_after": r, "gate_decision": dec}))
    (rd).mkdir(parents=True, exist_ok=True)
    (rd / "journal.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _w(rd / "final" / "summary.json", {"achieved_sparsity": rho})
    (rd / "ckpt").mkdir(parents=True, exist_ok=True)
    (rd / "ckpt" / "LATEST").write_text("ckpt-000005.json", encoding="utf-8")
    _w(rd / "ckpt" / "ckpt-000005.json", {"payload": {"state_id": final_sid}})
    for _, sid, _, dec in chain:
        if dec == "accept":
            (rd / "masks").mkdir(parents=True, exist_ok=True)
            (rd / "masks" / f"{sid}.safetensors").write_bytes(sid.encode())
            (rd / "masks" / f"{sid}.sha256").write_text(f"sha-{sid}\n", encoding="utf-8")


def _cfg(tmp_path: Path) -> dict:
    cfg = load_config(str(CONFIG))
    cfg["experiment"]["runs_dir"] = str(tmp_path / "partA")
    cfg["fourway_matched"].update(out_dir=str(tmp_path / "matched"), seeds=[0])
    cfg["fourway_matched"]["bootstrap"]["resamples"] = 200
    return cfg


def _fake_part_a(root: Path) -> None:
    # E accepts 0.01, 0.02 (a rejected step and a resumed duplicate in between), 0.04; A ends at 0.035, B at 0.005
    _run(root, "greedy_ppl__t20__s0", [(1, "e1", 0.01, "accept"), (2, "x", 0.01, "reject"), (3, "e3", 0.02, "accept"),
                                       (3, "e3", 0.02, "accept"), (4, "e4", 0.04, "accept")], "e4", 0.0400004)  # the journal rounds to 6 decimals
    _run(root, "llm_ppl__t20__s0", [(1, "a1", 0.035, "accept")], "a1", 0.035)
    _run(root, "llm_cap__t20__s0", [(1, "b1", 0.005, "accept")], "b1", 0.005)


def test_accepted_chain_keeps_the_last_record_of_each_iteration_and_skips_rejections(tmp_path):
    _fake_part_a(tmp_path / "partA")
    ch = fm.accepted_chain(tmp_path / "partA" / "greedy_ppl__t20__s0")
    assert [(a["iteration"], a["state_id"], a["rho"]) for a in ch] == [(1, "e1", 0.01), (3, "e3", 0.02), (4, "e4", 0.04)]


def test_select_writes_the_matches_primary_first_and_reads_only(tmp_path):
    _fake_part_a(tmp_path / "partA")
    before = sorted(str(p) for p in (tmp_path / "partA").rglob("*"))
    sel = json.loads(fm.select(_cfg(tmp_path)).read_text(encoding="utf-8"))
    assert sorted(str(p) for p in (tmp_path / "partA").rglob("*")) == before  # nothing written in the run folders
    a, b = sel["seeds"][0]["arms"]["llm_ppl"], sel["seeds"][0]["arms"]["llm_cap"]
    assert (a["nearest"], a["lower"], a["upper"]) == ("E_s0_it04", "E_s0_it03", "E_s0_it04")
    assert (b["nearest"], b["lower"], b["upper"]) == ("E_s0_it01", "dense", "E_s0_it01")
    assert sel["score_order"] == ["E_s0_it01", "E_s0_it04", "E_s0_it03"]
    st = sel["states"]["E_s0_it03"]
    assert st["primary"] is False and st["roles"] == ["llm_ppl:lower"] and st["mask_sha256_recorded"] == "sha-e3"


def test_the_cli_command_runs_select(tmp_path, monkeypatch):
    import os

    from capprune.cli import main

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))  # restored after the test
    _fake_part_a(tmp_path / "partA")
    assert main(["fourway-matched", "select", "--config", str(CONFIG),
                 "--set", f"experiment.runs_dir={(tmp_path / 'partA').as_posix()}",
                 "--set", f"fourway_matched.out_dir={(tmp_path / 'matched').as_posix()}",
                 "--set", "fourway_matched.seeds=[0]"]) == 0
    sel = json.loads((tmp_path / "matched" / "selection.json").read_text(encoding="utf-8"))
    assert sel["score_order"] == ["E_s0_it01", "E_s0_it04", "E_s0_it03"]


def test_select_refuses_a_journal_that_does_not_end_at_the_final_state(tmp_path):
    _fake_part_a(tmp_path / "partA")
    _w(tmp_path / "partA" / "greedy_ppl__t20__s0" / "ckpt" / "ckpt-000005.json", {"payload": {"state_id": "other"}})
    with pytest.raises(RuntimeError):
        fm.select(_cfg(tmp_path))


def test_analyze_differences_against_the_matched_and_bracketing_states(tmp_path):
    _fake_part_a(tmp_path / "partA")
    cfg = _cfg(tmp_path)
    fm.select(cfg)
    rows = [{"qid": f"q{i}", "category": "STEM" if i < 50 else "Other"} for i in range(100)]
    dense = {f"q{i}": True for i in range(100)}
    root = tmp_path / "partA"
    _w(root / "dense" / "final" / "mmlu.json", {"per_question": dense})
    _w(root / "llm_ppl__t20__s0" / "final" / "mmlu.json", {"per_question": {f"q{i}": i >= 3 for i in range(100)}})  # STEM 6
    _w(root / "llm_cap__t20__s0" / "final" / "mmlu.json", {"per_question": {f"q{i}": i >= 1 for i in range(100)}})  # STEM 2
    sd = tmp_path / "matched" / "scores"
    _w(sd / "_check.json", {"dense_items": 10, "dense_agree": 10, "arm_run": "llm_ppl__t20__s0", "arm_items": 100,
                            "arm_agree": 100, "seconds": 1.0})
    _w(sd / "E_s0_it04.json", {"per_question": {f"q{i}": not (50 <= i < 55) for i in range(100)}, "seconds": 1.0})  # Other 10
    _w(sd / "E_s0_it01.json", {"per_question": {f"q{i}": i != 60 for i in range(100)}, "seconds": 1.0})  # Other 2
    _w(sd / "E_s0_it03.json", {"skipped": "budget", "seconds": 0.0})
    R = json.loads(fm.analyze(cfg, rows=rows).read_text(encoding="utf-8"))
    pa = R["arms"]["llm_ppl"]["per_seed"][0]
    assert pa["arm"]["worst_loss"] == pytest.approx(6.0) and pa["nearest"]["worst_loss"] == pytest.approx(10.0)
    assert pa["nearest"]["diff"] == pytest.approx(-4.0) and pa["nearest"]["rho_gap"] == pytest.approx(-0.005)
    assert pa["nearest"]["item_bootstrap_95"]["lo"] <= -4.0 <= pa["nearest"]["item_bootstrap_95"]["hi"]
    assert pa["lower"] == {"name": "E_s0_it03", "rho": 0.02, "missing": "budget"}
    pb = R["arms"]["llm_cap"]["per_seed"][0]
    assert pb["nearest"]["diff"] == pytest.approx(0.0) and pb["lower"]["name"] == "dense"
    assert pb["lower"]["diff"] == pytest.approx(2.0) and pb["lower"]["worst_loss"] == 0.0
    assert R["arms"]["llm_ppl"]["over_seeds"]["nearest"]["mean"] == pytest.approx(-4.0)
    assert R["reproduced"] is True and (tmp_path / "matched" / "analysis.md").exists()
    # the same numbers as Part A's own definitions
    assert pc.worst(pc.category_losses(rows, dense, {f"q{i}": i >= 3 for i in range(100)})) == ("STEM", pytest.approx(6.0))
