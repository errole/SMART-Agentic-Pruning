"""Part A follow-up with the Gemini controller (docs/fourway_gemini_plan.md): CPU tests."""
import json
import os
from pathlib import Path

import pytest

from capprune import fourway_gemini as fg
from capprune import fourway_matched as fm
from capprune.config import load_config, run_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "fourway_gemini.yaml"


def test_only_the_controller_differs_from_part_a_and_it_is_the_pilots():
    g = load_config(str(CONFIG))
    pilot = load_config(str(REPO / "configs" / "live_gate.yaml"))
    part_a = load_config(str(REPO / "configs" / "proposal_compare.yaml"))
    for m in ("llm_ppl", "llm_cap"):
        a, p, b = run_config(g, m, 0.2, 0), run_config(pilot, m, 0.1, 0), run_config(part_a, m, 0.2, 0)
        assert a["controller"] == p["controller"]
        assert a["controller"]["model"] == "gemini-3-flash-preview"
        assert a["controller"]["endpoints"][0]["api_key_env"] == "GEMINI_API_KEY"  # a variable name, never a value
        assert a["controller"]["endpoints"][0]["send_seed"] is False
        for sec in ("search", "gate", "final_eval", "pruning", "testing", "model", "data", "profiling"):
            assert a.get(sec) == b.get(sec), sec
    assert g["matrix"] == {"methods": ["llm_ppl", "llm_cap"], "targets": [0.2], "seeds": [0, 1, 2]}
    assert g["experiment"]["runs_dir"].endswith("proposal-compare/gemini")
    assert g["fourway_matched"]["source_runs_dir"].endswith("proposal-compare/partA")
    assert g["fourway_gemini"]["cost_limit_usd"] == 10.0 and g["fourway_gemini"]["gpu_hours_budget"] == 3.0


def test_token_counts_and_price():
    # Gemini-style: the total includes thinking tokens that completion_tokens leaves out
    t = fg.tokens({"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1700})
    assert t == {"input": 1000, "output": 200, "thinking": 500, "total": 1700, "requests": 1}
    assert fg.price(t, {"input": 0.5, "output": 3.0}) == pytest.approx((1000 * 0.5 + 700 * 3.0) / 1e6)
    # OpenAI-style breakdown without a total
    t = fg.tokens({"prompt_tokens": 10, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 3}})
    assert t["thinking"] == 3 and t["total"] == 18
    # a JSON repair counts both requests
    t = fg.tokens({"first": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 20},
                   "repair": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}})
    assert t["input"] == 22 and t["total"] == 34 and t["requests"] == 2
    assert fg.tokens(None)["total"] == 0


def _w(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def test_cost_projects_from_the_check_and_sums_the_journals(tmp_path):
    cfg = load_config(str(CONFIG))
    cfg["experiment"]["runs_dir"] = str(tmp_path / "gemini")
    cfg["fourway_gemini"]["out_dir"] = str(tmp_path / "gemini")
    _w(tmp_path / "gemini" / "controller-check" / "controller-check-1.json",
       {"ok": True, "model": "gemini-3-flash-preview", "served_model": "gemini-3-flash-preview",
        "usage": {"prompt_tokens": 4000, "completion_tokens": 300, "total_tokens": 2000 + 4000 + 300}})
    rd = tmp_path / "gemini" / "llm_ppl__t20__s0"
    rd.mkdir(parents=True)
    recs = [{"type": "iteration", "iteration": 1, "controller": {"source": "llm", "served_model": "m1", "replayed": False,
                                                                 "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 150}}},
            {"type": "iteration", "iteration": 2, "controller": {"source": "llm", "served_model": "m1", "replayed": True,
                                                                 "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 150}}}]
    (rd / "journal.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    R = json.loads(fg.cost(cfg).read_text(encoding="utf-8"))
    per_call = (4000 * 0.5 + 2300 * 3.0) / 1e6
    assert R["planned_calls"] == 60 and R["projection"]["all_planned_usd"] == pytest.approx(60 * per_call)
    assert R["projection"]["upper_usd"] == pytest.approx(60 * (4000 * 0.5 + 8192 * 3.0) / 1e6)
    assert R["projection"]["within_limit"] is True
    assert R["runs"]["llm_ppl__s0"]["calls"] == 1 and R["served_models"] == ["m1"]  # the replay is not counted
    assert R["spent"]["tokens"]["requests"] == 2


def test_the_two_advantage_criteria():
    matched = {"arms": {"llm_ppl": {"per_seed": [{"seed": 0, "nearest": {"diff": -1.0}}, {"seed": 1, "nearest": {"diff": 0.0}},
                                                 {"seed": 2, "nearest": {"diff": -0.5}}]},
                        "llm_cap": {"per_seed": [{"seed": 0, "nearest": {"diff": -1.0}}, {"seed": 1, "nearest": {"diff": 2.0}},
                                                 {"seed": 2, "nearest": {"diff": 0.1}}]}}}
    run = lambda rho, w: {"audited": True, "achieved_sparsity": rho, "worst_loss": w}  # noqa: E731
    b = {0: run(0.05, 4.0), 1: run(0.05, 6.0), 2: run(0.02, 3.0)}
    c = {0: run(0.04, 5.0), 1: run(0.04, 5.0), 2: run(0.04, 5.0)}
    R = fg.criteria(matched, b, c, [0, 1, 2])
    assert R["matched"]["llm_ppl"]["seeds_lower"] == [0, 2] and R["matched"]["llm_ppl"]["holds"]  # a tie is not lower
    assert R["matched"]["llm_cap"]["seeds_lower"] == [0] and not R["matched"]["llm_cap"]["holds"]
    assert R["gate_vs_c"]["seeds_meeting"] == [0] and not R["gate_vs_c"]["holds"]
    assert R["either_holds"] is True
    c[2] = run(0.01, 3.0)  # seed 2: B sparser at an equal loss -> meets
    assert fg.criteria(matched, b, c, [0, 1, 2])["gate_vs_c"]["holds"]


def _run(root: Path, name: str, chain, final_sid: str, rho: float) -> None:
    rd = root / name
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "journal.jsonl").write_text("\n".join(json.dumps({"type": "iteration", "iteration": it, "trial_id": sid,
                                                            "rho_after": r, "gate_decision": "accept"})
                                                for it, sid, r in chain) + "\n", encoding="utf-8")
    _w(rd / "final" / "summary.json", {"achieved_sparsity": rho})
    (rd / "ckpt").mkdir(exist_ok=True)
    (rd / "ckpt" / "LATEST").write_text("ckpt-000001.json", encoding="utf-8")
    _w(rd / "ckpt" / "ckpt-000001.json", {"payload": {"state_id": final_sid}})
    (rd / "masks").mkdir(exist_ok=True)
    for _, sid, _ in chain:
        (rd / "masks" / f"{sid}.sha256").write_text(f"sha-{sid}", encoding="utf-8")


def test_matched_selection_reads_arm_e_and_the_gemini_arms_from_their_own_folders(tmp_path):
    cfg = load_config(str(CONFIG))
    cfg["experiment"]["runs_dir"] = str(tmp_path / "gemini")
    M = cfg["fourway_matched"]
    M.update(out_dir=str(tmp_path / "gemini" / "matched"), source_runs_dir=str(tmp_path / "partA"),
             arms_runs_dir=str(tmp_path / "gemini"), seeds=[0])
    _run(tmp_path / "partA", "greedy_ppl__t20__s0", [(1, "e1", 0.01), (2, "e2", 0.05), (3, "e3", 0.10)], "e3", 0.10)
    _run(tmp_path / "gemini", "llm_ppl__t20__s0", [(1, "a1", 0.06)], "a1", 0.06)
    _run(tmp_path / "gemini", "llm_cap__t20__s0", [(1, "b1", 0.09)], "b1", 0.09)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    sel = json.loads(fm.select(cfg).read_text(encoding="utf-8"))
    after = sorted(str(p) for p in tmp_path.rglob("*"))
    assert [p for p in after if p not in before] == [str(tmp_path / "gemini" / "matched"),
                                                     str(tmp_path / "gemini" / "matched" / "selection.json")]
    arms = sel["seeds"][0]["arms"]
    assert arms["llm_ppl"]["nearest"] == "E_s0_it02" and arms["llm_cap"]["nearest"] == "E_s0_it03"
    assert sel["states"]["E_s0_it02"]["mask"].startswith(str(tmp_path / "partA"))
    assert sel["source_runs_dir"] == str(tmp_path / "partA") and sel["arms_runs_dir"] == str(tmp_path / "gemini")


def test_the_cli_command_runs_cost(tmp_path, monkeypatch):
    from capprune.cli import main

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))  # restored after the test
    assert main(["fourway-gemini", "cost", "--config", str(CONFIG),
                 "--set", f"experiment.runs_dir={(tmp_path / 'g').as_posix()}",
                 "--set", f"fourway_gemini.out_dir={(tmp_path / 'g').as_posix()}"]) == 0
    R = json.loads((tmp_path / "g" / "cost.json").read_text(encoding="utf-8"))
    assert R["planned_calls"] == 60 and "projection" not in R and R["spent"]["usd"] == 0
