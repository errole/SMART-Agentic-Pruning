"""Part A follow-up with the base paper's controller (``capprune fourway-gemini cost|analyze``).  EXPLORATORY.

Arms A (``llm_ppl``) and B (``llm_cap``) of Part A, re-run with the Gemini controller of ``live_gate.yaml``; every
other setting is Part A's.  See docs/fourway_gemini_plan.md.

cost     Token use and cost of the Gemini calls: the controller-check call(s) and every non-replayed call in the runs'
         journals, priced at ``fourway_gemini.prices_usd_per_million``; plus the projection for all planned calls
         from the controller-check call.  CPU.
analyze  Part A's per-run table for the two Gemini arms (dense = Part A's audit), the matched-sparsity comparison
         against arm E (``fourway-matched`` with this config), and the two advantage criteria fixed in the plan:
         (1) per arm, a lower largest-category loss than E's nearest checkpoint in at least two of three seeds
             (point estimates; a tie is not lower);
         (2) B-Gemini against arm C of Part A, per seed: more MLP sparsity and a largest loss no higher, in at least
             two of three seeds.
         CPU.  Description only otherwise.

The API key is read by the controller from the environment variable the config names; nothing here reads or
writes it.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .config import resolve_path, run_id, runs_dir
from .proposal_compare import _meta, dense_record, final_rows, run_record
from .utils.io import atomic_write_json, atomic_write_text, read_json

NAMES = {"llm_ppl": "A-Gemini", "llm_cap": "B-Gemini"}


def _G(cfg: dict) -> dict:
    return cfg["fourway_gemini"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _G(cfg)["out_dir"])


def part_a_cfg(cfg: dict) -> dict:
    """The same config, pointed at Part A's runs directory (for dense and arms C and E)."""
    c = copy.deepcopy(cfg)
    c["experiment"]["runs_dir"] = _G(cfg)["part_a_runs_dir"]
    return c


# ============================================================================ tokens and cost
def tokens(usage: dict | None) -> dict:
    """Input, visible output, thinking and total tokens of one call's usage record, as the server returned it.
    A JSON-repair re-ask ({"first": ..., "repair": ...}) counts both requests.  Thinking = total - input - output when
    the server reports a total (Gemini's OpenAI-compatible endpoint counts thoughts there), else the reported
    ``completion_tokens_details.reasoning_tokens``."""
    u = usage or {}
    if "first" in u or "repair" in u:
        parts = [tokens(u.get("first")), tokens(u.get("repair"))]
        return {k: sum(p[k] for p in parts) for k in parts[0]} | {"requests": 2}
    pin = int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0)
    pout = int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0)
    total = u.get("total_tokens")
    if total is not None:
        think = max(0, int(total) - pin - pout)
    else:
        think = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        total = pin + pout + think
    return {"input": pin, "output": pout, "thinking": think, "total": int(total), "requests": 1}


def price(t: dict, prices: dict) -> float:
    """US dollars: input at the input rate; everything else the server counted (output and thinking) at the output
    rate, as Google bills thinking tokens."""
    return (t["input"] * float(prices["input"]) + (t["total"] - t["input"]) * float(prices["output"])) / 1e6


def _sum(ts: list[dict]) -> dict:
    keys = ("input", "output", "thinking", "total", "requests")
    return {k: sum(t.get(k, 0) for t in ts) for k in keys}


def journal_calls(rd: Path) -> list[dict]:
    """Every controller call recorded in a run's journal (last record per iteration; replays excluded)."""
    last: dict[int, dict] = {}
    p = rd / "journal.jsonl"
    if not p.exists():
        return []
    for line in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("type") == "iteration":
            last[int(r["iteration"])] = r
    out = []
    for k in sorted(last):
        c = last[k].get("controller") or {}
        if c.get("source") == "llm" and not c.get("replayed"):
            out.append({"iteration": k, "served_model": c.get("served_model"), "model": c.get("model"),
                        "tokens": tokens(c.get("usage"))})
    return out


def cost(cfg: dict) -> Path:
    G = _G(cfg)
    prices = G["prices_usd_per_million"]
    od = out_dir(cfg)
    checks = []
    for p in sorted((od / "controller-check").glob("controller-check-*.json")):
        j = read_json(p)
        if j.get("usage") is not None:
            t = tokens(j["usage"])
            checks.append({"file": p.name, "ok": j.get("ok"), "model_requested": j.get("model"),
                           "served_model": j.get("served_model"), "usage_as_returned": j["usage"], "tokens": t,
                           "usd": price(t, prices)})
    seeds, arms = [int(s) for s in cfg["matrix"]["seeds"]], list(G["arms"])
    max_it = int(cfg["search"]["max_iterations"])
    planned = len(seeds) * len(arms) * max_it
    runs, calls = {}, []
    for m in arms:
        for s in seeds:
            cs = journal_calls(runs_dir(cfg) / run_id(m, float(cfg["matrix"]["targets"][0]), s))
            runs[f"{m}__s{s}"] = {"calls": len(cs), "tokens": _sum([c["tokens"] for c in cs]),
                                  "served_models": sorted({str(c["served_model"]) for c in cs})}
            calls += cs
    spent = _sum([c["tokens"] for c in calls] + [c["tokens"] for c in checks])
    R = {"meta": _meta(), "prices_usd_per_million": prices, "planned_calls": planned, "checks": checks,
         "runs": runs, "served_models": sorted({str(c["served_model"]) for c in calls}),
         "spent": {"tokens": spent, "usd": price(spent, prices)}}
    if checks:
        c0 = checks[-1]["tokens"]
        mx = int(cfg["controller"]["max_tokens"])
        worst = {"input": c0["input"], "output": mx, "thinking": 0, "total": c0["input"] + mx, "requests": 1}
        R["projection"] = {"basis": checks[-1]["file"], "per_call_usd": price(c0, prices),
                           "all_planned_usd": planned * price(c0, prices),
                           "upper_usd": planned * price(worst, prices),
                           "upper_basis": f"every call at the input of the check and the full max_tokens ({mx}) of output"}
        R["projection"]["within_limit"] = R["projection"]["all_planned_usd"] <= float(G["cost_limit_usd"])
    atomic_write_json(od / "cost.json", R)
    return od / "cost.json"


# ============================================================================ analysis
def criteria(matched: dict, b_runs: dict[int, dict], c_runs: dict[int, dict], seeds: list[int]) -> dict:
    """The two advantage criteria fixed in the plan (point estimates, per seed)."""
    out: dict = {"matched": {}}
    for arm, A in matched["arms"].items():
        per = {int(p["seed"]): (p.get("nearest") or {}).get("diff") for p in A["per_seed"]}
        lower = [s for s in seeds if per.get(s) is not None and per[s] < 0]
        out["matched"][arm] = {"diff_by_seed": per, "seeds_lower": lower, "holds": len(lower) >= 2}
    gate = {}
    for s in seeds:
        b, c = b_runs.get(s), c_runs.get(s)
        if not (b and c and b.get("audited") and c.get("audited")):
            gate[s] = None
            continue
        gate[s] = {"b_sparsity": b["achieved_sparsity"], "c_sparsity": c["achieved_sparsity"],
                   "b_worst": b["worst_loss"], "c_worst": c["worst_loss"],
                   "more_sparsity": b["achieved_sparsity"] > c["achieved_sparsity"],
                   "no_higher_loss": b["worst_loss"] <= c["worst_loss"]}
        gate[s]["both"] = gate[s]["more_sparsity"] and gate[s]["no_higher_loss"]
    ok = [s for s in seeds if gate.get(s) and gate[s]["both"]]
    out["gate_vs_c"] = {"by_seed": gate, "seeds_meeting": ok, "holds": len(ok) >= 2}
    out["either_holds"] = out["gate_vs_c"]["holds"] or any(v["holds"] for v in out["matched"].values())
    return out


def analyze(cfg: dict, rows: list[dict] | None = None) -> Path:
    from .fourway_matched import out_dir as matched_dir

    G = _G(cfg)
    od = out_dir(cfg)
    cfa = part_a_cfg(cfg)
    rows = rows if rows is not None else final_rows(cfg)
    dense = dense_record(cfa)
    seeds = [int(s) for s in cfg["matrix"]["seeds"]]
    runs = {(m, s): run_record(cfg, m, s, rows, dense) for m in G["arms"] for s in seeds}
    part_a = {(m, s): run_record(cfa, m, s, rows, dense) for m in ("llm_ppl", "llm_cap", G["heuristic_gate_arm"])
              for s in seeds}
    matched = read_json(matched_dir(cfg) / "analysis.json")
    crit = criteria(matched, {s: runs[("llm_cap", s)] for s in seeds},
                    {s: part_a[(G["heuristic_gate_arm"], s)] for s in seeds}, seeds)
    gpu_runs = sum(r.get("wall_seconds") or 0 for r in runs.values()) / 3600
    sr = matched_dir(cfg) / "score_record.json"
    gpu_matched = (read_json(sr)["gpu_seconds"] / 3600) if sr.exists() else 0.0
    cst = read_json(od / "cost.json") if (od / "cost.json").exists() else None
    strip = lambda r: {k: v for k, v in r.items() if k != "_pq"}  # noqa: E731
    R = {"label": G["label"], "meta": _meta(), "arms": G["arms"], "seeds": seeds,
         "dense": {k: v for k, v in (dense or {}).items() if k != "per_question"},
         "runs": [strip(r) for r in runs.values()], "part_a": [strip(r) for r in part_a.values()],
         "matched": matched, "criteria": crit, "cost": cst,
         "gpu_hours": {"runs_card0": gpu_runs, "matched_scoring_card0": gpu_matched, "total": gpu_runs + gpu_matched,
                       "budget": float(G["gpu_hours_budget"])}}
    atomic_write_json(od / "analysis.json", R)
    atomic_write_text(od / "analysis.md", render(R))
    return od / "analysis.json"


def _f(x, fmt="{:+.2f}") -> str:
    return "n/a" if x is None else fmt.format(x)


def render(R: dict) -> str:
    L = ["# Part A follow-up: the Gemini controller", "", f"**{R['label']}.**", "",
         "| arm | seed | MLP sparsity | largest loss (category) | MMLU loss | FreebaseQA | WikiText-2 | GPU s | questions | "
         "accept / reject / inconcl. | stop reason |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["runs"]:
        if not r.get("audited"):
            L.append(f"| {r['method']} | {r['seed']} | not audited ({r['attempts_recorded']} attempts) | | | | | | | | |")
            continue
        d = r["decisions"]
        L.append(f"| {NAMES.get(r['method'], r['method'])} | {r['seed']} | {100 * r['achieved_sparsity']:.2f} % | "
                 f"{_f(r['worst_loss'])} ({r['worst_category']}) | {_f(r['mmlu_loss'])} | {_f(r['fqa_em'], '{:.4f}')} | "
                 f"{_f(r['wikitext_ppl'], '{:.2f}')} | {_f(r['gpu_seconds'], '{:.0f}')} | {r['questions']:,} | "
                 f"{d['accept']} / {d['reject']} / {d['inconclusive']} | {r['stop_reason']} |")
    c = R["criteria"]
    L += ["", "## Advantage criteria (fixed in the plan)", ""]
    for arm, v in c["matched"].items():
        L.append(f"* {NAMES.get(arm, arm)} at matched sparsity: lower largest loss than E in seeds {v['seeds_lower']} "
                 f"-> {'HOLDS' if v['holds'] else 'does not hold'}")
    g = c["gate_vs_c"]
    L.append(f"* B-Gemini against arm C (more sparsity, no higher largest loss): seeds {g['seeds_meeting']} -> "
             f"{'HOLDS' if g['holds'] else 'does not hold'}")
    gh = R["gpu_hours"]
    L += ["", f"GPU hours: runs {gh['runs_card0']:.2f}, matched scoring {gh['matched_scoring_card0']:.2f}, "
              f"total {gh['total']:.2f} of {gh['budget']:.0f}."]
    if R.get("cost"):
        L.append(f"Gemini cost so far: ${R['cost']['spent']['usd']:.4f}; models that answered: {R['cost']['served_models']}.")
    return "\n".join(L) + "\n"
