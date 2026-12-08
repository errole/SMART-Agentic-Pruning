"""Results index and verified backups of the runs root (``capprune results-index`` / ``capprune backup``).

results-index  One table of every registered experiment (configs/results_registry.yaml): its configs with SHA-256,
               the git commit and whether the working tree was clean, code hashes recorded at registration and the
               files that changed since, report paths, the per-run science hashes and environments, and headline
               numbers read from the experiment's own JSON outputs (never re-computed).  Also lists the checkpoint
               archive, the test records and the backups.
backup         Zips the runs root (every file, including caches and logs), writes a per-file SHA-256 manifest, copies
               the zip to every destination and re-verifies each copy (SHA-256 of the copy + zip integrity test).
               Nothing in the runs root is modified except the backups ledger (<root>/_archive/backups.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import yaml

from .utils.io import atomic_write_json, atomic_write_text, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("results")
REPO = Path(__file__).resolve().parents[1]


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        env.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:  # noqa: BLE001
        pass
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    return env


def _opt(p: Path):
    try:
        return read_json(p) if p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def _pts(x):
    return "n/a" if x is None else f"{100 * x:+.2f}"


# ============================================================================ headline extractors
def _search_runs(root: Path, folder: str) -> list[str]:
    base = root / folder
    dense = _opt(base / "dense" / "final" / "summary.json")
    out = []
    for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_") and p.name != "dense"):
        s = _opt(d / "final" / "summary.json")
        if s is None:
            out.append(f"{d.name}: no final summary (run unfinished)")
            continue
        line = f"{d.name}: MLP/eligible sparsity {100 * s['achieved_sparsity']:.2f} %, stop {s.get('stop_reason')}"
        if dense and s.get("mmlu") and dense.get("mmlu"):
            dl = {c: dense["mmlu"]["by_category"][c]["acc"] - v["acc"] for c, v in s["mmlu"]["by_category"].items()}
            w = max(dl, key=dl.get)
            line += (f"; held-out MMLU (5-shot) worst category {w} {_pts(dl[w])} pts, overall "
                     f"{_pts(dense['mmlu']['overall'] - s['mmlu']['overall'])} pts")
        out.append(line)
    return out


def _ranked_run(root: Path, folder: str) -> list[str]:
    A = root / folder / "_analysis"
    fr, mat, aud = _opt(A / "frozen" / "frozen.json"), _opt(A / "audit_materialized" / "audit_materialized.json"), _opt(A / "audit" / "audit.json")
    out = []
    if fr:
        out.append(f"frozen `{fr['state_id']}`: {fr['accepts']} accepts / {fr['attempts']} proposals, {fr['questions']:,} paired "
                   f"gate questions, stop {fr['stop_reason']}, MLP sparsity {100 * fr['mlp_sparsity']:.2f} %")
    if mat:
        sz = mat["size"]
        out.append(f"materialised: {sz['parameters_removed']:,} params removed ({100 * sz['fraction_of_total_parameters_removed']:.2f} %)")
        for s in mat["sets"].values():
            st = s["stats"]["materialized"]
            c = st["conclusion"]
            cats = [k for k in st if k not in ("overall", "conclusion")]
            mx = max(cats, key=lambda k: st[k]["ub_simultaneous"])
            out.append(f"{s['name']} ({s['label']}): worst {c['worst_category']} {_pts(c['worst_loss'])}, largest simultaneous UB "
                       f"{mx} {_pts(st[mx]['ub_simultaneous'])} -> {c['verdict']}")
    elif aud:
        for s in aud["sets"].values():
            c = s["stats"]["conclusion"]
            out.append(f"{s['name']} ({s['label']}, masked): worst {c['worst_category']} {_pts(c['worst_loss'])} -> {c['verdict']}")
    return out


def _boundary(root: Path, folder: str) -> list[str]:
    B, cal = _opt(root / folder / "boundary.json"), _opt(root / folder / "calibration.json")
    out = []
    for s in (B or {}).get("states", []):
        out.append(f"{s['name']}: {100 * s['size']['fraction_of_total_parameters_removed']:.2f} % params, largest UB "
                   + ", ".join(f"{v['name']} {_pts(v['max_ub'])}" for v in s["sets"].values()) + f", meets audit: {s['meets_audit']}")
    if cal:
        out.append(f"margin calibration: chosen {cal['chosen_margin_pts']} pts (conclusive: {cal['conclusive']})")
    return out


def _compare(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "comparison.json")
    out = []
    for k, a in (S or {}).get("arms", {}).items():
        m = a.get("materialized") or {}
        sz = m.get("size") or {}
        verdicts = "; ".join(f"{s['name']}: {s['stats']['materialized']['conclusion']['verdict']}" for s in (m.get("sets") or {}).values())
        out.append(f"{k} ({a['label']}): {100 * sz.get('fraction_of_total_parameters_removed', 0):.2f} % params, "
                   f"{a['cost']['paired_questions']:,} paired questions, {a['cost']['search_s']:.0f} s search; {verdicts}")
    return out


def _ranker(root: Path, folder: str) -> list[str]:
    E = _opt(root / folder / "evaluation.json")
    if not E:
        return []
    import numpy as np

    test = [r for r in E["results"] if r["fold"].startswith("T")]
    sels = list(dict.fromkeys(r["selector"] for r in test))
    return [f"unseen trajectories, mean worst-category loss: " + ", ".join(
        f"{s} {_pts(float(np.mean([r['worst'] for r in test if r['selector'] == s])))}" for s in sels)]


def _fixed_state(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "summary.json")
    return [f"{c}: mean worst-category loss {_pts(v['mean_worst_loss'])}, accepts {v['accept']}/{v['valid']}"
            for c, v in (S or {}).get("summary", {}).items()]


def _gap(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "summary.json")
    return [f"{k}: overall {_pts(v['overall'])}, worst {v['worst']} {_pts(v[v['worst']])}" for k, v in (S or {}).get("table", {}).items()]


def _adaptive_replay(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "replay" / "summary.json")
    return [f"{p}: {v['questions']:,} questions, accept/reject/inconclusive {v['accept']}/{v['reject']}/{v['inconclusive']}, "
            f"false accepts {v['false_accept']}" for p, v in (S or {}).get("per_policy", {}).items()]


def _gate_design(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "design" / "summary.json")
    return [f"locked: {S['locked']}"] if S else []


def _population_regate(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "regate.json")
    out = []
    for name, R in (S or {}).get("runs", {}).items():
        fs = R.get("first_stop")
        if fs:
            frac = fs["params_removed_at_stop"] / (S.get("dense_parameters") or 1)
            out.append(f"run {name}: first population non-accept at attempt {fs['attempt']} ({fs['decision']}; live {fs['live_decision']}) "
                       f"-> stop with {100 * frac:.2f} % of parameters removed")
    return out


def _pool_signals(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "signals.json")
    out = []
    for t, d in (S or {}).get("comparison", {}).items():
        out.append(f"{t}: Spearman per-category / worst / overall: " + "; ".join(
            f"{s} {d[s]['per_category']['spearman']:+.2f}/{d[s]['worst']['spearman']:+.2f}/{d[s]['overall']['spearman']:+.2f}"
            for s in d))
    return out


def _screen_confirm(root: Path, folder: str) -> list[str]:
    out = []
    for name, label in (("confirmation_sizes.json", "v1 (Bonferroni)"), ("confirmation_sizes_v2.json", "amendment 1 (IUT + fixed sequence)")):
        S = _opt(root / folder / name)
        if S:
            n80 = {c: v["needed"]["1.0"]["n80_final"] for c, v in S["categories"].items()}
            out.append(f"{label}: confirmation items per category for 80 % power at a true loss of 1.0 pt (final-checkpoint q): "
                       + ", ".join(f"{c} {n:,}" for c, n in n80.items()) + f" (total {sum(n80.values()):,})")
    return out


def _matched_signals(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "analysis.json")
    if not S:
        return []
    out = [f"lead criterion (KL regret below net flip from n on): {S['lead_n'] or 'none in the grid'}"]
    for n in S["plan"]["sizes"]:
        r = S["summary"]["regret"][f"{n}|pooled"]
        out.append(f"n={n}/category pooled regret (pts): S0 {100 * r['S0']['mean']:.2f}, KL {100 * r['S2']['mean']:.2f}, "
                   f"S1c {100 * r['S1c']['mean']:.2f}, gradient rank 1 {100 * r['gradient rank 1']['mean']:.2f}, "
                   f"random {100 * r['random (expected)']['mean']:.2f}")
    return out


def _matched_signals_ordinary(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "comparison.json")
    if not S:
        return []
    r, lead = S["recommendation"], S["lead"]["gate accepted rank 1"]["by_n"]
    out = [f"recommendation (pre-registered rule, n = {r['n']}): {r['policy']}"]
    for n, b in lead.items():
        out.append(f"n={n}: where the gate accepted rank 1 ({b['kl_beats'] + b['kl_matches'] + b['kl_worse']} parents) KL "
                   f"beats/matches/worse {b['kl_beats']}/{b['kl_matches']}/{b['kl_worse']}, mean KL - rank 1 "
                   f"{100 * b['mean_diff']:+.2f} pts (sign p {b['p_two_sided']:.2f})")
    return out


def _kl_probe_smoke(root: Path, folder: str) -> list[str]:
    from .utils.checkpoint import CheckpointStore

    out = []
    for rd in sorted((root / folder).glob("*/journal.jsonl")):
        S = CheckpointStore(rd.parent).load_latest()[0]["search"]
        kp = S.get("kl_probe") or {}
        out.append(f"{rd.parent.name}: stop {S['stop_reason']}, {S['questions']:,} questions charged "
                   f"(KL probe {kp.get('paired_items_charged', 0):,}), probe picks {[c['rank'] for c in kp.get('choices', [])]}")
    return out


def _confirmatory(root: Path, folder: str) -> list[str]:
    out = []
    for rp in sorted((root / folder / "batches").glob("*/report.json")):
        S = _opt(rp)
        for r in (S or {}).get("runs", []):
            sf = (r.get("screened_final") or {}).get("params_removed", 0)
            sec = r.get("secondary")
            extra = (f"; S1 overshoot {sec['S1']['overshoot_parameters']:,}; S3 (5 pts) {sec['S3']['parameters_removed']:,}"
                     f" [{sec['label']}]") if sec else ""
            out.append(f"{S['model_key']} {S['batch']} {r['run_id']}: confirmed {r['confirmed_parameters_removed']:,} params "
                       f"({100 * r['confirmed_fraction_removed']:.2f} %), checkpoint {r['claim_position']}; screened final {sf:,}; "
                       f"stop {r['stop_reason']}{extra}")
    return out


def _confirmatory_study(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "study.json")
    if not S:
        return []
    out = []
    for M in S["models"]:
        P = M["primary"]
        out.append(f"{M['label']} {M['model_key']}: confirmed params removed, mean over seeds - "
                   + ", ".join(f"{a} {P[a]['mean']:,.0f}" for a in ("ppl_top1", "cap_top1", "cap_klprobe") if P[a]["mean"] is not None)
                   + f"; (b)-(a) same sign in every seed: {P['b_minus_a']['consistent_sign']}; (c)-(b): {P['c_minus_b']['consistent_sign']}")
        c1 = M["c1"]["tested_summary"]
        pt = lambda v: "n/a" if v is None else f"{100 * v:+.2f}"  # noqa: E731
        out.append(f"{M['label']} C1: mean worst-category gap {pt(c1['mean_worst_gap'])} points, 95 % CI "
                   f"[{pt(c1['ci95'][0])}, {pt(c1['ci95'][1])}]; C1 criterion {M['c1']['model_criterion_met']}; "
                   f"C4 criterion {M['c4']['model_criterion_met']}")
    p = S["c6"]["all"]["primary_KL_vs_rank2"]
    out.append(f"C6 KL vs rank 2: {p['better']} better / {p['worse']} worse / {p['ties']} ties of {p['rejections']}, p = {p['p_two_sided']:.3g}; "
               f"criterion met {S['c6']['criterion_met']}; C1 supported {S['c1_supported']}; C4 supported {S['c4_supported']}")
    return out


def _exploratory(root: Path, folder: str) -> list[str]:
    F = _opt(root / folder / "frontier.json")
    C = _opt(root / folder / "c1_mechanism.json")
    if not F:
        return []
    out = ["EXPLORATORY (post hoc on the scored confirmation outcomes)"]
    for M in F["models"]:
        dp = M["dense_parameters"]
        cells = []
        for t in ("0.02", "0.03", "0.05"):
            row = M["by_arm"]["cap_top1"][t]
            cells.append(f"{round(100 * float(t))} pts: " + ", ".join(
                f"n={n} {100 * row[n]['median'] / dp:.2f} %" for n in ("500", "1000", "2000", "full")))
        out.append(f"{M['label']} {M['model_key']} frontier, arm (b), median certified: " + "; ".join(cells))
    for M in (C or {}).get("models", []):
        ss = M["categories"]["Social Sciences"]
        out.append(f"{M['label']} C1 mechanism: Social Sciences pool {ss['gate_pool']}, gap {100 * ss['mean_gap_tested']:+.2f} pts, "
                   f"{100 * ss['share_of_decisions_using_whole_pool']:.0f} % of decisions use the whole pool (8 points: no inference)")
    return out


def _bound_dev(root: Path, folder: str) -> list[str]:
    S = _opt(root / folder / "simulation.json")
    R = _opt(root / folder / "real_data.json")
    out = ["method development on seen data: it selects a method, it is not a claim"]
    if S:
        v = S["validity"]["verdict"]
        out.append("validity (worst coverage): " + ", ".join(f"{m} {x['worst_coverage']:.4f} ({'valid' if x['meets_requirement'] else 'not valid'})"
                                                       for m, x in v.items()))
        c1 = S["condition_1"]
        out.append(f"best valid bound {S['best_valid_bound']['best']}; condition 1 (>= 25 % fewer items at 1 pt, q 6-9 %): "
                   f"{c1['holds']} (ratios " + ", ".join(f"{w['ratio']:.2f}" for w in c1['per_q'].values() if w['ratio']) + ")")
    if R:
        c2, v = R["condition_2"], R["verdict"]
        out.append(f"condition 2 (arm (a) orders, >= 4 of 6 pairs gain a checkpoint; ceiling 5): {c2['holds']} "
                   f"({c2['pairs_with_one_more']} of {c2['of']}); B proceeds: {v['B_proceeds']}")
    return out


def _compensation(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    D = _opt(root / folder / "eval" / "mask_decision.json")
    out = ["EXPLORATORY (development model Qwen3-1.7B; seen items)"]
    if D:
        out.append(f"mask-only reach R_mask = {D['R_mask']} steps (L = {D['L']}; extended: {D['extend']})")
    if A:
        out.append(f"compensated reach R_comp = {A['R_comp']}; verdict {A['verdict']} (GO: R_comp >= 2 R_mask and +5; NO-GO: < 1.5 R_mask)")
    return out


def _unstructured(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    out = ["EXPLORATORY (Qwen3-1.7B: seen items; Qwen3-8B: its screening pool, sealed set unopened)"]
    if A:
        for k, m in A["models"].items():
            if m:
                cr = m["confirmation_rule"]
                out.append(f"{k}: reach {m['reach_levels']} level(s) = {100 * m['reach_share']:.2f} % of all parameters; "
                           f"confirmation rule on this set (not a certificate): {cr['claim'] or 'none'} "
                           f"({100 * cr['claim_share']:.2f} %)")
        out.append(f"verdict on Qwen3-8B: {A['verdict']} (GO: reach >= 20 % of all parameters; NO-GO: < 10 %)")
    return out


def _allocation(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    P = _opt(root / folder / "partd" / "partd.json")
    out = ["EXPLORATORY (Qwen3-4B: its screening pool; this experiment opened no sealed set; SEARCH half for the search, GATE half read "
           "once after the selection was committed; Part D: Qwen3-8B's feasibility evaluation set)"]
    if A:
        out.append(f"selected allocation: {A['selection']['selected']['name']}; verdict: {A['verdict']}")
        if "D" in A:
            D = A["D"]
            out.append(f"D (worst-category loss, uniform 35 % minus selected at 35 %, GATE, seeds 0-2) = "
                       f"{100 * D['D']:+.2f} points, 95 % interval [{100 * D['ci95'][0]:+.2f}, {100 * D['ci95'][1]:+.2f}], "
                       "per seed " + ", ".join(f"{100 * x:+.2f}" for x in D["D_per_seed"]))
    if P:
        out.append(f"Part D (Qwen3-8B, mask-only MLP channels, 3,328 per step): reach {P['reach_steps']} steps = "
                   f"{100 * P['reach_share_of_all_parameters']:.2f} % of all parameters ({P['reading']})")
    return out


def _study2(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "confirm" / "analysis.json")
    out = ["CONFIRMATORY (each model's sealed set read once, after its freeze list verified)"]
    if A:
        order = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "granite-3.3-8b"]
        for k in sorted(A["models"], key=lambda x: (order.index(x) if x in order else len(order), x)):
            runs = A["models"][k]["runs"]
            out.append(f"{k}: claims " + ", ".join(
                f"seed {s} {r['claim'] or 'none'} ({100 * r['share_of_all']:.2f} % of all parameters)"
                for s, r in sorted(runs.items(), key=lambda t: int(t[0]))))
        H = A["hypotheses"]
        out.append("; ".join(f"{h} " + (("supported" if v["supported"] else "not supported") if "supported" in v
                                        else v.get("result", "")) for h, v in H.items())
                   + f"; freeze list {A['freeze_list_sha256'][:16]}")
    return out


def _nm_ladder(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    out = ["EXPLORATORY (Qwen3-8B's feasibility evaluation set, from its screening pool; this experiment opened no sealed set; "
           "no speed measured)"]
    if A:
        for o in sorted(A["orders"]):
            runs = sorted((r for r in A["runs"].values() if r["order"] == o), key=lambda r: r["seed"])
            out.append(f"Order {o}: reach " + ", ".join(
                f"seed {r['seed']} the {100 * r['reach_level']:g} % level = "
                f"{100 * r['reach_achieved']['zeroed_share_of_all']:.2f} % of all parameters zeroed" for r in runs))
        out.append(f"better order {', '.join(A['better_order'])}; reading {A['reading']} (GO: reach at or above the 20 % level "
                   f"in 2 of 3 seeds; NO-GO: below the 10 % level); {A['gpu_hours']['total_hours']:.2f} GPU hours")
    return out


def _nm_generation(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    out = ["EXPLORATORY (Qwen3-8B; FreebaseQA DEV, 2,000 items of the repository's eval split; HELD never scored; "
           "no sealed set opened; no speed measured)"]
    if A:
        by = {r["id"]: r for r in A["models"]}
        d30 = ", ".join(f"seed {s} {v:+.2f}" for s, v in A["d30_fqa_loss_by_seed"].items() if v is not None)
        out.append(f"reading: {A['reading']} (Order D at the 30 % level, FreebaseQA loss in points: {d30}; HOLDS needs "
                   "<= 2 in seed 0 and in 2 of 3 seeds)")
        jl = float(A["joint_reach"]["level"])
        out.append("joint reach (Order D, seed 0, FreebaseQA and MMLU 0-shot within 2 points): "
                   + (f"the {100 * jl:g} % level" if jl > 0 else "none (the first level, 10 %, already exceeds 2 points)"))
        out.append("FreebaseQA loss (points), seed 0: " + ", ".join(
            f"{k} {by[k]['fqa']['loss_points']:+.2f}" for k in by if by[k].get("scored") and by[k]["seed"] == 0))
        out.append(f"DEV {A['split']['dev']['sha256'][:16]}, HELD {A['split']['held']['sha256'][:16]}; "
                   f"{A['gpu_hours'].get('total_hours', 0):.2f} GPU hours")
    return out


def _study2_generation(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    out = ["EXPLORATORY, post hoc, descriptive (Study 2's frozen masks; FreebaseQA DEV, 2,000 items; HELD never scored; "
           "no sealed set opened; docs/study2_report.md unchanged)"]
    if A:
        out.append(f"kept (FreebaseQA loss at the certified level <= 2 points): {A['kept']} of {A['of']} runs")
        keys = list(dict.fromkeys(r["model"] for r in A["runs"]))
        for key in keys:
            cells = [f"seed {r['seed']} {100 * r['certified']['level']:g} % {r['certified']['fqa']['loss_points']:+.2f}"
                     for r in A["runs"] if r["model"] == key and (r.get("certified") or {}).get("fqa")]
            d = A["models"].get(key) or {}
            out.append(f"{key} (dense {100 * d.get('exact_match', 0):.2f} %), loss in points at the claim: " + ", ".join(cells))
        ff = [r["first_failure"]["fqa"]["loss_points"] for r in A["runs"] if (r.get("first_failure") or {}).get("fqa")]
        if ff:
            out.append(f"at the first failing level: {min(ff):+.2f} to {max(ff):+.2f}; "
                       f"{A['gpu_hours'].get('total_hours', 0):.2f} GPU hours")
    return out


def _study3(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis" / "analysis.json")
    out = ["CONFIRMATORY (FreebaseQA's sealed set, read once per model at Study 2's frozen masks; no MMLU sealed set "
           "opened; docs/study2_report.md unchanged)"]
    if A:
        lvl = lambda c: f"{float(c['name'][1:]):g} %" if c else "none"  # noqa: E731
        order = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "granite-3.3-8b"]
        for k in sorted(A["models"], key=lambda x: (order.index(x) if x in order else len(order), x)):
            M = A["models"][k]
            out.append(f"{k} (dense {100 * M['dense']['accuracy']:.2f} %): " + ", ".join(
                f"seed {s} FreebaseQA {lvl(r['fqa_claim'])} vs MMLU {lvl(r['mmlu_claim'])}, harm at the MMLU level "
                f"{100 * r['harm']['estimate']:+.2f} (lower {100 * r['harm']['lower']:+.2f}, "
                f"{'shown' if r['harm']['shown'] else 'not shown'})"
                for s, r in sorted(M["runs"].items(), key=lambda t: int(t[0]))))
        H = A["hypotheses"]
        yn = lambda v: "supported" if v else ("not supported" if v is False else "undecided")  # noqa: E731
        hours = sum(g["hours"] for g in A["gpu_hours"].values())
        out.append(f"F1 {yn(H['F1']['supported'])} ({H['F1']['runs_below']} of {H['F1']['of']} runs below the MMLU claim); "
                   f"F2 {yn(H['F2']['supported'])} (harm shown in {H['F2']['runs']} runs, {len(H['F2']['models'])} models); "
                   f"with Holm {yn(A['holm']['F2_with_holm'])} ({A['holm']['runs']} runs); n {A['items']}; "
                   f"{hours:.2f} GPU hours")
    return out


def _proposal_compare_a(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis.json")
    out = ["EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; description only)"]
    if A:
        arms = list(A["arms"]) + list(A.get("extra_arms") or [])
        for m in arms:
            rs = sorted((r for r in A["runs"] if r["method"] == m and r.get("audited")), key=lambda r: r["seed"])
            if rs:
                out.append(f"{m}: " + "; ".join(
                    f"seed {r['seed']} MLP sparsity {100 * r['achieved_sparsity']:.2f} %, held-out largest loss "
                    f"{r['worst_loss']:+.2f} ({r['worst_category']}), {r['questions']:,} questions, {r['stop_reason']}"
                    for r in rs))
        for name, c in A["comparisons"].items():
            w, s = c["worst_loss_over_seeds"], c["sparsity_over_seeds"]
            if w["mean"] is not None:
                out.append(f"{name} ({c['a']} - {c['b']}): largest loss {w['mean']:+.2f} points"
                           + (f" [t95 {w['lo']:+.2f}, {w['hi']:+.2f}]" if w["lo"] is not None else "")
                           + f", sparsity {100 * s['mean']:+.2f} points")
        out.append(f"run GPU hours {A['gpu_hours']['total']:.2f} of {A['gpu_hours']['budget']:.0f} "
                   f"(worker card {A['gpu_hours']['worker_card']:.2f}, controller card {A['gpu_hours']['controller_card_reserved']:.2f}; "
                   f"the live-bench sessions are added in docs/fourway_report.md)")
    return out


def _proposal_compare_b(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis.json")
    out = ["EXPLORATORY (no model run; stored per-item outcomes of Study 2 and paper A; description only)"]
    if A:
        lab = A["labels"]
        out.append(f"{A['checkpoints']} checkpoints: SAFE {lab['SAFE']}, BORDERLINE {lab['BORDERLINE']}, HARMFUL "
                   f"{lab['HARMFUL']}; {A['replay_seeds']} replay seeds")
        b = max(A["budgets"])
        for pol in A["policies"]:
            s = A["results"]["all"][f"{pol}@{b}"]
            out.append(f"{pol} at {b:,}: {s['questions']['mean']:.0f} questions, accepted {100 * s['accepted']['mean']:.1f} %, "
                       f"undecided {100 * s['undecided']['mean']:.1f} %, false accepts {100 * s['false_accept_rate']['mean']:.1f} % "
                       f"of HARMFUL, false rejects {100 * s['false_reject_rate']['mean']:.1f} % of SAFE")
    return out


def _proposal_compare_matched(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis.json")
    out = ["EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; description only)"]
    if A:
        c = A["reproduction_check"]
        out.append(f"reproduction check: dense {c['dense_agree']}/{c['dense_items']}, {c['arm_run']} "
                   f"{c['arm_agree']}/{c['arm_items']} held-out items agree with the stored audits")
        for arm, R in A["arms"].items():
            t = R["over_seeds"]["nearest"]
            out.append(f"{arm} - {A['source_arm']} at the nearest E state, largest loss {t['mean']:+.2f} points"
                       + (f" [t95 {t['lo']:+.2f}, {t['hi']:+.2f}]" if t["lo"] is not None else "") + ": " + "; ".join(
                           f"seed {p['seed']} {100 * p['arm']['rho']:.2f} % vs {100 * p['nearest']['rho']:.2f} % "
                           f"{p['nearest']['diff']:+.2f}" for p in R["per_seed"] if p.get("nearest") and "diff" in p["nearest"]))
    return out


def _proposal_compare_gemini(root: Path, folder: str) -> list[str]:
    A = _opt(root / folder / "analysis.json")
    out = ["EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; Gemini controller)"]
    if A:
        for m, name in A["arms"].items():
            rs = sorted((r for r in A["runs"] if r["method"] == m and r.get("audited")), key=lambda r: r["seed"])
            if rs:
                out.append(f"{name}: " + "; ".join(
                    f"seed {r['seed']} MLP sparsity {100 * r['achieved_sparsity']:.2f} %, largest loss {r['worst_loss']:+.2f} "
                    f"({r['worst_category']}), {r['questions']:,} questions, {r['stop_reason']}" for r in rs))
        c = A["criteria"]
        for arm, v in c["matched"].items():
            out.append(f"criterion 1, {arm} vs arm E at matched sparsity: lower in seeds {v['seeds_lower']} -> "
                       f"{'holds' if v['holds'] else 'does not hold'}")
        g = c["gate_vs_c"]
        out.append(f"criterion 2, B-Gemini vs arm C (more sparsity, no higher loss): seeds {g['seeds_meeting']} -> "
                   f"{'holds' if g['holds'] else 'does not hold'}")
        if A.get("cost"):
            out.append(f"Gemini cost ${A['cost']['spent']['usd']:.2f} as recorded in the journals (retried replies "
                       f"not included; see the report); models that answered {A['cost']['served_models']}")
        out.append(f"GPU hours {A['gpu_hours']['total']:.2f} of {A['gpu_hours']['budget']:.0f}")
    return out


EXTRACTORS = {"allocation": _allocation, "study2": _study2, "nm_ladder": _nm_ladder, "nm_generation": _nm_generation,
              "study2_generation": _study2_generation, "study3": _study3, "confirmatory": _confirmatory, "confirmatory_study": _confirmatory_study, "exploratory": _exploratory, "bound_dev": _bound_dev, "compensation": _compensation, "unstructured": _unstructured, "kl_probe_smoke": _kl_probe_smoke, "population_regate": _population_regate, "pool_signals": _pool_signals, "screen_confirm": _screen_confirm,
              "matched_signals": _matched_signals, "matched_signals_ordinary": _matched_signals_ordinary, "search_runs": _search_runs, "ranked_run": _ranked_run, "boundary": _boundary, "compare": _compare,
              "ranker": _ranker, "fixed_state": _fixed_state, "gap": _gap, "adaptive_replay": _adaptive_replay,
              "gate_design": _gate_design,
              "proposal_compare_a": _proposal_compare_a, "proposal_compare_b": _proposal_compare_b,
              "proposal_compare_matched": _proposal_compare_matched,
              "proposal_compare_gemini": _proposal_compare_gemini}


# ============================================================================ the index
def build_index(registry: Path, root: Path) -> Path:
    from .gradient_audit import _code_hashes

    reg = yaml.safe_load(registry.read_text(encoding="utf-8"))
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    current = _code_hashes()
    exps = []
    for e in reg["experiments"]:
        folder = root / e["folder"]
        rec = {**{k: e.get(k) for k in ("id", "title", "folder", "label", "docs", "notes")}, "exists": folder.exists(),
               "configs": [{"path": c, "sha256": sha256_file(REPO / c) if (REPO / c).exists() else None} for c in e["configs"]],
               "reports": [{"path": str(root / r), "exists": (root / r).exists()} for r in e["reports"]]}
        runs = []
        for rj in sorted(folder.glob("*/run.json")) + sorted(folder.glob("run.json")):
            j = _opt(rj)
            if j:
                runs.append({"run": rj.parent.name, "science_hash": j.get("science_hash"), "environment": j.get("environment"),
                             "created": j.get("created")})
        rec["runs"] = runs
        regs = sorted(folder.glob("**/registration.json"))
        if regs:
            r = _opt(regs[0])
            rec["registered_code_sha256_16"] = r.get("code_sha256_16")
            rec["code_files_changed_since_registration"] = sorted(
                f for f, h in (r.get("code_sha256_16") or {}).items() if current.get(f) != h)
            rec["registered_at"] = r.get("registered_at")
        try:
            rec["headline"] = EXTRACTORS[e["extractor"]](root, e["folder"]) if folder.exists() else ["folder missing"]
        except Exception as ex:  # noqa: BLE001
            rec["headline"] = [f"extractor failed: {ex}"]
        exps.append(rec)
    tests = sorted(p for p in (root / "_tests").glob("*") if p.is_dir()) if (root / "_tests").exists() else []
    idx = {"created": time.time(), "root": str(root), "git": {"commit": head, "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                                                            "working_tree_clean": status == "", "dirty_files": status.splitlines()[:20]},
           "code_sha256_16_at_index_time": current, "environment": environment(), "experiments": exps,
           "checkpoint_archive": _opt(root / "_archive" / "checkpoints" / "index.json"),
           "tests": [{"dir": str(t), "record": _opt(t / "record.json")} for t in tests],
           "backups": _opt(root / "_archive" / "backups.json")}
    atomic_write_json(root / "results_index.json", idx)
    atomic_write_text(root / "RESULTS_INDEX.md", render(idx))
    return root / "RESULTS_INDEX.md"


def render(idx: dict) -> str:
    g = idx["git"]
    L = ["# CAP-Prune results index", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(idx['created']))} from `{idx['root']}`. Code: commit "
         f"`{g['commit']}` on `{g['branch']}` (working tree clean: {g['working_tree_clean']}). Environment: {idx['environment']}.", "",
         "Code provenance: results produced before the first research commit came from uncommitted code; for runs with a "
         "`registration.json` the SHA-256 (16 hex) of the key source files at registration is listed with the files that have "
         "changed since. Headline numbers are copied from each experiment's own JSON outputs.", "",
         "| experiment | label | configs (sha256/12) | reports | code changed since registration |", "|---|---|---|---|---|"]
    for e in idx["experiments"]:
        cf = "<br>".join(f"`{c['path']}` {str(c['sha256'])[:12]}" for c in e["configs"])
        rp = "<br>".join(f"`{r['path']}`{'' if r['exists'] else ' (MISSING)'}" for r in e["reports"]) or "-"
        ch = (", ".join(e["code_files_changed_since_registration"]) or "none") if "code_files_changed_since_registration" in e else "not registered (pre-commit code)"
        L.append(f"| **{e['id']}**: {e['title']} | {e['label']} | {cf} | {rp} | {ch} |")
    L += ["", "## Headline numbers", ""]
    for e in idx["experiments"]:
        L.append(f"### {e['id']}: {e['title']}")
        L.append(f"Folder `{e['folder']}` ({'present' if e['exists'] else 'MISSING'}); docs `{e['docs']}`; runs: "
                 + (", ".join(f"{r['run']} (science {r['science_hash']})" for r in e["runs"]) or "none") + ".")
        if e.get("notes"):
            L.append(f"Provenance note: {e['notes']}")
        L += [f"* {h}" for h in e["headline"]] + [""]
    ca = idx.get("checkpoint_archive")
    if ca:
        L += ["## Checkpoint archive (every accepted state, rebuilt and verified)", ""]
        L += [f"* `{r['run_dir']}`: {r['status']}, {r.get('states', 0)} states" for r in ca["runs"]] + [""]
    L += ["## Test records", ""]
    for t in idx["tests"]:
        rec = t.get("record") or {}
        L.append(f"* `{t['dir']}`: {rec.get('summary', 'see folder')} (commit `{str(rec.get('commit', 'n/a'))[:12]}`)")
    b = idx.get("backups")
    if b:
        L += ["", "## Backups (verified copies of the runs root)", ""]
        for x in b.get("backups", []):
            L += [f"* {x['created_iso']}: `{x['zip_name']}` ({x['zip_bytes'] / 1e6:.0f} MB, {x['files']} files, sha256 "
                  f"`{x['zip_sha256'][:16]}...`) -> " + "; ".join(f"`{c['path']}` verified={c['verified']}" for c in x["copies"])]
    return "\n".join(L) + "\n"


# ============================================================================ backup
def backup(root: Path, dests: list[Path], stage: Path) -> dict:
    """Zip ``root`` (all files) + manifest, copy to every destination, verify every copy."""
    t0 = time.time()
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    commit = git("rev-parse", "--short=12", "HEAD")
    name = f"cap-prune-runs_{stamp}_{commit}.zip"
    stage.mkdir(parents=True, exist_ok=True)
    zp = stage / name
    files = sorted(p for p in root.rglob("*") if p.is_file())
    manifest = []
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            rel = p.relative_to(root).as_posix()
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest.append({"path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
            z.write(p, rel)
        z.writestr("BACKUP_MANIFEST.json", json.dumps({"root": str(root), "created": stamp, "commit": commit,
                                                      "files": manifest}, indent=1))
    zsha = sha256_file(zp)
    copies = []
    for d in dests:
        d.mkdir(parents=True, exist_ok=True)
        tgt = d / name
        if tgt.resolve() != zp.resolve():  # the staging folder may itself be a destination
            shutil.copy2(zp, tgt)
        (d / (name + ".sha256")).write_text(f"{zsha}  {name}\n", encoding="utf-8")
        (d / (name.replace(".zip", "") + "_manifest.json")).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        ok = sha256_file(tgt) == zsha
        with zipfile.ZipFile(tgt) as z:
            bad = z.testzip()
            n = len(z.namelist())
        copies.append({"path": str(tgt), "verified": ok and bad is None and n == len(files) + 1, "sha256_match": ok,
                       "zip_test_first_bad_member": bad, "members": n})
    if all(zp.resolve() != (d / name).resolve() for d in dests):
        zp.unlink()
    rec = {"created_iso": stamp, "zip_name": name, "zip_sha256": zsha, "zip_bytes": (dests[0] / name).stat().st_size,
           "files": len(files), "bytes_uncompressed": sum(m["bytes"] for m in manifest), "commit": commit, "copies": copies,
           "seconds": time.time() - t0}
    led = root / "_archive" / "backups.json"
    data = _opt(led) or {"backups": []}
    data["backups"].append(rec)
    atomic_write_json(led, data)
    return rec
