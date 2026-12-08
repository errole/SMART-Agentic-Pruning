"""Proposal comparison (EXPLORATORY): the two comparisons the course proposal promised (docs/proposal_compare_plan.md).

Part A (analysis only; the runs are made by ``capprune supervise`` and ``capprune live-bench``): the 2 x 2 of
controller (local LLM, heuristic) x acceptance rule (perplexity rollback, CAP capability gate) on Qwen3-1.7B, three
seeds. Per run: achieved sparsity, held-out MMLU per-category losses, FreebaseQA, WikiText-2, GPU time, questions used,
stop reason. Comparisons paired by seed: the gate effect within each controller and the controller effect within each
rule, on the largest held-out category loss and on achieved sparsity.

Part B (CPU only, no model is run): the four testing strategies of ``search/testing.py`` replayed at fixed question
budgets on the stored per-item outcomes of every scored checkpoint of Study 2 and of the paper A confirmatory study.

Description only: nothing here returns a pass/fail verdict on a hypothesis. Nothing is written outside
``proposal_compare.out_dir``; the finished studies' outcome files are only read, each checked against its recorded
SHA-256, and no ``sealed/`` folder is opened.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from .config import data_dir, resolve_path, run_id, runs_dir
from .utils.io import atomic_write_json, atomic_write_text, read_json

CATS = ("STEM", "Humanities", "Social Sciences", "Other")
DECISIONS = ("pass", "fail", "inconclusive")  # stored as 0, 1, 2
# two-sided 95 % t quantiles (0.975) by degrees of freedom; scipy is not installed and no package may be added
T975 = {1: 12.706204736174698, 2: 4.302652729749464, 3: 3.182446305284263, 4: 2.776445105197799,
        5: 2.570581835636314, 6: 2.446911851144969, 7: 2.364624251592785, 8: 2.306004135204166,
        9: 2.262157162798205, 10: 2.228138851986274}


def _G(cfg: dict) -> dict:
    return cfg["proposal_compare"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _G(cfg)["out_dir"])


def label(cfg: dict) -> str:
    return _G(cfg)["label"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git(*args: str) -> str:
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False).stdout.strip()


def _meta() -> dict:
    return {"commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
            "written_at": time.time()}


def t_interval(xs, level: float = 0.95) -> dict:
    """Mean of the per-seed values with a t interval (seeds as the unit; df = n - 1)."""
    x = np.asarray([v for v in xs if v is not None], dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m = float(x.mean())
    if n < 2:
        return {"n": n, "mean": m, "lo": None, "hi": None}
    if abs(level - 0.95) > 1e-12 or (n - 1) not in T975:
        raise ValueError("only a 95 % t interval with 1-10 degrees of freedom is tabulated")
    half = T975[n - 1] * float(x.std(ddof=1)) / math.sqrt(n)
    return {"n": n, "mean": m, "lo": m - half, "hi": m + half}


# ============================================================================ Part A
def final_rows(cfg: dict) -> list[dict]:
    from .data.prepare import _read_jsonl

    split = (cfg.get("final_eval") or {}).get("split", "final")
    return _read_jsonl(data_dir(cfg) / ("mmlu_dev.jsonl" if split == "dev" else "mmlu_final.jsonl"))


def category_losses(rows: list[dict], dense_pq: dict, pq: dict) -> dict[str, float]:
    """Held-out loss per category in accuracy points (dense minus pruned), as ``live-report`` computes it."""
    acc: dict[str, list[int]] = {}
    for r in rows:
        a = acc.setdefault(r["category"], [0, 0, 0])
        a[0] += int(bool(dense_pq[r["qid"]]))
        a[1] += int(bool(pq[r["qid"]]))
        a[2] += 1
    return {c: 100.0 * (v[0] - v[1]) / v[2] for c, v in sorted(acc.items())}


def worst(cl: dict[str, float]) -> tuple[str, float]:
    k = max(cl, key=cl.get)
    return k, cl[k]


def boot_worst_diff(rows: list[dict], dense_pq: dict, pq_a: dict, pq_b: dict, resamples: int, seed: int) -> dict:
    """95 % paired, category-stratified item bootstrap of (largest category loss of a) - (that of b), in points.
    Items are resampled within each category, jointly for dense, a and b."""
    rng = np.random.default_rng(seed)
    cats = sorted({r["category"] for r in rows})
    la = np.zeros((resamples, len(cats)))
    lb = np.zeros((resamples, len(cats)))
    for j, c in enumerate(cats):
        q = [r["qid"] for r in rows if r["category"] == c]
        d = np.array([bool(dense_pq[x]) for x in q], dtype=float)
        a = np.array([bool(pq_a[x]) for x in q], dtype=float)
        b = np.array([bool(pq_b[x]) for x in q], dtype=float)
        idx = rng.integers(0, len(q), size=(resamples, len(q)))
        la[:, j] = 100.0 * (d[idx] - a[idx]).mean(axis=1)
        lb[:, j] = 100.0 * (d[idx] - b[idx]).mean(axis=1)
    diff = la.max(axis=1) - lb.max(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "resamples": resamples, "seed": seed}


def _attempts(rd: Path) -> list[dict]:
    from .live_report import _attempts as la

    return la(rd)


def run_record(cfg: dict, method: str, seed: int, rows: list[dict] | None, dense: dict | None) -> dict:
    """One run's per-run report (plan Part A §'per run')."""
    from .live_report import _validity

    root = runs_dir(cfg)
    target = float(cfg["matrix"]["targets"][0])
    rid = run_id(method, target, seed)
    rd = root / rid
    att = _attempts(rd)
    rec: dict = {"method": method, "seed": seed, "run_id": rid, "done": (rd / "DONE").exists(),
                 "attempts_recorded": len(att)}
    counts = {k: 0 for k in ("accept", "reject", "inconclusive", "noop", "stop")}
    for a in att:
        k = a.get("gate_decision") or ("stop" if a.get("outcome") == "stop" else a.get("outcome"))
        counts[k] = counts.get(k, 0) + 1
    rec["decisions"] = counts
    rec["questions"] = int(sum((a.get("gate") or {}).get("questions") or 0 for a in att))
    rec["controller_validity"] = _validity(att) if att else None
    rec["rollbacks_verified"] = all(a.get("rollback_verified") in (True, None) for a in att)
    rec["parents_verified"] = all(a.get("parent_verified") in (True, None) for a in att)
    sp = rd / "final" / "summary.json"
    if not sp.exists():
        rec["audited"] = False
        return rec
    s = read_json(sp)
    max_it = int(cfg["search"]["max_iterations"])
    rec.update(audited=True, achieved_sparsity=s.get("achieved_sparsity"), stop_reason=s.get("stop_reason"),
               iterations=s.get("iterations"), accepts=s.get("accepts"), rollbacks=s.get("rollbacks"),
               gate_counts=s.get("gate_counts"), gpu_seconds=s.get("gpu_seconds"), wall_seconds=s.get("wall_seconds"),
               controller_wait_seconds=s.get("controller_wait_seconds"), process_attempts=s.get("attempts"),
               gpu_seconds_lost_to_failures=s.get("gpu_seconds_lost_to_failures"),
               fqa_em=(s.get("freebaseqa") or {}).get("exact_match"),
               wikitext_ppl=(s.get("wikitext2") or {}).get("perplexity"),
               mmlu=(s.get("mmlu") or {}).get("overall"),
               target_reached=(s.get("achieved_sparsity") or 0) >= target - float(cfg["search"].get("target_tolerance", 0.005)))
    rec["early_stop"] = rec["stop_reason"] not in (None, "max_iterations")
    rec["ppl_evaluations"] = sum(1 for a in att if a.get("ppl") is not None or (a.get("timings") or {}).get("ppl_s"))
    if rows is not None and dense is not None:
        pq = read_json(rd / "final" / "mmlu.json")["per_question"]
        cl = category_losses(rows, dense["per_question"], pq)
        wc, wl = worst(cl)
        rec.update(category_losses=cl, worst_category=wc, worst_loss=wl,
                   mmlu_loss=100.0 * (dense["overall"] - rec["mmlu"]) if rec["mmlu"] is not None else None)
        rec["_pq"] = pq
    return rec


def dense_record(cfg: dict) -> dict | None:
    d = runs_dir(cfg) / "dense" / "final"
    if not (d / "summary.json").exists():
        return None
    s = read_json(d / "summary.json")
    m = read_json(d / "mmlu.json")
    return {"overall": m["overall"], "per_question": m["per_question"], "fqa_em": (s.get("freebaseqa") or {}).get("exact_match"),
            "wikitext_ppl": (s.get("wikitext2") or {}).get("perplexity"), "wall_seconds": s.get("wall_seconds"),
            "gpu_seconds": s.get("gpu_seconds")}


def compare(runs: dict, rows: list[dict], dense: dict, comps: dict, seeds, boot: dict) -> dict:
    """Paired-by-seed differences (first arm minus second) on the largest category loss and achieved sparsity."""
    out = {}
    for name, (a, b) in comps.items():
        per = []
        for s in seeds:
            ra, rb = runs.get((a, s)), runs.get((b, s))
            if not (ra and rb and ra.get("audited") and rb.get("audited") and "worst_loss" in ra and "worst_loss" in rb):
                per.append({"seed": s, "available": False})
                continue
            ci = boot_worst_diff(rows, dense["per_question"], ra["_pq"], rb["_pq"], int(boot["resamples"]),
                                 int(boot["seed"]) + 1000 * int(s) + sum(map(ord, name)))
            per.append({"seed": s, "available": True,
                        "worst_loss": {"a": ra["worst_loss"], "b": rb["worst_loss"], "diff": ra["worst_loss"] - rb["worst_loss"],
                                       "item_bootstrap_95": ci, "a_category": ra["worst_category"], "b_category": rb["worst_category"]},
                        "sparsity": {"a": ra["achieved_sparsity"], "b": rb["achieved_sparsity"],
                                     "diff": ra["achieved_sparsity"] - rb["achieved_sparsity"]}})
        ok = [p for p in per if p["available"]]
        out[name] = {"a": a, "b": b, "per_seed": per,
                     "worst_loss_over_seeds": t_interval([p["worst_loss"]["diff"] for p in ok]),
                     "sparsity_over_seeds": t_interval([p["sparsity"]["diff"] for p in ok])}
    return out


def bench_sessions(cfg: dict) -> list[dict]:
    """Every live-bench session file of the Part A runs directory, each arm mapped to its run (arm, seed)."""
    out = []
    for p in sorted((runs_dir(cfg) / "_live").glob("bench*.json"), key=lambda q: q.name):
        j = read_json(p)
        dense = next((m for m in j["models"] if m["arm"] == "dense"), None)
        rows = []
        for m in j["models"]:
            if m["arm"] == "dense":
                continue
            seed = int(m["run_id"].rsplit("__s", 1)[1]) if "__s" in m["run_id"] else None
            rows.append({"arm": m["arm"], "seed": seed, "run_id": m["run_id"], "note": m.get("note"),
                         "prefill_ms": m.get("prefill_ms_median"), "decode_ms_per_token": m.get("decode_ms_per_token_median"),
                         "prefill_ratio": m.get("prefill_ratio"), "decode_ratio": m.get("decode_ratio"),
                         "peak_memory_gib": (m["peak_memory_bytes"] / 2**30) if m.get("peak_memory_bytes") else None,
                         "removed_parameters": m.get("removed_parameters"), "parameters": m.get("parameters")})
        out.append({"file": p.name, "settings": j["settings"],
                    "dense": None if dense is None else {
                        "prefill_ms": dense.get("prefill_ms_median"), "decode_ms_per_token": dense.get("decode_ms_per_token_median"),
                        "peak_memory_gib": (dense["peak_memory_bytes"] / 2**30) if dense.get("peak_memory_bytes") else None,
                        "decode_iqr_over_median": (dense["decode_iqr"] / dense["decode_ms_per_token_median"])
                        if dense.get("decode_iqr") and dense.get("decode_ms_per_token_median") else None,
                        "parameters": dense.get("parameters")},
                    "models": rows})
    return out


def part_a(cfg: dict) -> Path:
    A = _G(cfg)["part_a"]
    arms = list(A["arms"]) + list(A.get("extra_arms") or [])
    seeds = [int(s) for s in A["seeds"]]
    rows = final_rows(cfg)
    dense = dense_record(cfg)
    runs = {}
    for m in arms:
        for s in seeds:
            runs[(m, s)] = run_record(cfg, m, s, rows, dense)
    comps = compare(runs, rows, dense, {k: tuple(v) for k, v in A["comparisons"].items()}, seeds, A["bootstrap"]) \
        if dense else {}
    llm = {m for m in arms if (cfg["methods"][m].get("overrides") or {}).get("controller", {}).get("kind") == "llm"}
    worker_h = (sum(r.get("wall_seconds") or 0 for r in runs.values()) + ((dense or {}).get("wall_seconds") or 0)) / 3600
    ctrl_h = sum(r.get("wall_seconds") or 0 for (m, _), r in runs.items() if m in llm) / 3600
    R = {"label": label(cfg), "part": "A", "meta": _meta(), "target": float(cfg["matrix"]["targets"][0]),
         "max_iterations": int(cfg["search"]["max_iterations"]), "arms": A["arms"], "extra_arms": A.get("extra_arms") or [],
         "seeds": seeds, "dense": None if dense is None else {k: v for k, v in dense.items() if k != "per_question"},
         "runs": [{k: v for k, v in r.items() if k != "_pq"} for r in runs.values()],
         "comparisons": comps, "bench": bench_sessions(cfg),
         "gpu_hours": {"worker_card": worker_h, "controller_card_reserved": ctrl_h, "total": worker_h + ctrl_h,
                       "budget": float(A["gpu_hours_budget"]),
                       "note": "worker card = run wall time with load and audit (dense included); controller card = the "
                               "LLM arms' wall time, counted as reserved for the Ollama server; live-bench sessions "
                               "are added in the report from the driver log"}}
    od = out_dir(cfg) / "partA"
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "analysis.json", R)
    atomic_write_text(od / "analysis.md", render_a(R))
    return od / "analysis.json"


def _f(x, fmt="{:+.2f}", na="n/a"):
    return na if x is None else fmt.format(x)


def render_a(R: dict) -> str:
    L = [f"# Proposal comparison, Part A: controller x acceptance rule", "", f"**{R['label']}.**", "",
         f"Target {100 * R['target']:.0f} % of eligible (MLP) weights, {R['max_iterations']} proposals per run, seeds "
         f"{R['seeds']}. Dense: MMLU {_f((R['dense'] or {}).get('overall'), '{:.4f}')}, FreebaseQA "
         f"{_f((R['dense'] or {}).get('fqa_em'), '{:.4f}')}, WikiText-2 {_f((R['dense'] or {}).get('wikitext_ppl'), '{:.3f}')}.", "",
         "| arm | seed | MLP sparsity | held-out largest loss (category) | MMLU loss | FreebaseQA | WikiText-2 | GPU s | questions | accept / reject / inconcl. / stop | stop reason |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["runs"]:
        if not r.get("audited"):
            L.append(f"| {r['method']} | {r['seed']} | not audited ({r['attempts_recorded']} attempts) | | | | | | | | |")
            continue
        d = r["decisions"]
        L.append(f"| {r['method']} | {r['seed']} | {100 * r['achieved_sparsity']:.2f} % | {_f(r.get('worst_loss'))} "
                 f"({r.get('worst_category', '')}) | {_f(r.get('mmlu_loss'))} | {_f(r.get('fqa_em'), '{:.4f}')} | "
                 f"{_f(r.get('wikitext_ppl'), '{:.3f}')} | {_f(r.get('gpu_seconds'), '{:.0f}')} | {r['questions']:,} | "
                 f"{d['accept']} / {d['reject']} / {d['inconclusive']} / {d['stop']} | {r.get('stop_reason')} |")
    L += ["", "## Comparisons (first arm minus second, paired by seed; description only)", "",
          "| comparison | seed | largest loss: diff [item bootstrap 95 %] | sparsity diff (points) |", "|---|---|---|---|"]
    for name, c in R["comparisons"].items():
        for p in c["per_seed"]:
            if not p["available"]:
                L.append(f"| {name} ({c['a']} - {c['b']}) | {p['seed']} | n/a | n/a |")
                continue
            w, s = p["worst_loss"], p["sparsity"]
            L.append(f"| {name} ({c['a']} - {c['b']}) | {p['seed']} | {_f(w['diff'])} [{_f(w['item_bootstrap_95']['lo'])}, "
                     f"{_f(w['item_bootstrap_95']['hi'])}] | {_f(100 * s['diff'])} |")
        w, s = c["worst_loss_over_seeds"], c["sparsity_over_seeds"]
        L.append(f"| {name} | mean (t 95 %) | {_f(w['mean'])} [{_f(w['lo'])}, {_f(w['hi'])}] | "
                 f"{_f(None if s['mean'] is None else 100 * s['mean'])} [{_f(None if s['lo'] is None else 100 * s['lo'])}, "
                 f"{_f(None if s['hi'] is None else 100 * s['hi'])}] |")
    if R["bench"]:
        L += ["", "## Speed and memory (live-bench sessions)", "",
              "| session | arm | seed | prefill ratio [95 %] | decode ratio [95 %] | peak GiB (dense) |", "|---|---|---|---|---|---|"]
        for S in R["bench"]:
            for m in S["models"]:
                pr, dr = m.get("prefill_ratio") or {}, m.get("decode_ratio") or {}
                L.append(f"| {S['file']} | {m['arm']} | {m['seed']} | {_f(pr.get('median'), '{:.3f}')} "
                         f"[{_f((pr.get('ci95') or [None])[0], '{:.3f}')}, {_f((pr.get('ci95') or [None, None])[1], '{:.3f}')}] | "
                         f"{_f(dr.get('median'), '{:.3f}')} [{_f((dr.get('ci95') or [None])[0], '{:.3f}')}, "
                         f"{_f((dr.get('ci95') or [None, None])[1], '{:.3f}')}] | {_f(m.get('peak_memory_gib'), '{:.2f}')} "
                         f"({_f((S['dense'] or {}).get('peak_memory_gib'), '{:.2f}')}) |")
    g = R["gpu_hours"]
    L += ["", f"GPU hours: worker card {g['worker_card']:.2f}, controller card (reserved) {g['controller_card_reserved']:.2f}, "
          f"total {g['total']:.2f} of {g['budget']:.0f}."]
    return "\n".join(L) + "\n"


# ============================================================================ Part B: the replay cache
def _study2_sources(root: Path) -> list[dict]:
    base = root / "study2" / "confirm"
    out = []
    for mdir in sorted(p for p in base.iterdir() if p.is_dir() and (p / "confirm.json").exists()):
        for sdir in sorted((mdir / "runs").glob("seed*")):
            for ldir in sorted(p for p in sdir.iterdir() if p.is_dir() and (p / "outcomes.npz").exists()):
                res = read_json(ldir / "result.json")
                out.append({"study": "study2", "model": mdir.name, "run": sdir.name, "file": ldir / "outcomes.npz",
                            "sha256": res["outcomes_sha256"],
                            "rows": [{"checkpoint": ldir.name, "row": None, "recorded_pass": bool(res["pass"]),
                                      "recorded_counts": res["counts"]}]})
    return out


def _confirmatory_sources(root: Path) -> list[dict]:
    out = []
    for cj in sorted((root / "confirmatory").glob("*/batches/*/confirm.json")):
        c = read_json(cj)
        if abs(float(c["alpha"]) - 0.05) > 1e-12 or abs(float(c["tolerance"]) - 0.03) > 1e-12:
            raise SystemExit(f"{cj}: alpha/tolerance are not 0.05/0.03")
        model = cj.parents[2].name
        for rec in c["runs"]:
            tested = {int(t["position"]): t for t in list(rec["tested"]) + list(rec.get("scored_after_failure") or [])}
            out.append({"study": "paperA", "model": model, "run": f"{cj.parent.name}/{rec['run_id']}",
                        "file": cj.parent / rec["outcomes_file"], "sha256": rec["outcomes_sha256"], "tested": tested})
    return out


def _counts(dense: np.ndarray, cand: np.ndarray, cats: np.ndarray) -> dict[str, list[int]]:
    out = {}
    for c in CATS:
        m = cats == c
        d, t = dense[m], cand[m]
        out[c] = [int(m.sum()), int(np.count_nonzero(d & ~t)), int(np.count_nonzero(t & ~d))]
    return out


def truth_label(counts: dict[str, list[int]], alpha: float, tol: float) -> tuple[str, dict]:
    """SAFE: the 3-point certificate (per-category IUT, one-sided Clopper-Pearson union bound) holds on all stored
    items. HARMFUL: some category's observed loss exceeds the limit. BORDERLINE: neither."""
    from .screen_confirm import iut_test

    t = iut_test({c: tuple(v) for c, v in counts.items()}, alpha, tol)
    obs = {c: (v[1] - v[2]) / v[0] for c, v in counts.items()}
    if t["pass"]:
        lab = "SAFE"
    elif max(obs.values()) > tol + 1e-12:
        lab = "HARMFUL"
    else:
        lab = "BORDERLINE"
    return lab, {"pass": bool(t["pass"]), "observed": obs, "max_observed": max(obs.values())}


def build_cache(cfg: dict) -> Path:
    """Reads every scored checkpoint's stored outcomes (SHA-256 checked against its record), cross-checks the counts and
    the recorded certificate, labels it, and writes one npz per (study, model) plus ``checkpoints.json``."""
    B = _G(cfg)["part_b"]
    root = resolve_path(cfg, B.get("runs_root", "~/cap-prune-runs"))
    od = out_dir(cfg) / "partB" / "cache"
    od.mkdir(parents=True, exist_ok=True)
    gt = B["ground_truth"]
    srcs = _study2_sources(root) + _confirmatory_sources(root)
    groups: dict[tuple[str, str], dict] = {}
    cks: list[dict] = []
    for src in srcs:
        f = Path(src["file"])
        if "sealed" in f.parts:
            raise SystemExit(f"{f}: refusing a path inside a sealed/ folder")
        h = sha256_file(f)
        if h != src["sha256"]:
            raise SystemExit(f"{f}: SHA-256 {h[:16]} does not match its record {src['sha256'][:16]}")
        with np.load(f, allow_pickle=False) as z:
            qids, cats = z["qids"], z["category"]
            dense, cand = z["dense"], z["cand"]
            pos = z["position"] if "position" in z.files else None
        order = np.argsort(qids, kind="stable")
        qids, cats = qids[order], cats[order]
        dense2 = dense[..., order] if dense.ndim == 2 else dense[order][None, :]
        cand2 = cand[..., order] if cand.ndim == 2 else cand[order][None, :]
        key = (src["study"], src["model"])
        g = groups.setdefault(key, {"qids": qids, "category": cats, "dense": [], "cand": []})
        if not (np.array_equal(g["qids"], qids) and np.array_equal(g["category"], cats)):
            raise SystemExit(f"{f}: the item set differs from the other files of {key}")
        n_rows = cand2.shape[0]
        for i in range(n_rows):
            d_row = dense2[i] if dense2.shape[0] == n_rows else dense2[0]
            cnt = _counts(d_row, cand2[i], cats)
            if src["study"] == "study2":
                rec = src["rows"][0]
                ck_name, recorded_pass, recorded_counts = rec["checkpoint"], rec["recorded_pass"], rec["recorded_counts"]
            else:
                p = int(pos[i])
                t = src["tested"].get(p)
                if t is None:
                    raise SystemExit(f"{f}: position {p} has no record in confirm.json")
                ck_name, recorded_pass, recorded_counts = f"pos{p:02d}", bool(t["pass"]), t["counts"]
            if {c: list(map(int, v)) for c, v in recorded_counts.items()} != cnt:
                raise SystemExit(f"{f} {ck_name}: the stored outcomes do not reproduce the recorded counts")
            lab, info = truth_label(cnt, float(gt["alpha"]), float(gt["tolerance"]))
            if info["pass"] != recorded_pass:
                raise SystemExit(f"{f} {ck_name}: the certificate recomputed here differs from the recorded one")
            g["dense"].append(d_row)
            g["cand"].append(cand2[i])
            cks.append({"id": f"{src['study']}/{src['model']}/{src['run']}/{ck_name}", "study": src["study"],
                        "model": src["model"], "run": src["run"], "checkpoint": ck_name,
                        "group": f"{src['study']}__{src['model']}", "row": len(g["cand"]) - 1, "label": lab,
                        "counts": cnt, "max_observed_loss": info["max_observed"], "source": str(f), "source_sha256": h})
    files = {}
    for (study, model), g in groups.items():
        p = od / f"{study}__{model}.npz"
        np.savez(p, qids=g["qids"], category=g["category"], dense=np.stack(g["dense"]), cand=np.stack(g["cand"]))
        files[f"{study}__{model}"] = {"file": p.name, "sha256": sha256_file(p), "checkpoints": len(g["cand"]),
                                      "items": int(len(g["qids"]))}
    cks.sort(key=lambda c: c["id"])
    for i, c in enumerate(cks):
        c["index"] = i
    labels = {k: sum(1 for c in cks if c["label"] == k) for k in ("SAFE", "BORDERLINE", "HARMFUL")}
    man = {"label": label(cfg), "part": "B", "meta": _meta(), "ground_truth": gt, "files": files, "labels": labels,
           "by_model": {g: {k: sum(1 for c in cks if c["group"] == g and c["label"] == k) for k in ("SAFE", "BORDERLINE", "HARMFUL")}
                        for g in files},
           "sources": len(srcs), "checkpoints": cks}
    atomic_write_json(od / "checkpoints.json", man)
    return od / "checkpoints.json"


# ============================================================================ Part B: the replay
def rule_hash(cfg: dict) -> str:
    B = _G(cfg)["part_b"]
    blob = json.dumps({"rule": B["rule"], "policies": list(B["policies"]), "budgets": B["budgets"],
                       "replay_seeds": B["replay_seeds"]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def replay_checkpoint(dense: np.ndarray, cand: np.ndarray, cats: np.ndarray, index: int, rule: dict,
                      policies: list[str], budgets: list[int], seeds: int) -> dict:
    """Every (policy, budget, replay seed) of one checkpoint. The question order of replay seed r is
    ``sequential_test``'s own, from (seed = r, iteration = the checkpoint's index): the same for every policy and
    budget. Returns decision codes (0 pass, 1 fail, 2 inconclusive) and questions used, shape [P, B, S]."""
    from .search.testing import Limits, sequential_test

    pool = {c: [{"qid": int(i), "domain": c} for i in np.flatnonzero(cats == c)] for c in CATS}
    lim = Limits(eps_abs=float(rule["limit"]), eps_rel=2.0, eps_rel_min=2.0)  # 2.0 > any loss: imbalance clause off
    dec = np.zeros((len(policies), len(budgets), seeds), dtype=np.int8)
    used = np.zeros((len(policies), len(budgets), seeds), dtype=np.int32)
    for pi, pol in enumerate(policies):
        for bi, bud in enumerate(budgets):
            for s in range(seeds):
                r = sequential_test(domains=list(CATS), pool=pool, dense_correct=dense, evaluate=lambda qs: cand,
                                    policy=pol, step_budget=int(bud), min_per_domain=int(rule["min_per_domain"]),
                                    round_size=int(rule["round_size"]), limits=lim,
                                    accept_max=float(rule["accept_max_violation"]),
                                    reject_min=float(rule["reject_min_violation"]), rule=rule["decision_rule"],
                                    min_fail_n=int(rule["min_fail_n"]), prior=tuple(rule["prior"]),
                                    mc_samples=int(rule["mc_samples"]), alpha=float(rule["alpha"]), seed=s,
                                    iteration=int(index))
                dec[pi, bi, s] = DECISIONS.index(r.decision)
                used[pi, bi, s] = r.used
    return {"decision": dec, "used": used}


_CACHE: dict = {}


def _replay_task(args: tuple) -> tuple[int, str]:
    cache_file, row, index, rule, policies, budgets, seeds, shard, rh = args
    if cache_file not in _CACHE:
        with np.load(cache_file, allow_pickle=False) as z:
            _CACHE[cache_file] = {k: z[k] for k in ("category", "dense", "cand")}
    Z = _CACHE[cache_file]
    t0 = time.perf_counter()
    res = replay_checkpoint(Z["dense"][row], Z["cand"][row], Z["category"], index, rule, policies, budgets, seeds)
    tmp = Path(shard).with_suffix(".tmp.npz")
    np.savez(tmp, decision=res["decision"], used=res["used"], index=np.int64(index), rule_hash=np.array(rh),
             seconds=np.float64(time.perf_counter() - t0))
    os.replace(tmp, shard)
    return index, shard


def replay(cfg: dict, workers: int | None = None) -> Path:
    """Resumable: one shard per checkpoint; a shard already written under the same rule is kept."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    B = _G(cfg)["part_b"]
    cd = out_dir(cfg) / "partB" / "cache"
    man = read_json(cd / "checkpoints.json")
    for g, f in man["files"].items():
        if sha256_file(cd / f["file"]) != f["sha256"]:
            raise SystemExit(f"{f['file']}: the cache changed after it was built")
    sd = out_dir(cfg) / "partB" / "replay" / "shards"
    sd.mkdir(parents=True, exist_ok=True)
    rh = rule_hash(cfg)
    policies, budgets, seeds = list(B["policies"]), [int(b) for b in B["budgets"]], int(B["replay_seeds"])
    todo = []
    for c in man["checkpoints"]:
        shard = sd / f"{c['index']:04d}.npz"
        if shard.exists():
            with np.load(shard, allow_pickle=False) as z:
                if str(z["rule_hash"]) == rh:
                    continue
        todo.append((str(cd / man["files"][c["group"]]["file"]), c["row"], c["index"], B["rule"], policies, budgets,
                     seeds, str(shard), rh))
    log = out_dir(cfg) / "partB" / "replay" / "replay.log"
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} start: {len(todo)} of {len(man['checkpoints'])} checkpoints "
                 f"to replay, rule {rh}, commit {_git('rev-parse', '--short', 'HEAD')}\n")
    t0 = time.time()
    n = int(workers or B.get("workers") or 8)
    done = 0

    def note() -> None:
        if done % 25 == 0 or done == len(todo):
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {done}/{len(todo)} ({time.time() - t0:.0f} s)\n")

    if n <= 1:  # in-process (tests, or a one-core machine)
        for a in todo:
            _replay_task(a)
            done += 1
            note()
        return sd
    with ProcessPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_replay_task, a) for a in todo]
        for fu in as_completed(futs):
            fu.result()
            done += 1
            note()
    return sd


# ============================================================================ Part B: the analysis
def _pct(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None}
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def summarize_group(dec: np.ndarray, used: np.ndarray, labels: np.ndarray) -> dict:
    """``dec``/``used``: [checkpoints, seeds] for one policy and budget. Per seed: the shares over the checkpoints;
    then the mean and the 2.5-97.5 % percentiles over the replay seeds."""
    harm, safe, bord = labels == "HARMFUL", labels == "SAFE", labels == "BORDERLINE"
    acc, rej, und = dec == 0, dec == 1, dec == 2
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"checkpoints": int(dec.shape[0]), "SAFE": int(safe.sum()), "BORDERLINE": int(bord.sum()),
               "HARMFUL": int(harm.sum()),
               "questions": _pct(used.mean(axis=0)), "accepted": _pct(acc.mean(axis=0)),
               "rejected": _pct(rej.mean(axis=0)), "undecided": _pct(und.mean(axis=0)),
               "false_accept_count": _pct(acc[harm].sum(axis=0)),
               "false_accept_rate": _pct(acc[harm].mean(axis=0) if harm.any() else np.full(dec.shape[1], np.nan)),
               "false_reject_count": _pct(rej[safe].sum(axis=0)),
               "false_reject_rate": _pct(rej[safe].mean(axis=0) if safe.any() else np.full(dec.shape[1], np.nan)),
               "accepted_borderline_rate": _pct(acc[bord].mean(axis=0) if bord.any() else np.full(dec.shape[1], np.nan)),
               "accepted_safe_rate": _pct(acc[safe].mean(axis=0) if safe.any() else np.full(dec.shape[1], np.nan))}
    return out


def analyze_b(cfg: dict) -> Path:
    B = _G(cfg)["part_b"]
    cd = out_dir(cfg) / "partB" / "cache"
    man = read_json(cd / "checkpoints.json")
    sd = out_dir(cfg) / "partB" / "replay" / "shards"
    rh = rule_hash(cfg)
    policies, budgets = list(B["policies"]), [int(b) for b in B["budgets"]]
    cks = man["checkpoints"]
    D, U, secs = [], [], 0.0
    for c in cks:
        with np.load(sd / f"{c['index']:04d}.npz", allow_pickle=False) as z:
            if str(z["rule_hash"]) != rh or int(z["index"]) != c["index"]:
                raise SystemExit(f"shard {c['index']}: written under another rule or index")
            D.append(z["decision"])
            U.append(z["used"])
            secs += float(z["seconds"])
    D, U = np.stack(D), np.stack(U)  # [K, P, B, S]
    labels = np.array([c["label"] for c in cks])
    groups = {"all": np.ones(len(cks), bool)}
    for st in sorted({c["study"] for c in cks}):
        groups[f"study:{st}"] = np.array([c["study"] == st for c in cks])
    for g in sorted({c["group"] for c in cks}):
        groups[g] = np.array([c["group"] == g for c in cks])
    res = {}
    for gname, m in groups.items():
        res[gname] = {}
        for pi, pol in enumerate(policies):
            for bi, bud in enumerate(budgets):
                res[gname][f"{pol}@{bud}"] = summarize_group(D[m, pi, bi, :], U[m, pi, bi, :], labels[m])
    R = {"label": label(cfg), "part": "B", "meta": _meta(), "rule": B["rule"], "rule_hash": rh, "policies": B["policies"],
         "budgets": budgets, "replay_seeds": int(B["replay_seeds"]), "labels": man["labels"], "by_model": man["by_model"],
         "checkpoints": len(cks), "replay_cpu_seconds": secs, "results": res,
         "interval": "2.5-97.5 % percentiles over the replay seeds (question orders) of each per-seed statistic"}
    od = out_dir(cfg) / "partB"
    atomic_write_json(od / "analysis.json", R)
    atomic_write_text(od / "analysis.md", render_b(R))
    return od / "analysis.json"


def _ci(d: dict, scale: float = 100.0, fmt: str = "{:.1f}") -> str:
    if d["mean"] is None:
        return "n/a"
    return f"{fmt.format(scale * d['mean'])} [{fmt.format(scale * d['lo'])}, {fmt.format(scale * d['hi'])}]"


def render_b(R: dict) -> str:
    L = ["# Proposal comparison, Part B: testing strategies at a fixed question budget", "", f"**{R['label']}.**", "",
         f"Checkpoints {R['checkpoints']}: SAFE {R['labels']['SAFE']}, BORDERLINE {R['labels']['BORDERLINE']}, "
         f"HARMFUL {R['labels']['HARMFUL']}. Replay seeds {R['replay_seeds']}; {R['interval']}.", ""]
    for gname, res in R["results"].items():
        L += [f"## {gname}", "",
              "| policy | budget | questions | accepted % | rejected % | undecided % | false accepts % of HARMFUL | false rejects % of SAFE |",
              "|---|---|---|---|---|---|---|---|"]
        for key, s in res.items():
            pol, bud = key.split("@")
            L.append(f"| {pol} | {int(bud):,} | {_ci(s['questions'], 1.0, '{:.0f}')} | {_ci(s['accepted'])} | {_ci(s['rejected'])} | "
                     f"{_ci(s['undecided'])} | {_ci(s['false_accept_rate'])} | {_ci(s['false_reject_rate'])} |")
        L.append("")
    return "\n".join(L) + "\n"
