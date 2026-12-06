"""Allocation headroom: the CPU phases (docs/allocation_headroom_plan.md). EXPLORATORY.

* ``attainability``  A3's table and A4: the paired-bootstrap standard error of D for uniform 32.5 % against uniform 35 %
                     on the SEARCH half, and the observed values of D that would give each verdict.
* ``select``         B4: the five best trials, uniform and the best fixed candidate rescored with seeds 1 and 2; the
                     lowest three-seed worst-category soft loss is selected; ``selection.json`` and its hash.
* ``analyze``        C: the verdict and every descriptive comparison, from the GATE half.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import allocation_headroom as ah
from .confirmatory import CATS
from .utils.io import atomic_write_json, atomic_write_text, read_json, sha256_file

LABEL = ah.LABEL
Z95 = 1.959964


# ============================================================================ per-item losses
def item_losses(cfg: dict, half: str, eid: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """(result, categories, per-item hard loss, per-item soft loss) against the dense answers of the card that ran it."""
    r, a = ah.load_result(cfg, half, eid, arrays=True)
    _, d = ah.load_dense(cfg, half, r["card"]["uuid"])
    if not np.array_equal(a["qids"], d["qids"]):
        raise SystemExit(f"{eid}: items differ from the dense record")
    return r, a["category"], d["correct"].astype(float) - a["correct"].astype(float), d["soft"] - a["soft"]


def model_losses(cfg: dict, half: str, ids: list[str]) -> dict:
    """Per seed (in ``ids`` order): the result, the per-item hard and soft losses; and the seed-mean category losses."""
    rs, hard, soft, cats = [], [], [], None
    for eid in ids:
        r, c, h, s = item_losses(cfg, half, eid)
        if cats is not None and not np.array_equal(c, cats):
            raise SystemExit("item order differs between evaluations")
        cats = c
        rs.append(r)
        hard.append(h)
        soft.append(s)
    per_seed_h = [{c: float(h[cats == c].mean()) for c in CATS} for h in hard]
    per_seed_s = [{c: float(s[cats == c].mean()) for c in CATS} for s in soft]
    wh, ch, mh = ah.seed_mean_worst(per_seed_h)
    ws, cs, ms = ah.seed_mean_worst(per_seed_s)
    return {"ids": ids, "results": rs, "cats": cats, "hard": hard, "soft": soft, "per_seed_hard": per_seed_h,
            "per_seed_soft": per_seed_s, "worst": wh, "worst_category": ch, "category_loss": mh, "worst_soft": ws,
            "worst_soft_category": cs, "category_soft_loss": ms, "avg4": float(np.mean(list(mh.values()))),
            "avg4_soft": float(np.mean(list(ms.values()))),
            "ppl": [r["ppl"] for r in rs], "cards": [r["card"]["index"] for r in rs]}


def _brief(m: dict) -> dict:
    return {k: m[k] for k in ("ids", "per_seed_hard", "per_seed_soft", "worst", "worst_category", "category_loss",
                              "worst_soft", "worst_soft_category", "category_soft_loss", "avg4", "avg4_soft", "ppl", "cards")}


def gpu_hours(cfg: dict) -> dict:
    """Per card: the sum over launches of each worker's wall time (the last record of each launch), by phase."""
    p = ah.out_dir(cfg) / "gpu_time.jsonl"
    if not p.exists():
        return {}
    last: dict = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r["launch"], r["phase"], r["card"])] = r
    out: dict = {}
    for (launch, phase, card), r in last.items():
        c = out.setdefault(str(card), {"uuid": r["uuid"], "hours": 0.0, "by_phase": {}})
        c["hours"] += r["seconds"] / 3600
        c["by_phase"][phase] = c["by_phase"].get(phase, 0.0) + r["seconds"] / 3600
    out["total_hours"] = sum(v["hours"] for k, v in out.items() if k != "total_hours")
    return out


# ============================================================================ A3 + A4
def attainability(cfg: dict) -> Path:
    A = ah._A(cfg)
    seeds = [int(s) for s in A["seeds"]]
    table = []
    for x in A["reference_levels"]:
        m = model_losses(cfg, "search", [ah.uniform_id(s, x) for s in seeds])
        table.append({"level": float(x), **_brief(m),
                      "seconds": [r["seconds"] for r in m["results"]],
                      "zeroed": m["results"][0]["zeroed"], "share_of_all": m["results"][0]["share_of_all"],
                      "mask_hashes": [r["mask_hash"] for r in m["results"]]})
    ref = model_losses(cfg, "search", [ah.uniform_id(s, 0.35) for s in seeds])
    alt = model_losses(cfg, "search", [ah.uniform_id(s, 0.325) for s in seeds])
    B = A["bootstrap"]
    b = ah.bootstrap_D(ref["cats"], ref["hard"], alt["hard"], int(B["resamples"]), int(B["seed"]))
    se = b["se"]
    go_min, nogo = float(A["verdict"]["go_min"]), float(A["verdict"]["nogo_upper"])
    go_needs = max(go_min, Z95 * se)
    rule = {"se": se, "z": Z95,
            "GO": f"observed D >= {100 * go_needs:.2f} points (D >= {100 * go_min:.1f} and the interval's lower end above "
                  f"0, about D > 1.96 x SE = {100 * Z95 * se:.2f}), and D > 0 in each seed",
            "NO-GO": f"observed D < {100 * (nogo - Z95 * se):.2f} points (the interval's upper end below "
                     f"{100 * nogo:.1f}, about D + 1.96 x SE < {100 * nogo:.1f})",
            "INCONCLUSIVE": "anything else",
            "go_needs_D_points": 100 * go_needs, "nogo_below_D_points": 100 * (nogo - Z95 * se),
            "stop": go_needs > float(A["verdict"]["max_go_needs"])}
    secs = [sum(v for v in s.values() if v) for row in table for s in row["seconds"]]
    res = {"label": LABEL, "reference": table, "proxy": {"ref": "uniform 35 %", "sel": "uniform 32.5 %", **b},
           "rule": rule, "seconds_per_evaluation": {"mean": float(np.mean(secs)), "min": float(np.min(secs)),
                                                    "max": float(np.max(secs))},
           "gpu_hours_so_far": gpu_hours(cfg), "meta": ah._meta()}
    p = ah.out_dir(cfg) / "attainability" / "attainability.json"
    atomic_write_json(p, res)
    if rule["stop"]:
        raise SystemExit(f"GO would need an observed D of {100 * go_needs:.2f} points, above "
                         f"{100 * float(A['verdict']['max_go_needs']):.1f}: stop and report")
    return p


# ============================================================================ B4
def _candidate_ids(name: str, kind_ids: dict) -> list[str]:
    return kind_ids[name]


def select(cfg: dict) -> Path:
    A = ah._A(cfg)
    ah.plan_record(cfg)
    rc_ = ah.rescore_candidates(cfg)
    for sp in ah.rescore_specs(cfg):
        if not ah.is_done(cfg, "search", sp["id"]):
            raise SystemExit(f"{sp['id']} is not done: run the rescore phase first")
    bf = rc_["best_fixed"]
    entries = [("uniform", "uniform", None, [ah.uniform_id(s) for s in (0, 1, 2)], 0, 0)]
    entries.append((bf, "owl" if bf == "owl" else "family", None if bf == "owl" else list(ah.fixed_theta(bf)),
                    [f"fix-{bf}-s0", f"re-{bf}-s1", f"re-{bf}-s2"], 1, 0))
    for t in rc_["trials"]:
        th = read_json(ah.out_dir(cfg) / "search" / "proposals" / f"T{t:03d}.json")["theta"]
        entries.append((f"T{t:03d}", "family", th, [f"T{t:03d}", f"re-T{t:03d}-s1", f"re-T{t:03d}-s2"], 2, t))
    table = []
    for name, kind, theta, ids, pri, t in entries:
        m = model_losses(cfg, "search", ids)
        table.append({"name": name, "kind": kind, "theta": theta, "priority": [pri, t], **_brief(m)})
    best = min(table, key=lambda e: (e["worst_soft"], e["priority"]))
    sel = {"label": LABEL, "rule": "lowest three-seed worst-category soft loss (each category's soft loss averaged over "
                                   "seeds 0, 1, 2, then the largest), SEARCH half; ties: uniform, then the fixed "
                                   "candidate, then the lower trial",
           "selected": {k: best[k] for k in ("name", "kind", "theta", "worst_soft", "worst_soft_category",
                                             "category_soft_loss", "worst", "worst_category")},
           "best_fixed": {"name": bf, "kind": "owl" if bf == "owl" else "family",
                          "theta": None if bf == "owl" else list(ah.fixed_theta(bf)),
                          "seed0_objective": rc_["fixed_objectives"][bf]},
           "candidates": [{k: e[k] for k in ("name", "kind", "theta", "ids", "worst_soft", "worst_soft_category",
                                             "category_soft_loss", "worst", "per_seed_soft")} for e in table],
           "fixed_objectives": rc_["fixed_objectives"], "top_trials": rc_["trials"],
           "verdict_if_uniform": "NO-GO (B5): the GATE half stays unread",
           "plan": ah.plan_record(cfg)}
    if best["kind"] == "family":
        sel["selected"]["description"] = describe(best["theta"], cfg)
    od = ah.out_dir(cfg) / "selection"
    atomic_write_json(od / "selection.json", sel)
    repo = ah.selection_repo_path(cfg)
    repo.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(od / "selection.json", repo)
    (od / "selection.sha256").write_text(f"{sha256_file(repo)}  {repo.name}\n", encoding="utf-8")
    return repo


def describe(theta, cfg: dict | None = None, n_layers: int = 36) -> dict:
    """The selected setting in plain numbers: the depth offset at each knot and each type's offset, in points, before
    the shift to the uniform count."""
    t = np.asarray(theta, float)
    return {"knot_layers": [float(x) for x in ah.knot_positions(n_layers)],
            "depth_offsets_points": [round(100 * float(x), 2) for x in t[:ah.N_KNOTS]],
            "type_offsets_points": {k: round(100 * float(v), 2) for k, v in zip(ah.KINDS, t[ah.N_KNOTS:])}}


# ============================================================================ C: ridge (does a predictor have anything to learn?)
def _ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    ym = y.mean()
    beta = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - ym))
    return lambda Z: ((Z - mu) / sd) @ beta + ym


def ridge_cv(X: np.ndarray, Y: dict[str, np.ndarray], folds: int, seed: int, alphas) -> dict:
    """5-fold cross-validated ridge from the settings to each target; the penalty is chosen inside each training fold by
    an inner 4-fold split. Out-of-fold R^2 against the overall mean (0 = no better than predicting the mean)."""
    n = X.shape[0]
    perm = np.random.default_rng(int(seed)).permutation(n)
    fold = np.empty(n, int)
    fold[perm] = np.arange(n) % folds
    out = {}
    for name, y in Y.items():
        pred = np.zeros(n)
        chosen = []
        for f in range(folds):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            inner = np.arange(len(tr)) % 4
            best, best_a = None, None
            for a in alphas:
                err = 0.0
                for g in range(4):
                    itr, ite = tr[inner != g], tr[inner == g]
                    err += float(((_ridge_fit(X[itr], y[itr], a)(X[ite]) - y[ite]) ** 2).sum())
                if best is None or err < best:
                    best, best_a = err, a
            chosen.append(best_a)
            pred[te] = _ridge_fit(X[tr], y[tr], best_a)(X[te])
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float(((pred - y) ** 2).sum()) / sst if sst > 0 else float("nan")
        rho = float(np.corrcoef(np.argsort(np.argsort(pred)), np.argsort(np.argsort(y)))[0, 1])
        out[name] = {"r2_out_of_fold": r2, "spearman_out_of_fold": rho, "alphas_chosen": [float(a) for a in chosen],
                     "target_sd_points": 100 * float(y.std()), "rmse_points": 100 * float(np.sqrt(((pred - y) ** 2).mean()))}
    return out


def search_ridge(cfg: dict) -> dict:
    A = ah._A(cfg)
    rows = []
    for t in range(1, int(A["search"]["trials"]) + 1):
        r = ah.load_result(cfg, "search", f"T{t:03d}")
        rows.append((r["spec"]["theta"], r["soft_loss"], r["worst_soft"]))
    X = np.array([r[0] for r in rows], float)
    Y = {c: np.array([r[1][c] for r in rows]) for c in CATS}
    Y["worst"] = np.array([r[2] for r in rows])
    R = A["ridge"]
    return {"n_trials": len(rows), "features": "the 13 canonical settings (6 depth knots, 7 type offsets)",
            "targets": "per-category soft loss and the worst-category soft loss, seed 0, SEARCH half",
            **ridge_cv(X, Y, int(R["folds"]), int(R["seed"]), R["alphas"])}


# ============================================================================ C: the verdict
def analyze(cfg: dict) -> Path:
    A = ah._A(cfg)
    od = ah.out_dir(cfg)
    sel = read_json(ah.selection_repo_path(cfg))
    seeds = [int(s) for s in A["seeds"]]
    B = A["bootstrap"]
    res = {"label": LABEL, "selection": sel, "gpu_hours": gpu_hours(cfg),
           "attainability": read_json(od / "attainability" / "attainability.json")}
    try:
        res["ridge"] = search_ridge(cfg)
    except Exception as e:  # noqa: BLE001
        res["ridge"] = {"error": str(e)}
    if sel["selected"]["name"] == "uniform":
        res["verdict"] = "NO-GO"
        res["verdict_reason"] = "B5: the selected allocation is uniform; the GATE half stays unread"
        atomic_write_json(od / "analysis" / "analysis.json", {**res, "meta": ah._meta()})
        atomic_write_text(od / "analysis" / "analysis.md", render(res))
        return od / "analysis" / "analysis.md"
    rec = ah.selection_record(cfg)
    bf = sel["best_fixed"]["name"]
    M = {}
    for x in A["gate_uniform_levels"]:
        M[f"u{ah.lname(x)}"] = model_losses(cfg, "gate", [f"gate-u{ah.lname(x)}-s{s}" for s in seeds])
    M["sel35"] = model_losses(cfg, "gate", [f"gate-sel35-s{s}" for s in seeds])
    M["sel37.5"] = model_losses(cfg, "gate", [f"gate-sel37.5-s{s}" for s in seeds])
    M[f"fix-{bf}"] = model_losses(cfg, "gate", [f"gate-fix-{bf}-s{s}" for s in seeds])
    cats = M["sel35"]["cats"]

    def bs(ref, s_, kind="hard", stat="worst"):
        return ah.bootstrap_D(cats, M[ref][kind], M[s_][kind], int(B["resamples"]), int(B["seed"]), stat)

    D = bs("u35.0", "sel35")
    v = ah.verdict(D, float(A["verdict"]["go_min"]), float(A["verdict"]["nogo_upper"]))
    res.update({"verdict": v, "D": D, "selection_record": {k: rec[k] for k in ("selection", "selection_commit", "selection_sha256")},
                "models": {k: _brief(m) for k, m in M.items()},
                "dense": {str(c): ah.load_dense(cfg, "gate", u)[0] for c, u in ah.card_uuids().items()
                          if (od / "dense" / "gate" / f"card-{u[:12]}.json").exists()},
                "descriptive": {
                    "D_soft": bs("u35.0", "sel35", "soft"),
                    "D_avg4": bs("u35.0", "sel35", "hard", "avg4"),
                    "D_avg4_soft": bs("u35.0", "sel35", "soft", "avg4"),
                    "sel35_vs_u32.5": bs("u32.5", "sel35"),
                    "sel35_vs_best_fixed": bs(f"fix-{bf}", "sel35"),
                    "transfer_37.5": bs("u37.5", "sel37.5"),
                    "transfer_37.5_soft": bs("u37.5", "sel37.5", "soft"),
                    "best_fixed_vs_u35": bs("u35.0", f"fix-{bf}")},
                "gate_reads": [json.loads(x) for x in (od / "gate" / "reads.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]})
    res["meta"] = ah._meta()
    atomic_write_json(od / "analysis" / "analysis.json", res)
    atomic_write_text(od / "analysis" / "analysis.md", render(res))
    return od / "analysis" / "analysis.md"


def render(R: dict) -> str:
    pt = lambda v: "n/a" if v is None else f"{100 * v:+.2f}"  # noqa: E731
    L = ["# Allocation headroom: analysis", "", f"**{R['label']}.** Nothing here is a certified result.", "",
         f"**Verdict: {R['verdict']}**", ""]
    if "D" not in R:
        L += [R.get("verdict_reason", ""), ""]
    else:
        D = R["D"]
        L += [f"D = {pt(D['D'])} points, 95 % interval [{pt(D['ci95'][0])}, {pt(D['ci95'][1])}], per seed "
              + ", ".join(pt(x) for x in D["D_per_seed"]), "",
              "| model | " + " | ".join(CATS) + " | worst | worst (soft) | avg4 | ppl (seeds) |", "|---|" + "---|" * (len(CATS) + 4)]
        for k, m in R["models"].items():
            L.append(f"| {k} | " + " | ".join(pt(m["category_loss"][c]) for c in CATS)
                     + f" | {pt(m['worst'])} ({m['worst_category']}) | {pt(m['worst_soft'])} | {pt(m['avg4'])} | "
                     + ", ".join(f"{p:.2f}" for p in m["ppl"]) + " |")
        L += ["", "| comparison | D | 95 % interval | per seed |", "|---|---|---|---|"]
        for k, b in R["descriptive"].items():
            L.append(f"| {k} | {pt(b['D'])} | [{pt(b['ci95'][0])}, {pt(b['ci95'][1])}] | " + ", ".join(pt(x) for x in b["D_per_seed"]) + " |")
    rg = R.get("ridge") or {}
    if "error" not in rg and rg:
        L += ["", "Ridge (5-fold, nested penalty), settings -> soft loss, out-of-fold:", "", "| target | R^2 | Spearman | sd (points) | rmse (points) |",
              "|---|---|---|---|---|"]
        for c in list(CATS) + ["worst"]:
            v = rg[c]
            L.append(f"| {c} | {v['r2_out_of_fold']:.3f} | {v['spearman_out_of_fold']:.3f} | {v['target_sd_points']:.2f} | {v['rmse_points']:.2f} |")
    gh = R.get("gpu_hours") or {}
    L += ["", "GPU hours: " + ", ".join(f"card {k} {v['hours']:.2f}" for k, v in gh.items() if k != "total_hours")
          + (f"; total {gh['total_hours']:.2f}" if gh else "")]
    return "\n".join(L) + "\n"
