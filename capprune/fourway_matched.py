"""Matched-sparsity follow-up to Part A of the proposal comparison (``capprune fourway-matched select|score|analyze``).

EXPLORATORY.  Question: at the same sparsity, does the LLM's choice of what to prune lose less than the heuristic's?

select   For each seed, the accepted checkpoints of arm E (heuristic + perplexity rollback, ``greedy_ppl``) are read
         from its journal.  For that seed's arm A (``llm_ppl``) and arm B (``llm_cap``) final checkpoints, the E
         checkpoint nearest in MLP sparsity is the primary match (ties: the earlier iteration; dense is not a
         candidate).  E's nearest checkpoints at or below and at or above are the secondary brackets (dense, with
         zero loss, when E has none below).  Selection uses sparsity only.  CPU, reads journals and summaries.
score    E's checkpoints are rebuilt from their stored masks (SHA-256 checked against the run's sidecar file, MLP
         sparsity checked against the journal) and scored on the held-out MMLU final split with the final audit's
         procedure: ``MMLUScorer``, ``final_eval`` shots / max_seq_len / max_batch_tokens, an empty batch store as the
         audits had, chunks of ``chunk_size`` items in data order, masked weights.  First a reproduction check: one
         audited final checkpoint is rescored on every held-out item, and dense on its first chunk, against the
         stored audits.  If any item differs, dense and the matched arms' finals are rescored too and used instead.
analyze  Largest category loss (dense minus pruned accuracy, points, as Part A) of each arm final minus that of its
         matched E checkpoint, paired by seed: a 95 % paired, category-stratified item bootstrap per seed and a
         95 % t interval over seeds (2 df); the sparsity of each.  Description only.

Outputs go to ``fourway_matched.out_dir`` only.  The Part A run folders are read, never written: masks and
checkpoint records are opened directly (no ``CheckpointStore``, which creates folders).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import resolve_path, run_id, runs_dir
from .proposal_compare import _meta, boot_worst_diff, category_losses, final_rows, sha256_file, t_interval, worst
from .utils.io import atomic_write_json, atomic_write_text, read_json
from .utils.log import get_logger

log = get_logger("fourway_matched")
ROLES = ("nearest", "lower", "upper")


def _M(cfg: dict) -> dict:
    return cfg["fourway_matched"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _M(cfg)["out_dir"])


def _target(cfg: dict) -> float:
    return float(cfg["matrix"]["targets"][0])


def source_root(cfg: dict) -> Path:
    """Where arm E and dense live (``fourway_matched.source_runs_dir``; default: experiment.runs_dir)."""
    M = _M(cfg)
    return resolve_path(cfg, M["source_runs_dir"]) if M.get("source_runs_dir") else runs_dir(cfg)


def arms_root(cfg: dict) -> Path:
    """Where the matched arms and the reproduction-check arm live (``fourway_matched.arms_runs_dir``; default:
    experiment.runs_dir)."""
    M = _M(cfg)
    return resolve_path(cfg, M["arms_runs_dir"]) if M.get("arms_runs_dir") else runs_dir(cfg)


# ============================================================================ select
def accepted_chain(rd: Path) -> list[dict]:
    """The run's accepted states in order (the last journal record of each iteration counts)."""
    last: dict[int, dict] = {}
    for line in (rd / "journal.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("type") == "iteration":
            last[int(r["iteration"])] = r
    return [{"iteration": k, "state_id": last[k]["trial_id"], "rho": float(last[k]["rho_after"])}
            for k in sorted(last) if last[k].get("gate_decision") == "accept"]


def match(chain: list[dict], rho: float) -> dict:
    """Primary: the nearest accepted state (ties: earlier iteration).  Brackets: nearest at or below (None = dense)
    and nearest at or above (None = none)."""
    if not chain:
        raise ValueError("the source run has no accepted state")
    nearest = min(chain, key=lambda a: (abs(a["rho"] - rho), a["iteration"]))
    below = [a for a in chain if a["rho"] <= rho]
    above = [a for a in chain if a["rho"] >= rho]
    lower = max(below, key=lambda a: (a["rho"], -a["iteration"])) if below else None
    upper = min(above, key=lambda a: (a["rho"], a["iteration"])) if above else None
    return {"nearest": nearest, "lower": lower, "upper": upper}


def final_state_id(rd: Path) -> str:
    latest = (rd / "ckpt" / "LATEST").read_text(encoding="utf-8").strip()
    return read_json(rd / "ckpt" / latest)["payload"]["state_id"]


def _state_name(seed: int, a: dict | None) -> str:
    return "dense" if a is None else f"E_s{seed}_it{a['iteration']:02d}"


def select(cfg: dict) -> Path:
    M = _M(cfg)
    root, aroot, tgt, src = source_root(cfg), arms_root(cfg), _target(cfg), M["source_arm"]
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    states: dict[str, dict] = {}
    seeds = []
    for s in [int(x) for x in M["seeds"]]:
        rd = root / run_id(src, tgt, s)
        chain = accepted_chain(rd)
        summ = read_json(rd / "final" / "summary.json")
        # the journal records rho_after rounded to 6 decimals (search/loop.py), hence the 1e-6 tolerance here and in score
        if abs(chain[-1]["rho"] - float(summ["achieved_sparsity"])) > 1e-6 or chain[-1]["state_id"] != final_state_id(rd):
            raise RuntimeError(f"{rd.name}: the journal's last accepted state is not the run's final state")
        entry = {"seed": s, "source_run": rd.name, "chain": chain, "arms": {}}
        for arm in M["matched_arms"]:
            ad = aroot / run_id(arm, tgt, s)
            rho = float(read_json(ad / "final" / "summary.json")["achieved_sparsity"])
            m = match(chain, rho)
            names = {"nearest": _state_name(s, m["nearest"]), "lower": _state_name(s, m["lower"]),
                     "upper": None if m["upper"] is None else _state_name(s, m["upper"])}
            if not M.get("secondary_brackets", True):
                m = {"nearest": m["nearest"], "lower": None, "upper": None}
                names.update(lower=None, upper=None)
            entry["arms"][arm] = {"run": ad.name, "state_id": final_state_id(ad), "rho": rho, **names}
            for role, a in m.items():
                if a is None:
                    continue
                name = _state_name(s, a)
                mp = rd / "masks" / f"{a['state_id']}.safetensors"
                st = states.setdefault(name, {"seed": s, "source_run": rd.name, **a, "mask": str(mp),
                                              "mask_sha256_recorded": mp.with_suffix(".sha256").read_text(encoding="utf-8").strip(),
                                              "roles": []})
                st["roles"].append(f"{arm}:{role}")
        seeds.append(entry)
    for st in states.values():
        st["primary"] = any(r.endswith(":nearest") for r in st["roles"])
    order = sorted(states, key=lambda n: (not states[n]["primary"], states[n]["seed"], states[n]["iteration"]))
    sel = {"label": M["label"], "meta": _meta(), "source_arm": src, "matched_arms": list(M["matched_arms"]),
           "source_runs_dir": str(root), "arms_runs_dir": str(aroot), "seeds": seeds, "states": states,
           "score_order": order}
    atomic_write_json(out / "selection.json", sel)
    return out / "selection.json"


# ============================================================================ score (GPU)
def score(cfg: dict) -> Path:
    import torch

    from .config import data_dir, run_config
    from .data.prepare import PreparedData
    from .eval.mmlu import MMLUScorer
    from .model import build_units, load_model, load_tokenizer, tokenizer_id
    from .pruning.masks import DenseStore, PruneState

    M = _M(cfg)
    od = out_dir(cfg)
    sd = od / "scores"
    sd.mkdir(parents=True, exist_ok=True)
    sel = read_json(od / "selection.json")
    root, aroot, tgt = source_root(cfg), arms_root(cfg), _target(cfg)
    rc = run_config(cfg, M["source_arm"], tgt, int(M["seeds"][0]))
    fe = rc["final_eval"]
    shots, max_len = int(fe.get("mmlu_shots", 5)), int(fe.get("max_seq_len", 4096))
    budget, chunk = int(fe.get("max_batch_tokens", 32768)), int(fe.get("chunk_size", 512))
    data = PreparedData(data_dir(rc), tokenizer_id(rc))
    rows = data.eval_sets(fe.get("split", "final"))[0]
    dense_pq = read_json(root / "dense" / "final" / "mmlu.json")["per_question"]
    if set(dense_pq) != {r["qid"] for r in rows}:
        raise RuntimeError("the held-out items differ from Part A's dense audit")
    t0 = time.perf_counter()
    tok = load_tokenizer(rc)
    model = load_model(rc)
    mode = rc["pruning"]["mode"]
    units = build_units(model, mode, rc["pruning"].get("eligible", []))
    dense_store = DenseStore(units)
    load_s = time.perf_counter() - t0
    log.info("model loaded in %.0f s on %s", load_s, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    def score_rows(rs: list[dict]) -> dict[str, bool]:
        sc = MMLUScorer(model, tok, data.mmlu_fewshot, shots, max_len, {}, "final_tokens", budget)
        res: dict[str, bool] = {}
        for i in range(0, len(rs), chunk):
            res.update({q: bool(r["correct"]) for q, r in sc.score(rs[i : i + chunk]).items()})
        return res

    def apply_mask(mask: Path, recorded_sha: str, rho: float) -> dict:
        got = sha256_file(mask)
        if got != recorded_sha:
            raise RuntimeError(f"{mask}: SHA-256 {got} != recorded {recorded_sha}")
        st = PruneState(units, mode)
        st.load(mask)
        sp = st.global_sparsity()
        if abs(sp - rho) > 1e-6:
            raise RuntimeError(f"{mask}: MLP sparsity {sp} != recorded {rho}")
        st.apply(dense_store)
        return {"mask_sha256": got, "mlp_sparsity": sp}

    def restore_dense() -> None:
        PruneState(units, mode).apply(dense_store)

    def spent() -> float:
        return sum(read_json(p).get("seconds", 0.0) for p in sd.glob("*.json"))

    def write(name: str, rec: dict) -> None:
        atomic_write_json(sd / f"{name}.json", rec, indent=None)

    # ---- reproduction check
    ck = M["check"]
    if not (sd / "_check.json").exists():
        t = time.perf_counter()
        restore_dense()
        n = int(ck["dense_items"])
        d = score_rows(rows[:n])
        ad = aroot / run_id(ck["arm"], tgt, int(ck["seed"]))
        sid = final_state_id(ad)
        mp = ad / "masks" / f"{sid}.safetensors"
        info = apply_mask(mp, mp.with_suffix(".sha256").read_text(encoding="utf-8").strip(),
                          float(read_json(ad / "final" / "summary.json")["achieved_sparsity"]))
        a = score_rows(rows)
        stored = read_json(ad / "final" / "mmlu.json")["per_question"]
        write("_check", {"dense_items": n, "dense_agree": sum(d[q] == bool(dense_pq[q]) for q in d),
                         "arm_run": ad.name, "arm_state_id": sid, **info, "arm_items": len(a),
                         "arm_agree": sum(a[q] == bool(stored[q]) for q in a),
                         "differing_items": sorted([q for q in a if a[q] != bool(stored[q])]
                                                   + [q for q in d if d[q] != bool(dense_pq[q])])[:50],
                         "seconds": time.perf_counter() - t + load_s})
    chk = read_json(sd / "_check.json")
    reproduced = chk["dense_agree"] == chk["dense_items"] and chk["arm_agree"] == chk["arm_items"]
    log.info("reproduction check: dense %d/%d, %s %d/%d", chk["dense_agree"], chk["dense_items"], chk["arm_run"],
             chk["arm_agree"], chk["arm_items"])

    # ---- the selected E checkpoints, primary matches first; then (only if the check failed) the arm finals and dense
    jobs = [(n, sel["states"][n]) for n in sel["score_order"]]
    if not reproduced:
        log.warning("the stored audits were not reproduced: dense and the matched arms' finals are rescored")
        jobs.append(("dense", None))
        for e in sel["seeds"]:
            for arm, a in e["arms"].items():
                ad = aroot / a["run"]
                mp = ad / "masks" / f"{a['state_id']}.safetensors"
                jobs.append((f"final_{arm}_s{e['seed']}", {"mask": str(mp), "rho": a["rho"], "primary": True,
                             "mask_sha256_recorded": mp.with_suffix(".sha256").read_text(encoding="utf-8").strip()}))
    limit = 3600.0 * float(M["gpu_hours_budget"])
    procedure = {"shots": shots, "max_seq_len": max_len, "max_batch_tokens": budget, "chunk_size": chunk,
                 "representation": "masked weights (dense * mask)", "batch_store": "empty, as the audits'"}
    reuse = resolve_path(cfg, M["reuse_scores_from"]) if M.get("reuse_scores_from") else None
    reuse_ok = False
    if reuse is not None and (reuse.parent / "score_record.json").exists():
        rr = read_json(reuse.parent / "score_record.json")
        reuse_ok = bool(rr.get("reproduced")) and rr.get("procedure") == procedure
    per = []
    for name, st in jobs:
        if (sd / f"{name}.json").exists():
            continue
        if reuse_ok and st is not None and (reuse / f"{name}.json").exists():
            old = read_json(reuse / f"{name}.json")
            if old.get("mask_sha256") == st["mask_sha256_recorded"] and "per_question" in old:
                log.info("reusing %s from %s (same mask, same procedure)", name, reuse)
                write(name, {**old, "seconds": 0.0, "reused_from": str(reuse / f"{name}.json"),
                             "original_seconds": old.get("seconds")})
                continue
        if st is not None and not st.get("primary", True) and per and spent() + sum(per) / len(per) > limit:
            log.warning("skipping secondary state %s: the 1-hour budget would be exceeded", name)
            write(name, {"skipped": "budget", "seconds": 0.0})
            continue
        t = time.perf_counter()
        if st is None:
            restore_dense()
            info = {"mlp_sparsity": 0.0}
        else:
            info = apply_mask(Path(st["mask"]), st["mask_sha256_recorded"], float(st["rho"]))
        log.info("scoring %s (MLP sparsity %.4f) on %d held-out items", name, info["mlp_sparsity"], len(rows))
        res = score_rows(rows)
        sec = time.perf_counter() - t
        per.append(sec)
        write(name, {"name": name, **info, "per_question": res, "overall": sum(res.values()) / len(res),
                     "n": len(res), "seconds": sec})
    restore_dense()
    rec = {"meta": _meta(), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "procedure": procedure, "reproduced": reproduced, "gpu_seconds": spent(),
           "reused": sorted(p.stem for p in sd.glob("*.json") if "reused_from" in read_json(p))}
    atomic_write_json(od / "score_record.json", rec)
    return od / "score_record.json"


# ============================================================================ analyze (CPU)
def analyze(cfg: dict, rows: list[dict] | None = None) -> Path:
    M = _M(cfg)
    od = out_dir(cfg)
    sd = od / "scores"
    sel = read_json(od / "selection.json")
    root, aroot = source_root(cfg), arms_root(cfg)
    rows = rows if rows is not None else final_rows(cfg)
    chk = read_json(sd / "_check.json")
    reproduced = chk["dense_agree"] == chk["dense_items"] and chk["arm_agree"] == chk["arm_items"]
    dense_pq = read_json(root / "dense" / "final" / "mmlu.json")["per_question"] if reproduced \
        else read_json(sd / "dense.json")["per_question"]
    B = M["bootstrap"]

    def arm_pq(arm: str, seed: int, run: str) -> dict:
        return read_json(aroot / run / "final" / "mmlu.json")["per_question"] if reproduced \
            else read_json(sd / f"final_{arm}_s{seed}.json")["per_question"]

    def state(name: str | None) -> dict | None:
        if name is None:
            return None
        if name == "dense":
            return {"name": "dense", "rho": 0.0, "pq": dense_pq, "worst_loss": 0.0, "worst_category": None,
                    "category_losses": {c: 0.0 for c in sorted({r["category"] for r in rows})}}
        p = sd / f"{name}.json"
        j = read_json(p) if p.exists() else {}
        if "per_question" not in j:
            return {"name": name, "rho": sel["states"][name]["rho"], "pq": None, "missing": j.get("skipped", "not scored")}
        cl = category_losses(rows, dense_pq, j["per_question"])
        wc, wl = worst(cl)
        return {"name": name, "rho": j.get("mlp_sparsity", sel["states"][name]["rho"]), "pq": j["per_question"], "worst_loss": wl,
                "worst_category": wc, "category_losses": cl, "iteration": sel["states"][name]["iteration"]}

    out: dict = {"label": M["label"], "meta": _meta(), "reproduction_check": chk, "reproduced": reproduced,
                 "source_arm": sel["source_arm"], "arms": {}}
    for arm in sel["matched_arms"]:
        per_seed, per_role = [], {r: [] for r in ROLES}
        for e in sel["seeds"]:
            s, a = int(e["seed"]), e["arms"][arm]
            apq = arm_pq(arm, s, a["run"])
            acl = category_losses(rows, dense_pq, apq)
            awc, awl = worst(acl)
            rec = {"seed": s, "arm": {"run": a["run"], "rho": a["rho"], "worst_loss": awl, "worst_category": awc,
                                      "category_losses": acl}}
            for role in ROLES:
                st = state(a.get(role))
                if st is None or st.get("pq") is None:
                    rec[role] = None if st is None else {"name": st["name"], "rho": st["rho"], "missing": st["missing"]}
                    continue
                ci = boot_worst_diff(rows, dense_pq, apq, st["pq"], int(B["resamples"]),
                                     int(B["seed"]) + 1000 * s + sum(map(ord, f"{arm}:{role}")))
                rec[role] = {"name": st["name"], "rho": st["rho"], "worst_loss": st["worst_loss"],
                             "worst_category": st["worst_category"], "category_losses": st["category_losses"],
                             "diff": awl - st["worst_loss"], "item_bootstrap_95": ci, "rho_gap": a["rho"] - st["rho"]}
                per_role[role].append(rec[role]["diff"])
            per_seed.append(rec)
        out["arms"][arm] = {"per_seed": per_seed,
                            "over_seeds": {role: t_interval(v) for role, v in per_role.items()},
                            "rho_gap_nearest": t_interval([p["nearest"]["rho_gap"] for p in per_seed if p.get("nearest")])}
    atomic_write_json(od / "analysis.json", out)
    atomic_write_text(od / "analysis.md", render(out))
    return od / "analysis.json"


def _f(x, fmt="{:+.2f}") -> str:
    return "n/a" if x is None else fmt.format(x)


def render(R: dict) -> str:
    c = R["reproduction_check"]
    L = ["# Part A follow-up: arm A and arm B against arm E at matched sparsity", "", f"**{R['label']}.**", "",
         f"Reproduction check: dense {c['dense_agree']}/{c['dense_items']} items, {c['arm_run']} "
         f"{c['arm_agree']}/{c['arm_items']} items agree with the stored audits"
         f" ({'stored audits used' if R['reproduced'] else 'rescored finals used'}).", ""]
    for arm, A in R["arms"].items():
        L += [f"## {arm} against {R['source_arm']}", "",
              "| seed | arm sparsity | arm largest loss | E state (role) | E sparsity | E largest loss | difference [item bootstrap 95 %] |",
              "|---|---|---|---|---|---|---|"]
        for p in A["per_seed"]:
            for role in ROLES:
                e = p.get(role)
                if e is None:
                    continue
                if "diff" not in e:
                    L.append(f"| {p['seed']} | | | {e['name']} ({role}) | {100 * e['rho']:.2f} % | {e['missing']} | |")
                    continue
                L.append(f"| {p['seed']} | {100 * p['arm']['rho']:.2f} % | {_f(p['arm']['worst_loss'])} ({p['arm']['worst_category']}) | "
                         f"{e['name']} ({role}) | {100 * e['rho']:.2f} % | {_f(e['worst_loss'])} ({e['worst_category'] or '-'}) | "
                         f"{_f(e['diff'])} [{_f(e['item_bootstrap_95']['lo'])}, {_f(e['item_bootstrap_95']['hi'])}] |")
        L += ["", "| role | mean difference over seeds [t 95 %] | n |", "|---|---|---|"]
        for role, t in A["over_seeds"].items():
            L.append(f"| {role} | {_f(t['mean'])} [{_f(t['lo'])}, {_f(t['hi'])}] | {t['n']} |")
        g = A["rho_gap_nearest"]
        L += ["", f"Sparsity gap, arm minus nearest E state: {_f(None if g['mean'] is None else 100 * g['mean'])} points "
                  f"(mean over seeds).", ""]
    return "\n".join(L) + "\n"
