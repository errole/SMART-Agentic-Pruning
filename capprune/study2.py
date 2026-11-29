"""Study 2 (docs/study2_plan.md, registered): the phases before confirmation. None of them reads a sealed item.

``capprune study2 <phase>``:

* ``calibration --model K``  (CPU) each model's 384-window C4 pool: the prepared data folder's 256-window pool continued
                             with the same generator (its first 256 windows are checked byte-identical), and the windows
                             of calibration seeds 0, 1, 2 (plan section 3).
* ``tokens``                 (CPU) 0-shot and 5-shot prompt lengths, counted with the scorer's own encoding on each
                             model's screening pool and gate pool (never the sealed set), and the sealed set's expected
                             token totals from its registered composition.
* ``cost``                   (CPU) the core study's GPU hours from the token counts and the measured rates; refuses to go
                             on (exit) if they exceed ``study2.gpu_hours_cap``.
* ``freeze --model K``       (GPU) every level of every seed pruned from the dense weights (one resident copy, restored
                             from disk, cached Wanda); mask hash, accounting, C4 validation perplexity, peak memory.
                             Requires the plan committed with every registration hash and the model's admissibility.
* ``freeze-list``            (CPU) the freeze list of all models, its SHA-256, and the Qwen3-8B seed-0 check against the
                             feasibility run's mask hashes.

Confirmation, the analysis and arm A are added after the go-ahead; their registered rules (arm A's matched
checkpoints, H1-H4) are the pure functions at the end of this module.
"""
from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path

import numpy as np

from . import unstructured_feasibility as uf
from .config import data_dir, deep_merge, load_config, resolve_path
from .confirmatory import CATS, _git, _read_jsonl
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("study2")
REPO = Path(__file__).resolve().parents[1]
LABEL = "study 2 (registered plan docs/study2_plan.md)"


def _S(cfg: dict) -> dict:
    return cfg["study2"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _S(cfg)["out_dir"])


def level_name(s: float) -> str:
    """One decimal: s05.0, s17.5, s40.0 (unstructured_feasibility.level_name rounds 17.5 to s18)."""
    return f"s{100 * float(s):04.1f}"


def model_keys(cfg: dict) -> list[str]:
    return list(_S(cfg)["models"])


def model_rc(cfg: dict, key: str) -> dict:
    """The model's confirmatory config (pin, data folder, registration, weight hashes) with study 2's pruning rules."""
    if key not in _S(cfg)["models"]:
        raise SystemExit(f"--model must be one of {model_keys(cfg)}")
    rc = load_config(str(REPO / _S(cfg)["models"][key]["config"]))
    return deep_merge(rc, {"pruning": cfg["pruning"], "testing": cfg["testing"]})


def _M(rc: dict) -> dict:
    return {"model": rc["model"], "model_files": rc["confirmatory"]["model_files"]}


def registration_path(rc: dict) -> Path:
    return resolve_path(rc, rc["confirmatory"]["out_dir"]) / "registration.json"


def _meta() -> dict:
    return uf._meta()


def require_registered_plan(cfg: dict) -> dict:
    """The plan must be committed, unchanged, and record the first 16 hex digits of every model's registration."""
    pf = resolve_path(cfg, _S(cfg)["plan_file"])
    rel = pf.resolve().relative_to(REPO).as_posix()
    if not re.fullmatch(r"[0-9a-f]{40}", _git("log", "-1", "--format=%H", "--", rel)) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"commit {rel} (unchanged) first")
    text = pf.read_text(encoding="utf-8")
    out = {}
    for key in model_keys(cfg):
        rp = registration_path(model_rc(cfg, key))
        if not rp.exists():
            raise SystemExit(f"{key} is not sealed ({rp})")
        h = sha256_file(rp)
        if h[:16] not in text:
            raise SystemExit(f"the plan does not record {key}'s registration hash ({h[:16]})")
        out[key] = h
    return {"plan": rel, "plan_commit": _git("log", "-1", "--format=%H", "--", rel), "registrations": out}


# ============================================================================ calibration seeds (plan section 3)
def calibration_indices(pool_size: int, seed: int, n: int) -> list[int]:
    """= ``PreparedData.calibration_indices`` (the feasibility rule)."""
    rng = np.random.default_rng([int(seed), 7_919])
    return sorted(rng.choice(pool_size, size=n, replace=False).tolist())


def seed_windows(base_pool: int, extended_pool: int, n: int, split_seed: int) -> dict[int, list[int]]:
    """Seed 0: the feasibility windows, ``calibration_indices(0, n)`` over the base pool. Seeds 1 and 2: the extended
    pool's other windows, permuted with ``default_rng([split_seed, 7919])``; seed 1 takes the first n, seed 2 the next n.
    The three sets are disjoint."""
    s0 = calibration_indices(base_pool, 0, n)
    rest = np.array(sorted(set(range(extended_pool)) - set(s0)))
    if len(rest) < 2 * n:
        raise ValueError("the extended pool is too small for two more disjoint seeds")
    perm = np.random.default_rng([int(split_seed), 7_919]).permutation(rest)
    return {0: s0, 1: sorted(int(x) for x in perm[:n]), 2: sorted(int(x) for x in perm[n : 2 * n])}


def calibration(cfg: dict, key: str) -> Path:
    import hashlib

    import torch
    from safetensors.torch import load_file

    from .data.prepare import _calibration_pool, _hf_load, _save_tokens
    from .model import load_tokenizer, tokenizer_id

    rc = model_rc(cfg, key)
    C = _S(cfg)["calibration"]
    dd = data_dir(rc)
    man = read_json(dd / "manifest.json")
    f = dd / "calibration_pool.safetensors"
    if sha256_file(f) != man["files"]["calibration_pool.safetensors"]["sha256"]:
        raise SystemExit(f"{f} differs from its manifest")
    base = load_file(str(f))["tokens"]
    nb, ne, n = int(C["base_pool"]), int(C["extended_pool"]), int(C["windows"])
    if base.shape[0] != nb:
        raise SystemExit(f"{f}: {base.shape[0]} windows, expected {nb}")
    cal = rc["data"]["calibration"]
    c4 = _hf_load(cal.get("dataset", "allenai/c4"), None, "train", cal.get("revision"),
                  data_files={"train": cal.get("file", "en/c4-train.00000-of-01024.json.gz")})
    t0 = time.time()
    ext = _calibration_pool(len(c4), lambda i: c4[i]["text"], load_tokenizer(rc), ne, int(cal["seq_len"]),
                            int(rc["data"].get("seed", 1234)))
    prefix_equal = bool(torch.equal(ext[:nb].to(base.dtype), base))
    od = out_dir(cfg) / key / "calibration"
    od.mkdir(parents=True, exist_ok=True)
    rec = {"model": key, "tokenizer_id": tokenizer_id(rc), "base_pool": {"path": str(f), "sha256": sha256_file(f), "windows": nb},
           "prefix_equal": prefix_equal, "generator": {"function": "data.prepare._calibration_pool", "seed": int(rc["data"].get("seed", 1234)),
                                                        "source": {k: cal.get(k) for k in ("dataset", "file", "revision")},
                                                        "seq_len": int(cal["seq_len"])}}
    if not prefix_equal:
        rec["decision"] = "the continued pool changes the base windows: keep the current scheme (overlapping seeds)"
        atomic_write_json(od / "calibration.json", {**rec, "meta": _meta()})
        raise SystemExit(f"{key}: the extended pool's first {nb} windows differ from the prepared pool; stop")
    ep = od / f"calibration_pool_{ne}.safetensors"
    _save_tokens(ep, ext.to(base.dtype))
    seeds = seed_windows(nb, ne, n, int(C["split_seed"]))
    sets = [set(v) for v in seeds.values()]
    disjoint = all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])
    ext_l = ext.long()
    rec.update({"extended_pool": {"path": str(ep), "sha256": sha256_file(ep), "windows": ne},
                "seeds": {str(s): {"indices": idx, "windows_sha256": hashlib.sha256(ext_l[idx].numpy().tobytes()).hexdigest()}
                          for s, idx in seeds.items()},
                "disjoint": disjoint, "split_seed": int(C["split_seed"]), "seconds": time.time() - t0})
    fz = _S(cfg).get("feasibility_check") or {}
    if key == fz.get("model"):
        rec["seed0_equals_feasibility"] = seeds[0] == read_json(resolve_path(cfg, fz["dir"]) / "dense.json")["calibration"]["indices"]
    rec["meta"] = _meta()
    atomic_write_json(od / "calibration.json", rec)
    return od / "calibration.json"


def load_calibration(cfg: dict, key: str):
    """(extended pool, {seed: indices}, record) with every hash checked."""
    from safetensors.torch import load_file

    p = out_dir(cfg) / key / "calibration" / "calibration.json"
    rec = read_json(p)
    ep = Path(rec["extended_pool"]["path"])
    if not rec["prefix_equal"] or not rec["disjoint"] or sha256_file(ep) != rec["extended_pool"]["sha256"]:
        raise SystemExit(f"{key}: the calibration record does not verify")
    pool = load_file(str(ep))["tokens"].long()
    return pool, {int(s): v["indices"] for s, v in rec["seeds"].items()}, rec, sha256_file(p)


# ============================================================================ tokens and cost (plan section 9)
def _encoder(tok, fewshot: list[dict], shots: int, max_len: int):
    from .eval.mmlu import MMLUScorer

    sc = MMLUScorer.__new__(MMLUScorer)  # the scorer's own encode (exemplars dropped only above max_len), no model
    sc.tok, sc.shots, sc.max_len = tok, shots, max_len
    sc.fewshot = {}
    for e in fewshot:
        sc.fewshot.setdefault(e["subject"], []).append(e)
    return sc


def tokens(cfg: dict) -> Path:
    from .data.prepare import PreparedData
    from .gradient_live import screening_split
    from .model import load_tokenizer, tokenizer_id

    T = _S(cfg)["tokens"]
    res = {"label": LABEL, "note": "counted on each model's screening and gate pools with the scorer's encoding; the "
                                   "sealed set is never read: its totals are its registered per-category, per-source "
                                   "counts times the screening pool's mean length in that cell", "models": {}}
    for key in model_keys(cfg):
        rc = model_rc(cfg, key)
        dd = data_dir(rc)
        reg = read_json(registration_path(rc))
        if sha256_file(dd / "mmlu_probe.jsonl") != reg["files"]["screening_pool"]["sha256"]:
            raise SystemExit(f"{key}: the screening pool differs from the registration")
        pool = _read_jsonl(dd / "mmlu_probe.jsonl")
        fewshot = _read_jsonl(dd / "mmlu_fewshot.jsonl")
        tok = load_tokenizer(rc)
        gate = {r["qid"] for r in screening_split(rc, PreparedData(dd, tokenizer_id(rc)))["gate"]}
        m = {"items_counted": len(pool), "shots": {}}
        for shots in T["shots"]:
            enc = _encoder(tok, fewshot, int(shots), int(rc["model"].get("max_seq_len", 2048)))
            lens = {r["qid"]: len(enc.encode(r)) for r in pool}
            cell: dict[str, dict[str, list[int]]] = {}
            for r in pool:
                cell.setdefault(r["category"], {}).setdefault(r["source"], []).append(lens[r["qid"]])
            sealed = 0.0
            for c in CATS:
                for src, nsrc in reg["allocation"][c]["by_source"].items():
                    if nsrc:
                        sealed += int(nsrc) * float(np.mean(cell[c][src]))
            ex = [min(int(shots), len(enc.fewshot.get(r["subject"], []))) for r in pool]
            m["shots"][str(shots)] = {"pool_mean": float(np.mean(list(lens.values()))),
                                      "gate_tokens": int(sum(lens[q] for q in gate)), "gate_items": len(gate),
                                      "sealed_items": int(reg["sets"]["confirmation"]["n"]),
                                      "sealed_tokens_expected": sealed,
                                      "items_with_fewer_exemplars": int(sum(1 for e in ex if e < int(shots))),
                                      "by_cell_mean": {c: {s: float(np.mean(v)) for s, v in d.items()} for c, d in cell.items()}}
        fz = _S(cfg).get("feasibility_check") or {}
        if key == fz.get("model"):  # the measured throughput of the feasibility run (0-shot, the same scorer)
            es = _read_jsonl(resolve_path(cfg, fz["dir"]) / "eval" / "items.jsonl")
            enc = _encoder(tok, fewshot, 0, int(rc["model"].get("max_seq_len", 2048)))
            m["feasibility_eval_tokens_0shot"] = int(sum(len(enc.encode(r)) for r in es))
            m["feasibility_eval_items"] = len(es)
        res["models"][key] = m
    res["meta"] = _meta()
    atomic_write_json(out_dir(cfg) / "tokens.json", res)
    return out_dir(cfg) / "tokens.json"


def cost(cfg: dict) -> Path:
    """Core-study GPU hours: per model, dense 0-shot on the sealed set, 3 seeds x 12 levels (restore, prune, 0-shot
    scoring, C4 perplexity), and S3 (5-shot: dense + the 3 claims). Scoring time = tokens x seconds per token, measured
    from admissibility (gate pool, 0-shot) where it exists, else scaled from the Qwen3-8B feasibility rate by prunable
    parameters. Prune / perplexity / restore times: the freeze records where they exist, else the groundwork rates."""
    K = _S(cfg)["cost"]
    tk = read_json(out_dir(cfg) / "tokens.json")["models"]
    fz = _S(cfg)["feasibility_check"]
    f8 = tk[fz["model"]]
    rs = [read_json(p) for p in sorted((resolve_path(cfg, fz["dir"]) / "levels").glob("*/result.json"))]
    # seconds per token of the identical-batch scorer (batches of 100), measured on Qwen3-8B in the feasibility run
    s8 = float(np.mean([r["seconds"]["score"] for r in rs])) / f8["feasibility_eval_tokens_0shot"]

    def adm_rate(k):  # admissibility's own scorer (one global sort): used only as a ratio between models
        ap = registration_path(model_rc(cfg, k)).parent / "admissibility.json"
        return float(read_json(ap)["seconds"]) / tk[k]["shots"]["0"]["gate_tokens"] if ap.exists() else None
    n_levels, n_seeds = len(_S(cfg)["levels"]), len(_S(cfg)["seeds"])
    res = {"label": LABEL, "cap_hours": float(_S(cfg)["gpu_hours_cap"]), "models": {}}
    total = 0.0
    for key in model_keys(cfg):
        rc = model_rc(cfg, key)
        adm_p = registration_path(rc).parent / "admissibility.json"
        prunable = int(K["prunable_parameters"][key])
        t0 = tk[key]["shots"]["0"]
        if adm_p.exists() and adm_rate(fz["model"]):
            adm = read_json(adm_p)
            sp = s8 * adm_rate(key) / adm_rate(fz["model"])
            src = (f"the Qwen3-8B feasibility rate x this model's admissibility rate / Qwen3-8B's ({adm['items']:,} gate items "
                   f"in {adm['seconds']:.0f} s)")
        else:
            sp = s8 * prunable / int(K["prunable_parameters"][fz["model"]])
            src = "scaled from the Qwen3-8B feasibility rate by prunable parameters"
        frz = sorted((out_dir(cfg) / key / "freeze" / "levels").glob("*.json"))
        if frz:
            L = [read_json(p) for p in frz]
            per_prune = float(np.mean([x["prune_seconds"] + (x.get("restore") or {}).get("seconds", 0.0) for x in L]))
            per_ppl = float(np.mean([x["ppl"]["seconds"] for x in L]))
            psrc = f"measured: the freeze ({len(L)} levels)"
        else:
            per_prune = float(K["prune_seconds_estimate"][key])
            per_ppl = float(K["ppl_seconds_estimate"][key])
            psrc = "estimated (groundwork P1)"
        score0 = t0["sealed_tokens_expected"] * sp
        score5 = tk[key]["shots"]["5"]["sealed_tokens_expected"] * sp
        levels = n_seeds * n_levels * (per_prune + score0 + per_ppl)
        s3 = (1 + n_seeds) * score5
        hours = (score0 + levels + s3 + (0.0 if adm_p.exists() else t0["gate_tokens"] * sp)) / 3600
        total += hours
        res["models"][key] = {"seconds_per_token": sp, "rate_source": src, "prune_ppl_source": psrc,
                              "dense_0shot_seconds": score0, "level_seconds": per_prune + score0 + per_ppl,
                              "levels_seconds": levels, "s3_seconds": s3, "hours": hours}
    res["total_hours"] = total
    res["within_cap"] = total <= res["cap_hours"]
    res["meta"] = _meta()
    atomic_write_json(out_dir(cfg) / "cost.json", res)
    if not res["within_cap"]:
        raise SystemExit(f"the core study needs {total:.1f} GPU hours, above the {res['cap_hours']:.0f}-hour cap: stop and ask")
    return out_dir(cfg) / "cost.json"


# ============================================================================ freeze (GPU)
def freeze(cfg: dict, key: str) -> Path:
    import torch

    from .eval.perplexity import perplexity
    from .model import build_units, load_model
    from .pruning.masks import LiveDenseStore, PruneState
    from .pruning.reload import fingerprint, restore_dense
    from .pruning.wanda import sequential_wanda
    from .study2_groundwork import _nvidia_compute_apps, c4_tokens_rc, run_score_proxy, _pad_id

    plan = require_registered_plan(cfg)
    rc = model_rc(cfg, key)
    adm_p = registration_path(rc).parent / "admissibility.json"
    if not adm_p.exists() or not read_json(adm_p)["admissible"]:
        raise SystemExit(f"{key} has not passed the admissibility test")
    M = _M(rc)
    files = uf.verify_model_files(M)
    snap = uf.snapshot_dir(M)
    pool, seeds, cal_rec, cal_sha = load_calibration(cfg, key)
    _, ppl_windows, data_info = c4_tokens_rc(rc)
    busy = [ln for ln in _nvidia_compute_apps() if "python" in ln.lower() and not ln.startswith(f"{os.getpid()},")]
    if busy:
        raise SystemExit(f"another python process is on the GPU: {busy}")
    od = out_dir(cfg) / key / "freeze"
    (od / "levels").mkdir(parents=True, exist_ok=True)
    S = _S(cfg)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    model = load_model(rc)
    torch.cuda.synchronize(dev)
    units = build_units(model, "unstructured", cfg["pruning"]["eligible"])
    total = int(sum(p.numel() for p in model.parameters()))
    load = {"seconds": time.perf_counter() - t0, "resident_bytes": int(torch.cuda.memory_allocated(dev)),
            "peak_bytes": int(torch.cuda.max_memory_allocated(dev)), "parameters": total,
            "prunable_parameters": int(sum(u.weight.numel() for u in units))}
    fp0 = fingerprint(units)
    live = LiveDenseStore(units)
    head = od / "model.json"
    if not head.exists():  # dense perplexity and the scoring-shaped memory check, once (C4 text only)
        torch.cuda.reset_peak_memory_stats(dev)
        tp = time.perf_counter()
        ppl_d = perplexity(model, ppl_windows, {}, "ppl", initial_bs=4)
        dense_ppl = {"value": ppl_d, "seconds": time.perf_counter() - tp, "peak_bytes": int(torch.cuda.max_memory_allocated(dev))}
        proxy = run_score_proxy(model, ppl_windows, S["score_proxy_shapes"], _pad_id(rc))
        atomic_write_json(head, {"label": LABEL, "model": key, "pin": rc["model"], "weights": files, "load": load,
                                 "dense_ppl": dense_ppl, "score_proxy": proxy, "data": data_info, "plan": plan,
                                 "calibration_sha256": cal_sha, "meta": _meta()})
    dirty = False  # the live weights are dense until the first prune of this invocation
    bs = int(S["calibration"]["batch_size"])
    regen = S.get("regeneration_check") or {}
    jobs = [(int(s), float(x)) for s in S["seeds"] for x in S["levels"]]
    for s, x in jobs:
        name = f"seed{s}_{level_name(x)}"
        lp = od / "levels" / f"{name}.json"
        if lp.exists():
            continue
        entry: dict = {"seed": s, "level": x, "name": level_name(x)}
        if dirty:
            r = restore_dense(model, units, snap)
            r["fingerprint_match"] = fingerprint(units) == fp0
            if not r["fingerprint_match"]:
                raise SystemExit("the restored dense weights differ from the loaded ones")
            entry["restore"] = r
            live.reset()
        calib = pool[seeds[s]]
        st = PruneState(units, "unstructured", mask_device="cpu")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        tq = time.perf_counter()
        sequential_wanda(model, st, live, calib, x, cfg, batch_size=bs, cache_inputs=True, offload_masks=True)
        torch.cuda.synchronize(dev)
        dirty = True
        entry["prune_seconds"] = time.perf_counter() - tq
        entry["prune_peak_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        th = time.perf_counter()
        mh = uf.mask_hash(st.masks)
        stats = uf.mask_stats(st, units, x, total)
        entry["hash_seconds"] = time.perf_counter() - th
        if not stats["per_row_exact"] or stats["masked_weights_not_zero"]:
            raise RuntimeError(f"{name}: the mask is not the requested per-row sparsity or is not applied")
        entry.update({"mask_hash": mh, **{k: stats[k] for k in ("zeroed", "prunable", "layer_sparsity", "share_of_all",
                                                                 "per_row_exact", "masked_weights_not_zero", "per_kind_sparsity")}})
        del st
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        tp = time.perf_counter()
        ppl = perplexity(model, ppl_windows, {}, "ppl", initial_bs=4)
        entry["ppl"] = {"value": ppl, "seconds": time.perf_counter() - tp, "peak_bytes": int(torch.cuda.max_memory_allocated(dev))}
        if s == int(regen.get("seed", -1)) and abs(x - float(regen.get("level", -1))) < 1e-12:
            r2 = restore_dense(model, units, snap)
            live.reset()
            st2 = PruneState(units, "unstructured", mask_device="cpu")
            sequential_wanda(model, st2, live, calib, x, cfg, batch_size=bs, cache_inputs=True, offload_masks=True)
            h2 = uf.mask_hash(st2.masks)
            entry["regeneration_check"] = {"second_hash": h2, "match": h2 == mh, "restore_seconds": r2["seconds"]}
            del st2
            if h2 != mh:
                raise SystemExit(f"{key} {name}: a second generation gave a different mask; stop")
        oc = S.get("original_path_check") or {}
        if key in oc.get("models", []) and s == int(oc["seed"]) and abs(x - float(oc["level"])) < 1e-12:
            r3 = restore_dense(model, units, snap)  # the same level with the original (uncached) path: the same mask
            live.reset()
            st3 = PruneState(units, "unstructured")
            tq3 = time.perf_counter()
            sequential_wanda(model, st3, live, calib, x, cfg, batch_size=bs, cache_inputs=False)
            torch.cuda.synchronize(dev)
            h3 = uf.mask_hash(st3.masks)
            entry["original_path_check"] = {"hash": h3, "match": h3 == mh, "seconds": time.perf_counter() - tq3,
                                            "restore_seconds": r3["seconds"]}
            del st3
            gc.collect()
            torch.cuda.empty_cache()
            if h3 != mh:
                raise SystemExit(f"{key} {name}: the original path gave a different mask than the cached path; stop")
        entry["calibration_windows_sha256"] = cal_rec["seeds"][str(s)]["windows_sha256"]
        entry["meta"] = _meta()
        atomic_write_json(lp, entry)
        log.info("%s %s: %.0f s, hash %s, share %.4f, ppl %.3f", key, name, entry["prune_seconds"], mh[:16],
                 stats["share_of_all"], ppl)
    return od / "model.json"


def freeze_list(cfg: dict) -> Path:
    S = _S(cfg)
    plan = require_registered_plan(cfg)
    out = {"label": LABEL, "plan": plan, "levels": [float(x) for x in S["levels"]], "seeds": [int(s) for s in S["seeds"]],
           "models": {}}
    for key in model_keys(cfg):
        rc = model_rc(cfg, key)
        od = out_dir(cfg) / key / "freeze"
        head = read_json(od / "model.json")
        _, _, cal, cal_sha = load_calibration(cfg, key)
        runs = {}
        for s in S["seeds"]:
            seq = []
            for x in S["levels"]:
                e = read_json(od / "levels" / f"seed{int(s)}_{level_name(float(x))}.json")
                seq.append({"position": len(seq) + 1, "level": float(x), "name": level_name(float(x)), "mask_hash": e["mask_hash"],
                            "zeroed": e["zeroed"], "layer_sparsity": e["layer_sparsity"], "share_of_all": e["share_of_all"],
                            "per_row_exact": e["per_row_exact"]})
            runs[str(int(s))] = seq
        out["models"][key] = {"pin": rc["model"], "weights": head["weights"]["files"],
                              "registration_sha256": plan["registrations"][key], "calibration_sha256": cal_sha,
                              "calibration_seed_windows_sha256": {s: v["windows_sha256"] for s, v in cal["seeds"].items()},
                              "parameters": head["load"]["parameters"], "seeds": runs}
    fz = S["feasibility_check"]
    fdir = resolve_path(cfg, fz["dir"])
    checks = []
    for e in out["models"][fz["model"]]["seeds"][str(int(fz["seed"]))]:
        f = fdir / "levels" / uf.level_name(e["level"]) / "mask.json"
        if abs(100 * e["level"] - round(100 * e["level"])) < 1e-9 and f.exists():
            rec = read_json(f)["mask_hash"]
            checks.append({"level": e["level"], "freeze": e["mask_hash"], "feasibility": rec, "match": e["mask_hash"] == rec})
    out["feasibility_seed0_check"] = {"model": fz["model"], "levels": checks, "all_match": bool(checks) and all(c["match"] for c in checks)}
    out["meta"] = _meta()
    p = out_dir(cfg) / "freeze_list.json"
    atomic_write_json(p, out)
    (out_dir(cfg) / "freeze_list.sha256").write_text(f"{sha256_file(p)}  freeze_list.json\n", encoding="utf-8")
    if not out["feasibility_seed0_check"]["all_match"]:
        raise SystemExit("Qwen3-8B seed 0 does not reproduce the feasibility mask hashes: stop")
    return p


# ============================================================================ registered rules (pure; plan sections 4, 7)
def matched_checkpoints(level_shares: list[float], checkpoint_shares: list[float]) -> list[dict]:
    """Arm A's matched testing (plan section 4). For grid position k (1-based) with uniform share u_k, the matched
    checkpoint is the accepted checkpoint with the largest share <= u_k (ties: the earlier checkpoint). Positions with no
    such checkpoint have none. Duplicates are collapsed: a checkpoint matched by several positions is tested once and
    carries the LOWEST of them, so a checkpoint at position k has share in (u_{k-1}, u_k]. Returned in ascending order."""
    out: dict[int, dict] = {}
    for k, u in enumerate(level_shares, start=1):
        cands = [(sh, -i, i) for i, sh in enumerate(checkpoint_shares) if sh <= u + 1e-15]
        if not cands:
            continue
        _, _, i = max(cands)
        if i not in out:
            out[i] = {"checkpoint": i, "share": checkpoint_shares[i], "position": k, "positions": [k]}
        else:
            out[i]["positions"].append(k)
    return sorted(out.values(), key=lambda d: d["position"])


def sequence_position(passes: list[bool], positions: list[int]) -> int:
    """The claimed grid position of a fixed sequence (0 = nothing claimed): the position of the last test that passes
    before the first failure."""
    claim = 0
    for ok, pos in zip(passes, positions):
        if not ok:
            break
        claim = pos
    return claim


def h1_support(level4: list[float], level8: list[float], level14: list[float]) -> bool:
    """H1 (levels, per seed): level(4B) <= level(8B) <= level(14B) and level(14B) > level(4B), in every seed."""
    return all(a <= b <= c and c > a for a, b, c in zip(level4, level8, level14))


def h4_support(pos_a: list[int], pos_u: list[int], need: int = 2) -> bool:
    """H4: arm A's claimed grid position strictly above arm U's for the same seed in at least ``need`` seeds."""
    return sum(1 for a, u in zip(pos_a, pos_u) if a > u) >= need
