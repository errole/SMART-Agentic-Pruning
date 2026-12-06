"""Allocation headroom, Part D: EXPLORATORY (docs/allocation_headroom_plan.md, Part D). Nothing here is certified.

The mask-only (no-refit) arm of the compensation feasibility experiment, moved to Qwen3-8B: gradient top-1 MLP-channel
removal with no gate (``mask_only_top1``: a perplexity screen with tau = 1e9 accepts every proposal), 3,328 channels per
step, at most 30 steps; each step's mask scored materialized, paired with the dense model on identical batches, on
Qwen3-8B's existing unstructured-feasibility evaluation set. The reach is the largest step t at which every category is
within 2.0 points of dense at t and at every earlier step; scoring stops two steps past the reach or at step 30.

``capprune allocation-partd <phase>``:
* ``trajectory --card C``: the 30-step trajectory (``capprune supervise`` on this config, pinned to card C; resumable);
* ``reference``: freeze its step order (mask files hash-checked against the journal);
* ``score --card C``: dense + steps, resumable step by step; the reach and its reading.

Never opens a ``sealed/`` folder: the registration (outside it, hash-pinned) shows that the prepared pool file is the
registered screening pool, and every evaluation item is checked to lie in that pool. Writes only under
``partd.out_dir`` (the trajectory's run folder included); every other file is read only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import load_config, resolve_path, run_config, run_id, runs_dir
from .confirmatory import CATS, _mask_file_hash, _read_jsonl, set_sha
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("allocation.partd")
LABEL = ("EXPLORATORY: Qwen3-8B, items of its screening pool only (the unstructured feasibility evaluation set); "
         "nothing here is certified")
REPO = Path(__file__).resolve().parents[1]


def _P(cfg: dict) -> dict:
    return cfg["partd"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _P(cfg)["out_dir"])


def _rc(cfg: dict) -> dict:
    P = _P(cfg)
    return run_config(cfg, P["method"], 0.0, int(P["seed"]))


def run_dir(cfg: dict) -> Path:
    P = _P(cfg)
    return runs_dir(cfg) / run_id(P["method"], 0.0, int(P["seed"]))


def _meta() -> dict:
    """As ``allocation_headroom._meta``: the commit and tree state at this process's start, and at writing."""
    from .allocation_headroom import _meta as m

    return m()


# ============================================================================ preconditions (no GPU)
def plan_record(cfg: dict) -> dict:
    """The allocation-headroom plan (which fixes Part D) must be committed, unchanged, before any Part D step."""
    from .allocation_headroom import plan_record as _plan

    return _plan(load_config(str(REPO / _P(cfg)["plan_config"])))


def data_record(cfg: dict) -> dict:
    """The registration (outside ``sealed/``) must be the pinned file; the prepared pool the trajectory loads must be
    its registered screening pool; the evaluation set must be the fixed one and lie inside that pool."""
    P = _P(cfg)
    reg_p = resolve_path(cfg, P["registration"])
    reg_sha = sha256_file(reg_p)
    if reg_sha != P["registration_sha256"]:
        raise SystemExit(f"{reg_p} hashes to {reg_sha[:16]}, not the pinned {P['registration_sha256'][:16]}")
    reg = read_json(reg_p)
    rc = _rc(cfg)
    from .config import data_dir

    dd = data_dir(rc)
    pool_p = dd / "mmlu_probe.jsonl"
    if Path(reg["files"]["screening_pool"]["path"]).resolve() != pool_p.resolve():
        raise SystemExit(f"the registered screening pool is not {pool_p}")
    pool_sha = sha256_file(pool_p)
    if pool_sha != reg["files"]["screening_pool"]["sha256"]:
        raise SystemExit(f"{pool_p} changed after the registration")
    man_sha = sha256_file(dd / "manifest.json")
    if man_sha != reg["files"]["data_manifest"]["sha256"]:
        raise SystemExit(f"{dd / 'manifest.json'} changed after the registration")
    pool_ids = {json.loads(x)["qid"] for x in pool_p.read_text(encoding="utf-8").split("\n") if x.strip()}
    want_n = sum(int(reg["sets"][k]["per_category"][c]) for k in ("gate", "probe", "holdout") for c in CATS)
    if len(pool_ids) != want_n:
        raise SystemExit(f"the pool has {len(pool_ids)} items; the registration's screening parts sum to {want_n}")
    ed = resolve_path(cfg, P["eval"]["dir"]) / "eval"
    es = read_json(ed / "eval_set.json")
    isha = sha256_file(ed / "items.jsonl")
    if isha != P["eval"]["items_file_sha256"] or isha != es["items_file_sha256"]:
        raise SystemExit(f"{ed / 'items.jsonl'} is not the fixed evaluation set")
    rows = _read_jsonl(ed / "items.jsonl")
    outside = [r["qid"] for r in rows if r["qid"] not in pool_ids]
    if outside:
        raise SystemExit(f"{len(outside)} evaluation items are not in the screening pool")
    return {"registration": str(reg_p), "registration_sha256": reg_sha, "pool_file": str(pool_p), "pool_sha256": pool_sha,
            "pool_items": len(pool_ids), "data_manifest_sha256": man_sha, "eval_items_file": str(ed / "items.jsonl"),
            "eval_items_sha256": isha, "eval_qid_sha256": es["qid_sha256"], "eval_items": len(rows),
            "eval_items_in_pool": True, "sealed_folder_opened": False}


def model_record(cfg: dict) -> dict:
    from .unstructured_feasibility import verify_model_files

    return verify_model_files({"model": {"name_or_path": cfg["model"]["name_or_path"], "revision": cfg["model"]["revision"]},
                               "model_files": _P(cfg)["model_files"]})


def _account(cfg: dict, launch: str, phase: str, card: int, uuid: str, t0: float, final: bool, **extra) -> None:
    p = out_dir(cfg) / "gpu_time.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"launch": launch, "phase": phase, "card": card, "uuid": uuid, "seconds": time.time() - t0,
                             "final": final, **extra}) + "\n")


def gpu_hours(cfg: dict) -> dict:
    """Per card: the sum over launches of the last wall-time record of each launch."""
    p = out_dir(cfg) / "gpu_time.jsonl"
    if not p.exists():
        return {}
    last: dict = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r["launch"], r["phase"], r["card"])] = r
    out: dict = {}
    for (_, phase, card), r in last.items():
        c = out.setdefault(str(card), {"uuid": r["uuid"], "hours": 0.0, "by_phase": {}})
        c["hours"] += r["seconds"] / 3600
        c["by_phase"][phase] = c["by_phase"].get(phase, 0.0) + r["seconds"] / 3600
    out["total_hours"] = sum(v["hours"] for k, v in out.items() if k != "total_hours")
    return out


# ============================================================================ the trajectory (GPU, one card)
def trajectory(cfg: dict, card: int, config_path: str) -> Path:
    """Run (or resume) ``capprune supervise`` on this config, pinned to one card; its run folder is under out_dir."""
    from .allocation_headroom import guard_cards, process_git

    process_git()  # the code this process runs: recorded at its start

    od = out_dir(cfg)
    if not str(runs_dir(cfg).resolve()).startswith(str(od.resolve())):
        raise SystemExit("the trajectory's run folder must be under partd.out_dir")
    if (cfg.get("ranked_search") or {}).get("sealed_confirmation") or (cfg.get("ranked_search") or {}).get("split_registration"):
        raise SystemExit("this config must not name a sealed id list or a sealed registration")
    plan = plan_record(cfg)
    data = data_record(cfg)
    budget = float(_P(cfg)["budget_hours"])
    past = gpu_hours(cfg).get("total_hours", 0.0)
    if past >= budget:
        raise SystemExit(f"the Part D GPU budget is spent: {past:.2f} of {budget:.1f} hours")
    g = guard_cards([card])
    uuid = g["cards"][card]
    launch = time.strftime("%Y%m%d-%H%M%S")
    (od / "logs").mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "trajectory_launches" / f"{launch}.json",
                      {"label": LABEL, "plan": plan, "data": data, "card": card, "uuid": uuid, "guard": g, "meta": _meta()})
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(card), "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": str(REPO)}
    logf = open(od / "logs" / f"{launch}_trajectory_card{card}.log", "a", encoding="utf-8")
    t0 = time.time()
    log.info("launch %s: trajectory on card %d (%s)", launch, card, uuid)
    p = subprocess.Popen([sys.executable, "-m", "capprune", "supervise", "--config", config_path], cwd=str(REPO), env=env,
                         stdout=logf, stderr=subprocess.STDOUT)
    try:
        while True:
            try:
                rc_ = p.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                _account(cfg, launch, "trajectory", card, uuid, t0, False)
                if past + (time.time() - t0) / 3600 >= budget:
                    p.terminate()
                    p.wait(timeout=600)
                    raise SystemExit(f"the Part D GPU budget of {budget:.1f} hours is reached: stop and report")
    finally:
        if p.poll() is None:
            p.kill()
        logf.close()
        _account(cfg, launch, "trajectory", card, uuid, t0, True)
    if rc_ != 0:
        raise SystemExit(f"capprune supervise exited with {rc_} (log: {od / 'logs'})")
    return reference(cfg)


def _iterations(journal: Path) -> list[dict]:
    last: dict = {}
    for x in journal.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if j.get("type") == "iteration":
                last[int(j["iteration"])] = j
    return [last[k] for k in sorted(last)]


def reference(cfg: dict) -> Path:
    """The frozen step order: every proposal accepted (no gate), every mask file matching the journal's hash."""
    P = _P(cfg)
    rd = run_dir(cfg)
    if not (rd / "DONE").exists():
        raise SystemExit(f"{rd}: the trajectory has not finished")
    its = _iterations(rd / "journal.jsonl")
    if any(j["outcome"] != "accept" for j in its):
        raise SystemExit("the trajectory has a rejected proposal: it was meant to have no gate")
    if len(its) != int(P["max_steps"]):
        raise SystemExit(f"the trajectory has {len(its)} steps, not {P['max_steps']}")
    order = []
    for j in its:
        mf = rd / "masks" / f"{j['cand_id']}.safetensors"
        h = _mask_file_hash(mf)
        if h != j["trial_mask_hash"]:
            raise SystemExit(f"step {j['iteration']}: mask file hash {h} != journal {j['trial_mask_hash']}")
        g = j.get("gate") or {}
        order.append({"step": len(order) + 1, "iteration": int(j["iteration"]), "cand_id": j["cand_id"], "mask_hash": h,
                      "mask_file": str(mf), "mask_sha256": sha256_file(mf), "params_removed": int(j["params_removed"]),
                      "channels": int(j["actual_channels"]), "mlp_sparsity": j.get("rho_after"),
                      "action": j["chosen"].get("action_key"), "layers": j["chosen"].get("layers"),
                      "ppl_trial": g.get("ppl_trial"), "ppl0": g.get("ppl0"), "gpu_seconds": j.get("gpu_seconds")})
    res = {"label": LABEL, "run_dir": str(rd), "journal_sha256": sha256_file(rd / "journal.jsonl"),
           "run_json": read_json(rd / "run.json").get("git"), "steps": len(order), "order": order, "meta": _meta()}
    p = out_dir(cfg) / "reference_order.json"
    atomic_write_json(p, res)
    return p


# ============================================================================ scoring (GPU, one card)
class _Ctx:
    """The dense model (never modified), the fixed evaluation items in the feasibility experiment's batches, a scorer
    cache of this experiment's own."""

    def __init__(self, cfg: dict):
        import torch

        from .adaptive.evaluator import question_order
        from .config import data_dir
        from .data.prepare import PreparedData
        from .model import build_units, load_model, load_tokenizer, tokenizer_id
        from .utils.cache import KVCache

        P = _P(cfg)
        self.cfg, self.P, self.rc = cfg, P, _rc(cfg)
        self.out = out_dir(cfg)
        ed = resolve_path(cfg, P["eval"]["dir"]) / "eval"
        self.rows = _read_jsonl(ed / "items.jsonl")
        self.qids = [r["qid"] for r in self.rows]
        self.cats = np.array([r["category"] for r in self.rows])
        self.set_sha = set_sha(self.qids)[:16]
        self.data = PreparedData(data_dir(self.rc), tokenizer_id(self.rc))
        self.tok, self.dm = load_tokenizer(self.rc), load_model(self.rc)
        self.dm.eval()
        for p in self.dm.parameters():
            p.requires_grad_(False)
        self.units = build_units(self.dm, "structured", self.rc["pruning"].get("eligible", []))
        self.dev = next(self.dm.parameters()).device
        self.total_params = int(sum(p.numel() for p in self.dm.parameters()))
        t = P["testing"]
        self.shots, self.mbt = int(t["shots"]), int(t["max_batch_tokens"])
        self.max_len = int(self.rc["model"].get("max_seq_len", 2048))
        (self.out / "eval").mkdir(parents=True, exist_ok=True)
        self.cache = KVCache(self.out / "eval" / "scores.sqlite")
        bsz, oseed = int(P["eval"]["batch"]), int(P["eval"]["order_seed"])
        self.batches = []
        for c in CATS:
            rmap = {r["qid"]: r for r in self.rows if r["category"] == c}
            order = question_order(sorted(rmap), oseed, c)
            self.batches += [(c, i, [rmap[q] for q in order[i:i + bsz]]) for i in range(0, len(order), bsz)]
        self.torch = torch

    def _sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)

    def score_pair(self, key: str, cand) -> tuple[dict, dict, dict]:
        """As ``unstructured_feasibility._Ctx.score_pair``: identical batch layouts (an OOM on either side shrinks both to
        the same layout), every batch persisted before it is used."""
        from .pool_signals import LogprobScorer

        dsc = LogprobScorer(self.dm, self.tok, self.data.mmlu_fewshot, self.shots, self.max_len, self.mbt)
        csc = LogprobScorer(cand, self.tok, self.data.mmlu_fewshot, self.shots, self.max_len, self.mbt)
        D, T = {}, {}
        cost = {"items_scored": 0, "items_replayed": 0, "seconds": 0.0, "dense_items_rescored": 0, "shrunk_batches": 0}
        for c, i, br in self.batches:
            pk, dk = f"ckpt|{key}|{self.set_sha}|{c}|{i}|{len(br)}", f"dense|{self.set_sha}|{c}|{i}|{len(br)}"
            rec = self.cache.get(pk)
            if rec is None:
                drec = self.cache.get(dk)
                b = int(drec["budget"]) if drec else self.mbt
                while True:
                    if drec is None or int(drec["budget"]) != b:
                        dres, bd = dsc.score(br, b)
                        drec = {"items": dres, "budget": bd}
                        self.cache.put(dk, drec)
                        cost["dense_items_rescored"] += len(br)
                    self._sync()
                    t0 = time.perf_counter()
                    cres, bc = csc.score(br, int(drec["budget"]))
                    self._sync()
                    cost["seconds"] += time.perf_counter() - t0
                    cost["items_scored"] += len(br)
                    if bc == int(drec["budget"]):
                        break
                    b = bc
                if int(drec["budget"]) != self.mbt:
                    cost["shrunk_batches"] += 1
                rec = {"d": {q: v["correct"] for q, v in drec["items"].items()}, "t": {q: v["correct"] for q, v in cres.items()},
                       "budget": int(drec["budget"])}
                self.cache.put(pk, rec)
            else:
                cost["items_replayed"] += len(br)
            D.update(rec["d"])
            T.update(rec["t"])
        return D, T, cost


def counts(dense: np.ndarray, cand: np.ndarray, cats: np.ndarray) -> dict[str, tuple[int, int, int]]:
    """Per category: (n, lost = right dense and wrong pruned, gained = wrong dense and right pruned)."""
    return {c: (int((cats == c).sum()), int((dense & ~cand)[cats == c].sum()), int((~dense & cand)[cats == c].sum()))
            for c in CATS}


def worst_loss(cn: dict[str, tuple[int, int, int]]) -> float:
    return max((kp - km) / n for n, kp, km in cn.values())


def reach(worst: list[float], limit: float) -> int:
    """The largest t with worst[s] <= limit for every s = 1..t (worst[0] is step 1); 0 if step 1 exceeds it."""
    r = 0
    for w in worst:
        if w > limit + 1e-12:
            break
        r += 1
    return r


def steps_to_score(worst: list[float], limit: float, past: int, max_steps: int) -> int:
    """How many steps the stopping rule asks for, given the worst losses of steps 1..len(worst) so far: two steps past
    the reach (once a step has exceeded the limit), else every step up to ``max_steps``."""
    r = reach(worst, limit)
    if r < len(worst):  # step r + 1 exceeded the limit: the reach is fixed
        return min(max_steps, r + past)
    return max_steps


def reading(share: float, closed_below: float, study_from: float) -> str:
    if share < closed_below:
        return "route stays closed"
    if share >= study_from:
        return "worth a study"
    return "modest"


def score(cfg: dict, card: int) -> Path:
    import torch

    from .allocation_headroom import guard_cards, process_git

    process_git()  # the code this process runs: recorded at its start
    from .pruning.masks import PruneState
    from .pruning.materialize import materialize

    P = _P(cfg)
    od = out_dir(cfg)
    if not (od / "reference_order.json").exists():
        raise SystemExit("run `allocation-partd trajectory` (and reference) first")
    ref = read_json(od / "reference_order.json")
    if sha256_file(run_dir(cfg) / "journal.jsonl") != ref["journal_sha256"]:
        raise SystemExit("the trajectory's journal changed after its order was frozen")
    plan = plan_record(cfg)
    data = data_record(cfg)
    model = model_record(cfg)
    g = guard_cards([card])
    uuid = g["cards"][card]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(card):
        raise SystemExit("the score phase must run with CUDA_VISIBLE_DEVICES pinned to its card")
    launch, t_launch = time.strftime("%Y%m%d-%H%M%S"), time.time()
    limit, past, L = float(P["reach_limit"]), int(P["past_reach"]), int(P["max_steps"])
    ctx = _Ctx(cfg)
    if "GPU-" + str(torch.cuda.get_device_properties(0).uuid) != uuid:
        raise SystemExit(f"CUDA device 0 is not card {card} ({uuid})")
    sd = od / "eval" / "steps"
    sd.mkdir(parents=True, exist_ok=True)
    order = ref["order"]
    dense_vec, cand_vecs, worst, dense_changes = None, {}, [], {}
    t = 0
    budget = float(P["budget_hours"])
    try:
        while t < steps_to_score(worst, limit, past, L):
            spent = gpu_hours(cfg).get("total_hours", 0.0)
            if spent >= budget and not (sd / f"T{t + 1:02d}.json").exists():
                raise SystemExit(f"the Part D GPU budget of {budget:.1f} hours is reached ({spent:.2f}): stop and report")
            t += 1
            o = order[t - 1]
            fp = sd / f"T{t:02d}.json"
            if fp.exists():
                rec = read_json(fp)
                with np.load(sd / f"T{t:02d}.npz", allow_pickle=False) as z:
                    if sha256_file(sd / f"T{t:02d}.npz") != rec["outcomes_sha256"]:
                        raise SystemExit(f"{sd / f'T{t:02d}.npz'} changed after it was written")
                    dv, cv = z["dense"], z["cand"]
                log.info("step %d: replayed (worst %+.2f points)", t, 100 * rec["worst"])
            else:
                st = PruneState(ctx.units, "structured")
                st.load(o["mask_file"])
                if sha256_file(o["mask_file"]) != o["mask_sha256"]:
                    raise SystemExit(f"step {t}: the mask file changed")
                t0 = time.time()
                mat, _ = materialize(ctx.dm, st, ctx.rc)
                mat.eval()
                n_params = int(sum(p.numel() for p in mat.parameters()))
                D, T, cost = ctx.score_pair(o["mask_hash"], mat)
                dv = np.array([bool(D[q]) for q in ctx.qids])
                cv = np.array([bool(T[q]) for q in ctx.qids])
                cn = counts(dv, cv, ctx.cats)
                acc_d = {c: float(dv[ctx.cats == c].mean()) for c in CATS}
                acc_t = {c: float(cv[ctx.cats == c].mean()) for c in CATS}
                rec = {"label": LABEL, "step": t, "mask_hash": o["mask_hash"], "params_removed": o["params_removed"],
                       "share_of_all_parameters": o["params_removed"] / ctx.total_params, "total_parameters": ctx.total_params,
                       "materialized_parameters": n_params,
                       "materialized_matches_count": n_params == ctx.total_params - o["params_removed"],
                       "counts": cn, "loss_points": {c: 100 * (cn[c][1] - cn[c][2]) / cn[c][0] for c in CATS},
                       "accuracy_dense": acc_d, "accuracy_pruned": acc_t, "worst": worst_loss(cn),
                       "ppl_trial": o["ppl_trial"], "ppl0": o["ppl0"], "cost": cost, "seconds": time.time() - t0,
                       "card": card, "uuid": uuid, "launch": launch, "meta": _meta()}
                tmp = sd / f"T{t:02d}.tmp.npz"
                np.savez_compressed(tmp, qids=np.array(ctx.qids), category=ctx.cats, dense=dv, cand=cv)
                tmp.replace(sd / f"T{t:02d}.npz")
                rec["outcomes_sha256"] = sha256_file(sd / f"T{t:02d}.npz")
                atomic_write_json(fp, rec)
                del mat
                torch.cuda.empty_cache()
                log.info("step %d: worst %+.2f points (%s), %.0f s", t, 100 * rec["worst"],
                         ", ".join(f"{c} {v:+.2f}" for c, v in rec["loss_points"].items()), rec["seconds"])
                _account(cfg, launch, "score", card, uuid, t_launch, False, steps_scored=t)
            if dense_vec is None:
                dense_vec = dv
            elif not np.array_equal(dense_vec, dv):  # only a shrunk batch re-scores dense (each step stays paired)
                dense_changes[t] = int((dense_vec != dv).sum())
            cand_vecs[t] = cv
            worst.append(float(rec["worst"]))
    finally:
        _account(cfg, launch, "score", card, uuid, t_launch, True, steps_scored=t)
    return summarize(cfg, ctx.total_params, dense_vec, ctx.qids, ctx.cats, worst, plan, data, model, card, uuid,
                     dense_changes)


def summarize(cfg, total_params, dense_vec, qids, cats, worst, plan, data, model, card, uuid, dense_changes) -> Path:
    P = _P(cfg)
    od = out_dir(cfg)
    ref = read_json(od / "reference_order.json")
    order = ref["order"]
    limit = float(P["reach_limit"])
    R = reach(worst, limit)
    removed = order[R - 1]["params_removed"] if R else 0
    share = removed / total_params
    # the dense cross-check: the feasibility experiment's dense answers on the same items (read only)
    with np.load(resolve_path(cfg, P["eval"]["dir"]) / "dense.npz", allow_pickle=False) as z:
        fq, fd = [str(x) for x in z["qids"]], z["dense"].astype(bool)
    m = dict(zip(fq, fd))
    same_items = sorted(fq) == sorted(qids)
    diff = int(sum(1 for q, v in zip(qids, dense_vec) if q in m and bool(m[q]) != bool(v)))
    steps = []
    for t in range(1, len(worst) + 1):
        r = read_json(od / "eval" / "steps" / f"T{t:02d}.json")
        steps.append({k: r[k] for k in ("step", "params_removed", "share_of_all_parameters", "loss_points", "worst",
                                         "ppl_trial", "ppl0", "materialized_matches_count", "seconds", "card", "uuid")})
    rd = P["readings"]
    res = {"label": LABEL, "reach_steps": R, "reach_params_removed": removed, "reach_share_of_all_parameters": share,
           "reach_capped": R >= int(P["max_steps"]), "steps_scored": len(worst),
           "reading": reading(share, float(rd["closed_below"]), float(rd["study_from"])),
           "readings": rd, "references": P["references"], "reach_limit": limit, "past_reach": int(P["past_reach"]),
           "total_parameters": total_params, "per_step_params_removed": order[0]["params_removed"],
           "dense_accuracy": {c: float(dense_vec[cats == c].mean()) for c in CATS},
           "dense_crosscheck": {"same_items": same_items, "items_differing_from_feasibility_dense": diff,
                                "dense_items_changed_after_step_1": {str(k): v for k, v in dense_changes.items()}},
           "steps": steps, "plan": plan, "data": data, "model_files_verified": model["verified"], "card": card,
           "uuid": uuid, "gpu_hours": gpu_hours(cfg), "meta": _meta()}
    p = od / "partd.json"
    atomic_write_json(p, res)
    log.info("reach %d steps = %.2f %% of all parameters: %s", R, 100 * share, res["reading"])
    return p
