"""FreebaseQA for Study 1's certified checkpoints: EXPLORATORY, descriptive (docs/hw_followup_report.md, second addendum).

Study 1 is the confirmatory study (docs/confirmatory_report.md): SmolLM3-3B-Base and Granite-3.3-2B-Base, 3 seeds x 3
arms ((a) ``ppl_top1`` perplexity screen, (b) ``cap_top1`` gate, (c) ``cap_klprobe`` gate + KL probe), 18 runs, each
certified on MMLU at a 3-point limit. Nothing here changes a Study 1 record; every existing file is read only. New
outputs go to ``<hw_followup.out_dir>/study1/``. No ``sealed/`` path is opened (the confirmation results are read from
``batches/``), and ``fqa_dev.jsonl`` is never read.

``python -m capprune.hw_followup_study1 <phase> --config configs/hw_followup_study1.yaml``:

* ``check``   (CPU) every run's certified checkpoint: the checkpoint tested at the run's claim position in its
              ``<run>.confirm.json`` (it and every earlier test passed); its ``<run>.order.json`` against the batch's
              ``frozen.json``; its mask file's SHA-256 against the order and the sidecar; its CAP-Prune hash against the
              order, the confirmation record and the journal's accepted ``trial_mask_hash``; the journal against the
              order; the parameters removed everywhere. Runs that share a hash must hold byte-identical mask tensors.
* ``run``     (GPU, card 0) per model: the pinned weights hashed; dense FreebaseQA twice (identical answers required);
              each distinct certified mask materialized (``pruning/materialize.py``; parameter count and the logits check
              of the hardware follow-up), scored on the 2,000 DEV items with Task C's scorer and settings, paired.
* ``format``  (CPU) Task C's format check for dense and every certified checkpoint, and 25 lost items per checkpoint
              (``default_rng(0)``).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import hw_followup as hw
from . import hw_followup_extra as hx
from .config import load_config, resolve_path
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("hw_followup_study1")
LABEL = ("EXPLORATORY, descriptive (Study 1's certified checkpoints on FreebaseQA DEV; Study 1 certified MMLU only; "
         "no Study 1 record changes)")
REPO = Path(__file__).resolve().parents[1]
ARMS = {"ppl_top1": "(a) perplexity screen", "cap_top1": "(b) gate", "cap_klprobe": "(c) gate + KL probe"}


def _S(cfg: dict) -> dict:
    return cfg["hw_followup_study1"]


def out_dir(cfg: dict) -> Path:
    return hw.out_dir(cfg) / _S(cfg)["out_subdir"]


def _no_sealed(p: Path) -> Path:
    if "sealed" in {part.lower() for part in Path(p).parts}:
        raise SystemExit(f"refusing a path under sealed/: {p}")
    return Path(p)


def _read(p: Path):
    return read_json(_no_sealed(p))


# ============================================================================ pure rules (CPU-tested)
def claim_entry(confirm: dict) -> dict | None:
    """The certified checkpoint: the test at the claim position, which passed, as did every earlier test; None if the run
    certified nothing."""
    k = int(confirm["claim_position"])
    if k == 0:
        return None
    tested = confirm["tested"]
    t = tested[k - 1]
    if int(t["position"]) != k or not all(bool(x["pass"]) for x in tested[:k]):
        raise SystemExit(f"{confirm['run_id']}: the claim position {k} is not the last passing test before a failure")
    if k < len(tested) and bool(tested[k]["pass"]):
        raise SystemExit(f"{confirm['run_id']}: the test after the claim passed")
    return t


def tensor_digest(path: Path) -> str:
    """Full SHA-256 over the mask file's tensors (names sorted, raw bytes): equal masks regardless of file metadata."""
    from safetensors import safe_open

    h = hashlib.sha256()
    with safe_open(str(_no_sealed(path)), framework="np") as f:
        for n in sorted(f.keys()):
            h.update(n.encode())
            h.update(f.get_tensor(n).tobytes())
    return h.hexdigest()


def worst(d: dict) -> tuple[str, float]:
    k = max(d, key=lambda c: d[c])
    return k, float(d[k])


# ============================================================================ check (CPU)
def runs(cfg: dict) -> list[dict]:
    """Every run's certified checkpoint, verified."""
    from .confirmatory import _mask_file_hash

    out = []
    for key, M in _S(cfg)["models"].items():
        root = resolve_path(cfg, M["root"])
        dense = None
        for batch in M["batches"]:
            bd = _no_sealed(root / "batches" / batch)
            frozen = {r["run_id"]: r["order_sha256"] for r in _read(bd / "frozen.json")["runs"]}
            for cp in sorted(bd.glob("*.confirm.json")):
                if cp.name == "confirm.json":
                    continue
                c = _read(cp)
                rid = c["run_id"]
                dense = int(c["dense_parameters"]) if dense is None else dense
                t = claim_entry(c)
                rec = {"model": key, "batch": batch, "run_id": rid, "method": c["method"], "arm": ARMS.get(c["method"]),
                       "seed": int(c["seed"]), "claim_position": int(c["claim_position"]),
                       "confirmed_parameters_removed": int(c["confirmed_parameters_removed"]),
                       "dense_parameters": int(c["dense_parameters"]), "confirm_file": str(cp),
                       "confirm_sha256": sha256_file(cp)}
                if t is None:
                    rec["certified"] = None
                    out.append(rec)
                    continue
                op = bd / f"{rid}.order.json"
                o = _read(op)
                osha = sha256_file(op)
                oe = o["order"][int(c["claim_position"]) - 1]
                rd = _no_sealed(Path(o["run_dir"]))
                jsha = sha256_file(rd / "journal.jsonl")
                its = [json.loads(x) for x in (rd / "journal.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                js = [j for j in its if j.get("type") == "iteration" and j.get("cand_id") == t["cand_id"]]
                mf = _no_sealed(Path(oe["mask_file"]))
                fsha = sha256_file(mf)
                side = mf.with_suffix(".sha256")
                side_sha = side.read_text(encoding="utf-8").split()[0] if side.exists() else None
                mh = _mask_file_hash(mf)
                checks = {"order_sha256_equals_frozen": osha == frozen.get(rid),
                          "order_position": int(oe["position"]) == int(c["claim_position"]) and oe["cand_id"] == t["cand_id"],
                          "journal_sha256_equals_order": jsha == o["journal_sha256"],
                          "journal_has_candidate_accepted": len(js) == 1 and js[0]["outcome"] == "accept",
                          "file_sha256_equals_order": fsha == oe["mask_sha256"],
                          "file_sha256_equals_sidecar": side_sha == fsha,
                          "mask_hash_agrees": bool(js) and mh == oe["mask_hash"] == t["mask_hash"] == js[0]["trial_mask_hash"],
                          "params_agree": bool(js) and int(oe["params_removed"]) == int(t["params_removed"])
                          == int(c["confirmed_parameters_removed"]) == int(js[0]["trial_params_removed"]),
                          "count_matches_masks": bool(t.get("count_matches_masks"))}
                bad = [k for k, v in checks.items() if not v]
                if bad:
                    raise SystemExit(f"{key} {rid}: checks failed: {bad}: stop and report")
                wc, wu = worst(t["upper"])
                we = worst(t["estimate"])
                rec["certified"] = {"position": int(t["position"]), "cand_id": t["cand_id"], "mask_hash": mh,
                                    "mask_file": str(mf), "mask_sha256": fsha, "tensor_digest": tensor_digest(mf),
                                    "order_file": str(op), "order_sha256": osha, "journal": str(rd / "journal.jsonl"),
                                    "journal_sha256": jsha, "params_removed": int(t["params_removed"]),
                                    "share_of_all": int(t["params_removed"]) / int(c["dense_parameters"]),
                                    "mlp_sparsity": t.get("mlp_sparsity"), "checks": checks,
                                    "mmlu": {"counts_n_lost_gained": t["counts"], "estimate": t["estimate"], "upper": t["upper"],
                                             "worst_estimate": {"category": we[0], "points": 100 * we[1]},
                                             "worst_upper": {"category": wc, "points": 100 * wu}}}
                out.append(rec)
    return out


def distinct(rs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Certified checkpoints grouped by (model, mask hash); every group must share one tensor digest."""
    g: dict[tuple[str, str], list[dict]] = {}
    for r in rs:
        if r["certified"]:
            g.setdefault((r["model"], r["certified"]["mask_hash"]), []).append(r)
    for k, v in g.items():
        if len({r["certified"]["tensor_digest"] for r in v}) != 1 or len({r["certified"]["params_removed"] for r in v}) != 1:
            raise SystemExit(f"{k}: runs sharing a mask hash hold different masks: stop and report")
    return g


def check(cfg: dict) -> Path:
    S = _S(cfg)
    rs = runs(cfg)
    g = distinct(rs)
    st = read_json(_no_sealed(resolve_path(cfg, S["study_json"])))
    prim = {m["model_key"]: m["primary"] for m in st["models"]}
    agree = all(prim[r["model"]][r["method"]]["per_seed"][str(r["seed"])] == r["confirmed_parameters_removed"] for r in rs)
    if len(rs) != int(S["expected_runs"]) or not agree:
        raise SystemExit(f"{len(rs)} runs (expected {S['expected_runs']}); agree with study.json: {agree}: stop and report")
    res = {"label": LABEL, "runs": rs, "distinct": [{"model": k[0], "mask_hash": k[1], "runs": [r["run_id"] for r in v]}
                                                   for k, v in g.items()],
           "study_json": str(resolve_path(cfg, S["study_json"])), "agrees_with_study_json": agree, "meta": hw._meta()}
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "checks.json", res)
    return od / "checks.json"


# ============================================================================ run (GPU)
def run(cfg: dict) -> Path:
    import torch

    from . import unstructured_feasibility as uf
    from .eval.freebaseqa import evaluate
    from .model import build_units, load_model, load_tokenizer
    from .nm_generation import paired
    from .population_regate import population_bounds
    from .pruning.masks import PruneState
    from .pruning.materialize import materialize

    S, H = _S(cfg), hw._H(cfg)
    GF, G = cfg["study2_generation"]["fqa"], cfg["study2_generation"]
    code = hx._require_clean_pushed()
    st0 = hw.guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    ok = False
    try:
        rows, fewshot, src = hx._fqa_inputs(cfg)
        rs = runs(cfg)
        g = distinct(rs)
        mnt, ibs = int(GF["max_new_tokens"]), int(GF["initial_bs"])
        B, bseed, al = int(H["fqa"]["bootstrap"]), int(H["fqa"]["bootstrap_seed"]), float(G["alpha"])
        res: dict = {"label": LABEL, "code": code, "items": src, "settings": {"max_new_tokens": mnt, "initial_bs": ibs,
                                                                             "bootstrap": B, "bootstrap_seed": bseed,
                                                                             "alpha_each_side": al},
                     "models": {}, "checkpoints": []}
        (od / "answers").mkdir(parents=True, exist_ok=True)
        for key, M in S["models"].items():
            mc = load_config(str(REPO / M["config"]))
            files = uf.verify_model_files({"model": mc["model"], "model_files": mc["confirmatory"]["model_files"]})
            tl = time.perf_counter()
            model = load_model(mc)
            tok = load_tokenizer(mc)
            units = build_units(model, "structured", [])
            total = int(sum(p.numel() for p in model.parameters()))
            want = {r["dense_parameters"] for r in rs if r["model"] == key}
            if want != {total}:
                raise SystemExit(f"{key}: {total} dense parameters, Study 1 records {want}: stop and report")
            load_s = time.perf_counter() - tl

            def score(m) -> tuple[dict, float]:
                store: dict = {}
                t0 = time.perf_counter()
                r = evaluate(m, tok, rows, fewshot, store, mnt, ibs)
                torch.cuda.synchronize()
                if store:
                    raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): stop and report")
                if set(r) != {x["qid"] for x in rows}:
                    raise SystemExit("FreebaseQA returned a different item set")
                return {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])} for q, v in sorted(r.items())}, time.perf_counter() - t0

            a, ta = score(model)
            b, tb = score(model)
            diff = [q for q in a if a[q] != b[q]]
            dp = od / "answers" / f"{key}_dense_fqa.json"
            atomic_write_json(dp, a)
            if diff:
                raise SystemExit(f"{key}: two dense FreebaseQA runs differ on {len(diff)} items: stop and report")
            qids = sorted(a)
            dv = np.array([a[q]["correct"] for q in qids])
            res["models"][key] = {"pin": mc["model"], "weights": files, "parameters": total, "load_seconds": load_s,
                                  "dense": {"accuracy": float(dv.mean()), "correct": int(dv.sum()), "identical_runs": True,
                                            "answers_file": str(dp), "answers_sha256": sha256_file(dp), "seconds": [ta, tb]}}
            for (mk, mh), members in g.items():
                if mk != key:
                    continue
                c0 = members[0]["certified"]
                st = PruneState(units, "structured")
                st.load(c0["mask_file"])
                if sha256_file(c0["mask_file"]) != c0["mask_sha256"]:
                    raise SystemExit(f"{mh}: the mask file changed")
                mat, info = materialize(model, st, mc)
                torch.cuda.synchronize()
                n_mat = int(sum(p.numel() for p in mat.parameters()))
                if n_mat != total - c0["params_removed"]:
                    raise SystemExit(f"{key} {mh}: materialized {n_mat} != {total} - {c0['params_removed']}: stop and report")
                lc = hw.logits_check(cfg, {"model": model, "mat": mat, "tok": tok, "units": units, "state": st})
                ans, ts = score(mat)
                ap = od / "answers" / f"{key}_{mh}_fqa.json"
                atomic_write_json(ap, ans)
                cv = np.array([ans[q]["correct"] for q in qids])
                pr = paired({q: a[q]["correct"] for q in qids}, {q: ans[q]["correct"] for q in qids})
                lo, hi = hw.paired_bootstrap(dv, cv, B, bseed)
                lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], al, al)
                res["checkpoints"].append({"model": key, "mask_hash": mh, "runs": [r["run_id"] for r in members],
                                           "mask_file_used": c0["mask_file"], "params_removed": c0["params_removed"],
                                           "share_of_all": c0["share_of_all"], "materialized_parameters": n_mat,
                                           "materialize_info": info,
                                           "logits_check": {"pass": lc["pass"], "top1_agreement": lc["top1_agreement"],
                                                            "rel_l2": [p["materialized_vs_masked"]["rel_l2"] for p in lc["prompts"]],
                                                            "masked_vs_dense_rel_l2": [p["masked_vs_dense"]["rel_l2"] for p in lc["prompts"]]},
                                           "fqa": {"accuracy": float(cv.mean()), **pr, "bootstrap_ci95_points": [lo, hi],
                                                   "cp_bounds_points": [100 * lb, 100 * ub], "answers_file": str(ap),
                                                   "answers_sha256": sha256_file(ap), "seconds": ts}})
                log.info("%s %s: FreebaseQA loss %+.2f", key, mh, pr["loss_points"])
                del mat, st
                gc.collect()
                torch.cuda.empty_cache()
            del model, units
            gc.collect()
            torch.cuda.empty_cache()
        res["runs"] = rs
        res["card"] = {"start": st0, "end": hw.card_state(int(H["card"]))}
        res["meta"] = hw._meta()
        atomic_write_json(od / "results.json", res)
        ok = True
    finally:
        _account_study1(cfg, "study1", t_start, ok)
    return od / "results.json"


# ============================================================================ diagnose (GPU): one checkpoint's logits
def _account_study1(cfg: dict, phase: str, t0: float, ok: bool, **extra) -> None:
    p = out_dir(cfg) / "gpu_time.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"phase": phase, "card": int(hw._H(cfg)["card"]), "started": t0, "seconds": time.time() - t0,
                             "finished_ok": ok, "commit": hw.process_git()["commit"], **extra}) + "\n")


def checkpoint_logits(model, mc: dict, mask_file: str, ids: list) -> dict:
    """Dense, masked (dense weights x the channel mask, full width) and materialized logits of one checkpoint, in the
    model's own dtype, as float32 on the CPU. The model's dense weights are restored afterwards."""
    import torch

    from .model import build_units
    from .pruning.masks import DenseStore, PruneState
    from .pruning.materialize import materialize

    units = build_units(model, "structured", [])
    st = PruneState(units, "structured")
    st.load(mask_file)
    mat, _ = materialize(model, st, mc)
    n_mat = int(sum(p.numel() for p in mat.parameters()))

    def logits(m):
        with torch.no_grad():
            return [m(input_ids=x, use_cache=False).logits[0].float().cpu() for x in ids]

    ld = logits(model)
    store = DenseStore(units)
    st.apply(store)
    lm = logits(model)
    lt = logits(mat)
    PruneState(units, "structured").apply(store)  # every channel kept: the dense weights back
    del store, mat
    gc.collect()
    torch.cuda.empty_cache()
    return {"dense": ld, "masked": lm, "materialized": lt, "materialized_parameters": n_mat,
            "dtype": str(next(model.parameters()).dtype)}


def flips(lm: list, lt: list, tok) -> list[dict]:
    """Positions where the masked and the materialized model disagree on the top-1 token, with both models' top-2
    margins and the margin between the two competing tokens."""
    out = []
    for i, (a, b) in enumerate(zip(lm, lt)):
        for p in (a.argmax(-1) != b.argmax(-1)).nonzero().flatten().tolist():
            va, ia = a[p].topk(2)
            vb, ib = b[p].topk(2)
            ta, tb = int(ia[0]), int(ib[0])
            out.append({"prompt": i, "position": p, "masked_top1": tok.decode([ta]), "materialized_top1": tok.decode([tb]),
                        "masked_top2_margin": float(va[0] - va[1]), "materialized_top2_margin": float(vb[0] - vb[1]),
                        "masked_margin_between_competitors": float(a[p, ta] - a[p, tb]),
                        "materialized_margin_between_competitors": float(b[p, tb] - b[p, ta]),
                        "max_abs_diff_at_position": float((b[p] - a[p]).abs().max())})
    return out


def float32_check(model, mc: dict, mask_file: str, ids: list) -> dict:
    """The logits check with both models in float32: a float32 copy of the dense model (bf16 -> fp32 is exact), masked
    and materialized from it."""
    import copy

    import torch

    m32 = copy.deepcopy(model).float()
    r = checkpoint_logits(m32, mc, mask_file, ids)
    del m32
    gc.collect()
    torch.cuda.empty_cache()
    rows = [hw.logit_metrics(a, b) for a, b in zip(r["masked"], r["materialized"])]
    pos = sum(x["positions"] for x in rows)
    return {"dtype": r["dtype"], "prompts": rows, "rel_l2": [x["rel_l2"] for x in rows],
            "top1_agreement": sum(x["top1_agree"] for x in rows) / pos, "top1_agree": sum(x["top1_agree"] for x in rows),
            "positions": pos, "masked_vs_dense_rel_l2": [hw.logit_metrics(a, b)["rel_l2"] for a, b in zip(r["dense"], r["masked"])],
            "materialized_parameters": r["materialized_parameters"]}


STOPPED_RUN = {"mask_hash": "d4e8a03092a69a701eb3", "top1_agree": 69, "positions": 73,
               "rel_l2": [0.01104423776268959, 0.018563680350780487, 0.01620008610188961],
               "max_abs": [0.5, 0.515625, 0.625], "source": "study1/run.log (launch 1, stopped)"}


def diagnose(cfg: dict, model_key: str, mask_hash: str) -> Path:
    import torch

    from . import unstructured_feasibility as uf
    from .model import build_units, load_model, load_tokenizer
    from .pruning.reload import fingerprint

    S = _S(cfg)
    code = hx._require_clean_pushed()
    st0 = hw.guard(cfg)
    t_start = time.time()
    ok = False
    try:
        g = distinct(runs(cfg))
        c0 = g[(model_key, mask_hash)][0]["certified"]
        mc = load_config(str(REPO / S["models"][model_key]["config"]))
        files = uf.verify_model_files({"model": mc["model"], "model_files": mc["confirmatory"]["model_files"]})
        if sha256_file(c0["mask_file"]) != c0["mask_sha256"]:
            raise SystemExit("the mask file changed")
        model = load_model(mc)
        tok = load_tokenizer(mc)
        dev = next(model.parameters()).device
        prompts = hw._H(cfg)["logits_check"]["prompts"]
        ids = [tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for p in prompts]
        fp0 = fingerprint(build_units(model, "structured", []))
        bf = checkpoint_logits(model, mc, c0["mask_file"], ids)
        restored = fingerprint(build_units(model, "structured", [])) == fp0
        rows = [hw.logit_metrics(a, b) for a, b in zip(bf["masked"], bf["materialized"])]
        pos = sum(x["positions"] for x in rows)
        fl = flips(bf["masked"], bf["materialized"], tok)
        largest = max(x["max_abs"] for x in rows)
        f32 = float32_check(model, mc, c0["mask_file"], ids)
        cond1 = all(x <= float(S["fallback"]["float32_rel_l2_max"]) for x in f32["rel_l2"])
        cond2 = all(max(f["masked_top2_margin"], f["materialized_top2_margin"]) < largest for f in fl)
        res = {"label": LABEL, "code": code, "model": model_key, "mask_hash": mask_hash, "mask_file": c0["mask_file"],
               "runs": [r["run_id"] for r in g[(model_key, mask_hash)]], "pin": mc["model"], "weights": files,
               "prompts": prompts, "tokens": [int(x.shape[1]) for x in ids],
               "bf16": {"dtype": bf["dtype"], "prompts": rows, "top1_agree": sum(x["top1_agree"] for x in rows), "positions": pos,
                        "top1_agreement": sum(x["top1_agree"] for x in rows) / pos, "rel_l2": [x["rel_l2"] for x in rows],
                        "largest_abs_diff_all_positions": largest, "flips": fl, "dense_restored": restored,
                        "materialized_parameters": bf["materialized_parameters"],
                        "reproduces_stopped_run": (sum(x["top1_agree"] for x in rows) == STOPPED_RUN["top1_agree"]
                                                   and pos == STOPPED_RUN["positions"])},
               "float32": f32, "stopped_run": STOPPED_RUN,
               "conditions": {"float32_rel_l2_le": float(S["fallback"]["float32_rel_l2_max"]),
                              "float32_rel_l2_ok": cond1,
                              "every_bf16_flip_margin_below_largest_bf16_diff": cond2,
                              "margin_rule": "both models' top-2 margins at each flip < the largest |materialized - masked| "
                                             "bf16 logit difference over all positions",
                              "both": cond1 and cond2},
               "card": {"start": st0, "end": hw.card_state(int(hw._H(cfg)["card"]))}, "meta": hw._meta()}
        atomic_write_json(out_dir(cfg) / f"diagnose_{mask_hash}.json", res)
        ok = True
    finally:
        _account_study1(cfg, "diagnose", t_start, ok)
    return out_dir(cfg) / f"diagnose_{mask_hash}.json"


# ============================================================================ resume (GPU): the fallback, the rest
def logits_with_fallback(cfg: dict, model, mc: dict, mask_file: str, ids: list, tok) -> dict:
    """The plan's bf16 logits check; on a failure of its top-1 criterion only, the fallback of
    docs/hw_followup_study1_plan.md (float32 relative L2 <= 1e-3, and every bf16 flip's margins below the largest bf16
    logit difference). Any other failure stops the run."""
    L, S = hw._H(cfg)["logits_check"], _S(cfg)
    bf = checkpoint_logits(model, mc, mask_file, ids)
    rows = [hw.logit_metrics(a, b) for a, b in zip(bf["masked"], bf["materialized"])]
    pos = sum(x["positions"] for x in rows)
    agree = sum(x["top1_agree"] for x in rows) / pos
    l2_ok = all(x["rel_l2"] <= float(L["rel_l2_max"]) for x in rows)
    top1_ok = agree >= float(L["top1_agreement_min"])
    rec = {"bf16": {"prompts": rows, "positions": pos, "top1_agree": sum(x["top1_agree"] for x in rows), "top1_agreement": agree,
                    "rel_l2": [x["rel_l2"] for x in rows], "rel_l2_ok": l2_ok, "top1_ok": top1_ok,
                    "masked_vs_dense_rel_l2": [hw.logit_metrics(a, b)["rel_l2"] for a, b in zip(bf["dense"], bf["masked"])]},
           "materialized_parameters": bf["materialized_parameters"], "fallback_used": False}
    if l2_ok and top1_ok:
        rec["accepted_by"] = "bf16 check"
        return rec
    if not l2_ok:
        raise SystemExit(f"bf16 relative L2 above {L['rel_l2_max']}: {rec['bf16']['rel_l2']}: stop and report")
    fl = flips(bf["masked"], bf["materialized"], tok)
    largest = max(x["max_abs"] for x in rows)
    f32 = float32_check(model, mc, mask_file, ids)
    c1 = all(x <= float(S["fallback"]["float32_rel_l2_max"]) for x in f32["rel_l2"])
    c2 = all(max(f["masked_top2_margin"], f["materialized_top2_margin"]) < largest for f in fl)
    rec.update({"fallback_used": True, "bf16_flips": fl, "bf16_largest_abs_diff": largest, "float32": f32,
                "fallback_conditions": {"float32_rel_l2_ok": c1, "flip_margins_below_largest_diff": c2}})
    if not (c1 and c2):
        raise SystemExit(f"the float32 fallback fails (relative L2 ok {c1}, margins ok {c2}): a real materialization "
                         "difference: stop and report")
    rec["accepted_by"] = "float32 fallback (docs/hw_followup_study1_plan.md)"
    return rec


def resume(cfg: dict) -> Path:
    """After the first launch stopped: every checkpoint's logits check re-run and recorded (fallback where the rule
    allows); Granite dense re-scored once (it must equal the first launch's answers); only checkpoints without answers
    scored; results.json for all eight from the answer files. New files only."""
    import torch

    from . import unstructured_feasibility as uf
    from .eval.freebaseqa import evaluate
    from .model import load_model, load_tokenizer
    from .nm_generation import paired
    from .population_regate import population_bounds
    from .pruning.masks import PruneState
    from .pruning.materialize import materialize
    from .model import build_units

    S, H = _S(cfg), hw._H(cfg)
    GF, G = cfg["study2_generation"]["fqa"], cfg["study2_generation"]
    code = hx._require_clean_pushed()
    st0 = hw.guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    ok = False
    try:
        rows, fewshot, src = hx._fqa_inputs(cfg)
        rs = runs(cfg)
        g = distinct(rs)
        mnt, ibs = int(GF["max_new_tokens"]), int(GF["initial_bs"])
        B, bseed, al = int(H["fqa"]["bootstrap"]), int(H["fqa"]["bootstrap_seed"]), float(G["alpha"])
        prompts = H["logits_check"]["prompts"]
        res: dict = {"label": LABEL, "code": code, "items": src, "settings": {"max_new_tokens": mnt, "initial_bs": ibs,
                                                                             "bootstrap": B, "bootstrap_seed": bseed,
                                                                             "alpha_each_side": al},
                     "launches": {"1": "the first run (commit 46ad1a8): dense twice per model (identical), six checkpoints "
                                       "scored, stopped by the bf16 top-1 criterion on d4e8a030",
                                  "2": "this resume: every logits check re-run; the two remaining checkpoints scored"},
                     "models": {}, "checkpoints": []}
        for key, M in S["models"].items():
            mc = load_config(str(REPO / M["config"]))
            files = uf.verify_model_files({"model": mc["model"], "model_files": mc["confirmatory"]["model_files"]})
            model = load_model(mc)
            tok = load_tokenizer(mc)
            dev = next(model.parameters()).device
            ids = [tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for p in prompts]
            total = int(sum(p.numel() for p in model.parameters()))
            if {r["dense_parameters"] for r in rs if r["model"] == key} != {total}:
                raise SystemExit(f"{key}: dense parameter count differs from Study 1: stop and report")
            dp = od / "answers" / f"{key}_dense_fqa.json"
            with open(dp, encoding="utf-8") as fh:
                dense = json.load(fh)
            mine = [(mk, mh, v) for (mk, mh), v in g.items() if mk == key]
            todo = [x for x in mine if not (od / "answers" / f"{key}_{x[1]}_fqa.json").exists()]

            def score(m) -> tuple[dict, float]:
                store: dict = {}
                t0 = time.perf_counter()
                r = evaluate(m, tok, rows, fewshot, store, mnt, ibs)
                torch.cuda.synchronize()
                if store:
                    raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): stop and report")
                if set(r) != {x["qid"] for x in rows}:
                    raise SystemExit("FreebaseQA returned a different item set")
                return {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])} for q, v in sorted(r.items())}, time.perf_counter() - t0

            drec = {"answers_file": str(dp), "answers_sha256": sha256_file(dp), "scored_in": "launch 1 (twice, identical)"}
            if todo:  # new scoring is paired with dense: re-score dense once in this process; it must equal launch 1
                again, ta = score(model)
                rp = od / "answers" / f"{key}_dense_recheck_fqa.json"
                atomic_write_json(rp, again)
                diff = [q for q in dense if dense[q] != again.get(q)]
                if diff or set(again) != set(dense):
                    raise SystemExit(f"{key}: dense FreebaseQA differs from launch 1 on {len(diff)} items: stop and report")
                drec.update({"recheck_file": str(rp), "recheck_sha256": sha256_file(rp), "recheck_equals_launch1": True,
                             "recheck_seconds": ta})
            qids = sorted(dense)
            dv = np.array([dense[q]["correct"] for q in qids])
            res["models"][key] = {"pin": mc["model"], "weights": files, "parameters": total,
                                  "dense": {"accuracy": float(dv.mean()), "correct": int(dv.sum()), **drec}}
            for _, mh, members in mine:
                c0 = members[0]["certified"]
                if sha256_file(c0["mask_file"]) != c0["mask_sha256"]:
                    raise SystemExit(f"{mh}: the mask file changed")
                lc = logits_with_fallback(cfg, model, mc, c0["mask_file"], ids, tok)
                if lc["materialized_parameters"] != total - c0["params_removed"]:
                    raise SystemExit(f"{key} {mh}: materialized parameter count is wrong: stop and report")
                ap = od / "answers" / f"{key}_{mh}_fqa.json"
                if ap.exists():
                    scored_in, ts = "launch 1", None
                else:
                    units = build_units(model, "structured", [])
                    st = PruneState(units, "structured")
                    st.load(c0["mask_file"])
                    mat, _ = materialize(model, st, mc)
                    ans, ts = score(mat)
                    atomic_write_json(ap, ans)
                    scored_in = "launch 2"
                    del mat, st
                    gc.collect()
                    torch.cuda.empty_cache()
                with open(ap, encoding="utf-8") as fh:
                    ans = json.load(fh)
                cv = np.array([ans[q]["correct"] for q in qids])
                pr = paired({q: dense[q]["correct"] for q in qids}, {q: ans[q]["correct"] for q in qids})
                lo, hi = hw.paired_bootstrap(dv, cv, B, bseed)
                lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], al, al)
                res["checkpoints"].append({"model": key, "mask_hash": mh, "runs": [r["run_id"] for r in members],
                                           "mask_file_used": c0["mask_file"], "params_removed": c0["params_removed"],
                                           "share_of_all": c0["share_of_all"],
                                           "materialized_parameters": lc["materialized_parameters"], "logits_check": lc,
                                           "fqa": {"accuracy": float(cv.mean()), **pr, "bootstrap_ci95_points": [lo, hi],
                                                   "cp_bounds_points": [100 * lb, 100 * ub], "answers_file": str(ap),
                                                   "answers_sha256": sha256_file(ap), "scored_in": scored_in, "seconds": ts}})
                log.info("%s %s: %s; FreebaseQA loss %+.2f", key, mh, lc["accepted_by"], pr["loss_points"])
            del model
            gc.collect()
            torch.cuda.empty_cache()
        res["runs"] = rs
        res["card"] = {"start": st0, "end": hw.card_state(int(H["card"]))}
        res["meta"] = hw._meta()
        atomic_write_json(od / "results.json", res)
        ok = True
    finally:
        _account_study1(cfg, "resume", t_start, ok)
    return od / "results.json"


# ============================================================================ format (CPU)
def format_check(cfg: dict) -> Path:
    from .eval.freebaseqa import normalize
    from .model import load_tokenizer

    S = _S(cfg)
    od = out_dir(cfg)
    R = read_json(od / "results.json")
    rows, fewshot, _ = hx._fqa_inputs(cfg)
    by = {r["qid"]: r for r in rows}
    cap = int(cfg["study2_generation"]["fqa"]["max_new_tokens"])
    out: dict = {"label": LABEL, "definitions": "as extra/format_check.json (hw_followup_extra.format_check)", "models": {},
                 "checkpoints": []}

    def load(p: str, sha: str) -> dict:
        if sha256_file(p) != sha:
            raise SystemExit(f"{p} differs from its recorded hash")
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def stats(a: dict, ntok) -> dict:
        qids = sorted(a)
        lens = [ntok(a[q]["pred"]) for q in qids]
        at_cap = {q for q in qids if ntok(" " + a[q]["pred"]) >= cap - 1}
        marker = {q for q in qids if hx.has_marker(a[q]["pred"])}
        reuse = {q for q in qids if hx.exemplar_reuse(a[q]["pred"], fewshot)}
        if any(bool(a[q]["correct"]) != (normalize(a[q]["pred"]) in {normalize(x) for x in by[q]["answers"]}) for q in qids):
            raise SystemExit("the stored correctness differs from the scorer's rule")
        return {"n": len(qids), "correct": sum(bool(a[q]["correct"]) for q in qids), "empty": sum(a[q]["pred"] == "" for q in qids),
                "first_line_at_cap": len(at_cap), "prompt_marker": len(marker), "exemplar_reuse": len(reuse),
                "exemplar_reuse_correct": sum(bool(a[q]["correct"]) for q in reuse),
                "does_not_stop_any": len(at_cap | marker | reuse), "median_tokens": float(np.median(lens)),
                "mean_tokens": float(np.mean(lens)), "max_tokens": int(max(lens)), "tokens_over_8": sum(x > 8 for x in lens),
                "lenient_correct": sum(hx.lenient_match(a[q]["pred"], by[q]["answers"]) for q in qids),
                "contains_correct": sum(hx.contains_match(a[q]["pred"], by[q]["answers"]) for q in qids)}

    for key, M in S["models"].items():
        mc = load_config(str(REPO / M["config"]))
        tok = load_tokenizer(mc)

        def ntok(s: str) -> int:
            return len(tok(s, add_special_tokens=False)["input_ids"])

        D = R["models"][key]["dense"]
        d = load(D["answers_file"], D["answers_sha256"])
        out["models"][key] = {"dense": stats(d, ntok), "tokenizer": f"{mc['model']['name_or_path']}@{mc['model']['revision']}"}
        for ck in R["checkpoints"]:
            if ck["model"] != key:
                continue
            c = load(ck["fqa"]["answers_file"], ck["fqa"]["answers_sha256"])
            lost = sorted(q for q in d if d[q]["correct"] and not c[q]["correct"])
            if len(lost) != ck["fqa"]["lost"]:
                raise SystemExit(f"{key} {ck['mask_hash']}: lost count differs from the result record")
            pick = hx.sample_lost(lost, int(S["sample"]), int(S["seed"]))
            out["checkpoints"].append({
                "model": key, "mask_hash": ck["mask_hash"], "runs": ck["runs"], "pruned": stats(c, ntok),
                "lost": {"n": len(lost), "lenient_correct": sum(hx.lenient_match(c[q]["pred"], by[q]["answers"]) for q in lost),
                         "contains_correct": sum(hx.contains_match(c[q]["pred"], by[q]["answers"]) for q in lost),
                         "exemplar_reuse": sum(bool(hx.exemplar_reuse(c[q]["pred"], fewshot)) for q in lost),
                         "empty": sum(c[q]["pred"] == "" for q in lost)},
                "sample": [{"qid": q, "question": by[q]["question"], "answers": by[q]["answers"], "dense": d[q]["pred"],
                            "pruned": c[q]["pred"], "exemplar_reuse": hx.exemplar_reuse(c[q]["pred"], fewshot),
                            "contains_gold": hx.contains_match(c[q]["pred"], by[q]["answers"])} for q in pick]})
    out["sample_rule"] = {"k": int(S["sample"]), "seed": int(S["seed"]),
                          "rule": "lost ids sorted; numpy default_rng(seed).choice(n, k, replace=False); listed in id order"}
    out["meta"] = hw._meta()
    atomic_write_json(od / "format_check.json", out)
    return od / "format_check.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capprune.hw_followup_study1", description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["check", "run", "format", "diagnose", "resume"])
    ap.add_argument("--config", default=str(REPO / "configs" / "hw_followup_study1.yaml"))
    ap.add_argument("--model", default="granite-3.3-2b", help="diagnose: the model key")
    ap.add_argument("--mask", default="d4e8a03092a69a701eb3", help="diagnose: the checkpoint's mask hash")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.phase == "diagnose":
        print(diagnose(cfg, a.model, a.mask))
        return 0
    print({"check": check, "run": run, "format": format_check, "resume": resume}[a.phase](cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
