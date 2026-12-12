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
        hx._account(cfg, "study1", t_start, ok)  # extra/gpu_time.jsonl is the follow-ups' GPU ledger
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
    ap.add_argument("phase", choices=["check", "run", "format"])
    ap.add_argument("--config", default=str(REPO / "configs" / "hw_followup_study1.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    print({"check": check, "run": run, "format": format_check}[a.phase](cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
