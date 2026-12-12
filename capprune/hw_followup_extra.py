"""Follow-up checks on the hardware follow-up: EXPLORATORY, descriptive (docs/hw_followup_report.md, addendum). Nothing
here is certified; the recorded Task B and Task C scores and every existing file are read only. New outputs go to
``<hw_followup.out_dir>/extra/``.

``python -m capprune.hw_followup_extra <phase> --config configs/hw_followup_extra.yaml``:

* ``format``        (CPU) Task C's stored FreebaseQA answers (dense and step 18). Per model: empty answers; answers that
                    do not stop at the answer (the stored first line runs to the 24-token cap, carries a prompt marker
                    ``Q:``/``A:``, or repeats an exemplar's answer or question text); median length in tokens. The lost
                    items under an independent Unicode-aware case-, punctuation- and article-insensitive match, and under
                    whole-word containment (description only). 25 lost items drawn with ``default_rng(0)``.
* ``trajectory``    (GPU, card 0) Part D steps 5, 10 and 15: each mask file verified against the journal, materialized,
                    parameter count and logits checked, scored on the 2,000 FreebaseQA DEV items with Task C's scorer,
                    settings and batches, paired with dense (whose answers must equal the recorded ones).
* ``decode-bound``  (CPU) Task B's absolute prefill and decode times and the weight-read lower bound per token
                    (weight bytes / the card's spec memory bandwidth).

The scorer (``eval/freebaseqa.py``) stores only the first line of each generation (``split("\\n")[0].strip()``), so text
after a line break was never recorded; the format check reports what the stored first lines show.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import string
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from . import hw_followup as hw
from .config import data_dir, load_config, resolve_path
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("hw_followup_extra")
LABEL = "EXPLORATORY, descriptive (follow-up checks on the hardware follow-up; recorded scores unchanged)"
REPO = Path(__file__).resolve().parents[1]
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def _E(cfg: dict) -> dict:
    return cfg["hw_followup_extra"]


def out_dir(cfg: dict) -> Path:
    return hw.out_dir(cfg) / _E(cfg)["out_subdir"]


# ============================================================================ pure rules (CPU-tested)
def norm_lenient(s: str) -> str:
    """Case-, punctuation- and article-insensitive, written independently of the scorer: NFKC, casefold, every Unicode
    punctuation character (category P*) and every ASCII punctuation character removed, the articles a/an/the removed,
    whitespace collapsed."""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P") and ch not in string.punctuation)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def lenient_match(pred: str, golds: list[str]) -> bool:
    p = norm_lenient(pred)
    return any(p == norm_lenient(g) for g in golds)


def contains_match(pred: str, golds: list[str]) -> bool:
    """A gold answer appears in the prediction as whole words (both normalized with ``norm_lenient``)."""
    p = f" {norm_lenient(pred)} "
    return any(norm_lenient(g) and f" {norm_lenient(g)} " in p for g in golds)


def exemplar_reuse(pred: str, fewshot: list[dict]) -> str | None:
    """How the stored answer repeats exemplar text, or None: an exemplar's answer (equal or contained, whole words), or at
    least two words of an exemplar's question in order."""
    p = norm_lenient(pred)
    if not p:
        return None
    for e in fewshot:
        for a in e["answers"]:
            na = norm_lenient(a)
            if na and (p == na or f" {na} " in f" {p} "):
                return "exemplar answer"
    if len(p.split()) >= 2:
        for e in fewshot:
            if f" {p} " in f" {norm_lenient(e['question'])} ":
                return "exemplar question text"
    return None


def has_marker(pred: str) -> bool:
    return bool(re.search(r"(^|\s)(Q|A):", pred))


def sample_lost(lost_qids: list[str], k: int, seed: int) -> list[str]:
    """``k`` lost items: the ids sorted, ``default_rng(seed).choice(n, k, replace=False)``, listed in id order."""
    ids = sorted(lost_qids)
    idx = np.random.default_rng(seed).choice(len(ids), size=min(k, len(ids)), replace=False)
    return [ids[i] for i in sorted(idx.tolist())]


def bound_ms(weight_bytes: int, bandwidth_bytes_per_s: float) -> float:
    return 1000.0 * weight_bytes / bandwidth_bytes_per_s


# ============================================================================ shared inputs
def _fqa_inputs(cfg: dict):
    """The DEV rows (from fqa_final.jsonl; fqa_dev.jsonl is never read) and the five exemplars, hash-checked."""
    from . import study2 as s2
    from . import study2_generation as s2g
    from .confirmatory import _read_jsonl
    from .nm_generation import dev_rows

    GF = cfg["study2_generation"]["fqa"]
    dd = data_dir(s2.model_rc(cfg, hw._H(cfg)["masks"]["model"]))
    man = read_json(dd / "manifest.json")

    def verified(name: str, pinned: str) -> Path:
        if name == "fqa_dev.jsonl":
            raise SystemExit("fqa_dev.jsonl is never read")
        p = dd / name
        h = sha256_file(p)
        if h != man["files"][name]["sha256"] or h != pinned:
            raise SystemExit(f"{p} differs from its manifest or its pinned hash")
        return p

    fp = verified(GF["file"], GF["file_sha256"])
    fsp = verified(GF["fewshot_file"], GF["fewshot_sha256"])
    rows = dev_rows(_read_jsonl(fp), s2g.dev_split(cfg))
    return rows, _read_jsonl(fsp), {"file": str(fp), "file_sha256": sha256_file(fp), "fewshot_file": str(fsp),
                                   "fewshot_sha256": sha256_file(fsp)}


def _answers(path: Path, sha: str) -> dict:
    if sha256_file(path) != sha:
        raise SystemExit(f"{path} differs from its recorded hash")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ============================================================================ 1. format check (CPU)
def format_check(cfg: dict) -> Path:
    from .eval.freebaseqa import normalize
    from .model import load_tokenizer

    E = _E(cfg)["format"]
    od = out_dir(cfg)
    F = read_json(hw.out_dir(cfg) / "fqa.json")
    ans = {"dense": _answers(Path(F["dense"]["answers_file"]), F["dense"]["answers_sha256"]),
           "step18": _answers(Path(F["step18_fqa"]["answers_file"]), F["step18_fqa"]["answers_sha256"])}
    rows, fewshot, src = _fqa_inputs(cfg)
    by = {r["qid"]: r for r in rows}
    if any(set(a) != set(by) for a in ans.values()):
        raise SystemExit("the stored answers do not cover the DEV items")
    _, rc = hw._partd(cfg)
    tok = load_tokenizer(rc)
    cap = int(cfg["study2_generation"]["fqa"]["max_new_tokens"])

    def ntok(s: str) -> int:
        return len(tok(s, add_special_tokens=False)["input_ids"])

    per: dict = {}
    for m, a in ans.items():
        qids = sorted(a)
        lens = [ntok(a[q]["pred"]) for q in qids]
        at_cap = [q for q in qids if ntok(" " + a[q]["pred"]) >= cap - 1]  # the generation starts after "A:"
        marker = [q for q in qids if has_marker(a[q]["pred"])]
        reuse = {q: exemplar_reuse(a[q]["pred"], fewshot) for q in qids}
        reuse = {q: v for q, v in reuse.items() if v}
        scorer = [q for q in qids if normalize(a[q]["pred"]) in {normalize(g) for g in by[q]["answers"]}]
        if (len(scorer) != sum(bool(a[q]["correct"]) for q in qids)
                or any(bool(a[q]["correct"]) != (q in set(scorer)) for q in qids)):
            raise SystemExit(f"{m}: the stored correctness differs from the scorer's rule")
        not_stop = sorted(set(at_cap) | set(marker) | set(reuse))
        per[m] = {"n": len(qids), "correct_recorded": len(scorer),
                  "empty": sum(1 for q in qids if a[q]["pred"] == ""),
                  "first_line_at_cap": len(at_cap), "prompt_marker": len(marker), "exemplar_reuse": len(reuse),
                  "exemplar_reuse_kinds": {k: sum(1 for v in reuse.values() if v == k) for k in sorted(set(reuse.values()))},
                  "does_not_stop_any": len(not_stop),
                  "median_tokens": float(np.median(lens)), "mean_tokens": float(np.mean(lens)), "max_tokens": int(max(lens)),
                  "tokens_over_8": int(sum(1 for x in lens if x > 8)),
                  "lenient_correct": sum(1 for q in qids if lenient_match(a[q]["pred"], by[q]["answers"])),
                  "contains_correct": sum(1 for q in qids if contains_match(a[q]["pred"], by[q]["answers"])),
                  "examples": {"at_cap": [{"qid": q, "pred": a[q]["pred"]} for q in at_cap[:5]],
                               "exemplar_reuse": [{"qid": q, "pred": a[q]["pred"], "kind": reuse[q]} for q in list(reuse)[:8]]}}
    d, c = ans["dense"], ans["step18"]
    lost = sorted(q for q in d if d[q]["correct"] and not c[q]["correct"])
    gained = sorted(q for q in d if c[q]["correct"] and not d[q]["correct"])
    if len(lost) != F["paired"]["lost"] or len(gained) != F["paired"]["gained"]:
        raise SystemExit("lost/gained differ from the recorded Task C counts")
    lost_len = [len(norm_lenient(c[q]["pred"]).split()) for q in lost]
    lost_info = {"n": len(lost),
                 "lenient_correct": [q for q in lost if lenient_match(c[q]["pred"], by[q]["answers"])],
                 "contains_correct": [q for q in lost if contains_match(c[q]["pred"], by[q]["answers"])],
                 "empty": sum(1 for q in lost if c[q]["pred"] == ""),
                 "first_line_at_cap": sum(1 for q in lost if ntok(" " + c[q]["pred"]) >= cap - 1),
                 "exemplar_reuse": sum(1 for q in lost if exemplar_reuse(c[q]["pred"], fewshot)),
                 "median_words": float(np.median(lost_len))}
    pick = sample_lost(lost, int(E["sample"]), int(E["seed"]))
    sample = [{"qid": q, "question": by[q]["question"], "answers": by[q]["answers"], "dense": d[q]["pred"],
               "step18": c[q]["pred"], "step18_exemplar_reuse": exemplar_reuse(c[q]["pred"], fewshot),
               "step18_contains_gold": contains_match(c[q]["pred"], by[q]["answers"])} for q in pick]
    res = {"label": LABEL, "inputs": {**src, "dense_answers": F["dense"]["answers_file"],
                                      "dense_answers_sha256": F["dense"]["answers_sha256"],
                                      "step18_answers": F["step18_fqa"]["answers_file"],
                                      "step18_answers_sha256": F["step18_fqa"]["answers_sha256"],
                                      "tokenizer": f"{rc['model']['name_or_path']}@{rc['model']['revision']}"},
           "stored_text": "the first line of each generation, stripped (eval/freebaseqa.py); later lines were not recorded",
           "definitions": {"first_line_at_cap": f"' ' + stored answer re-encodes to >= {cap - 1} tokens: no line break or EOS "
                                                f"within the {cap}-token cap (approximate: re-encoding may merge tokens)",
                           "prompt_marker": "the stored answer contains 'Q:' or 'A:' at a word start",
                           "exemplar_reuse": "the stored answer equals or contains an exemplar's answer (whole words), or "
                                             "is >= 2 words of an exemplar's question in order",
                           "lenient": "NFKC + casefold + Unicode and ASCII punctuation removed + a/an/the removed, equal",
                           "contains": "a lenient-normalized gold answer appears in the lenient-normalized answer as whole "
                                       "words (looser than asked; description only)",
                           "median_tokens": "the stored answer re-encoded with the model's tokenizer, no special tokens"},
           "per_model": per, "lost": lost_info, "gained_n": len(gained),
           "sample": {"k": int(E["sample"]), "seed": int(E["seed"]),
                      "rule": "lost ids sorted; numpy default_rng(seed).choice(n, k, replace=False); listed in id order",
                      "items": sample},
           "meta": hw._meta()}
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "format_check.json", res)
    return od / "format_check.json"


# ============================================================================ 2. trajectory (GPU)
def verify_step(cfg: dict, step: int) -> dict:
    """Part D step ``step``'s mask file: SHA-256 against reference_order.json and its sidecar; its CAP-Prune hash against
    the journal's trial_mask_hash and the scored step; the journal against the frozen order; the parameter counts."""
    from . import allocation_partd as pd
    from .confirmatory import _mask_file_hash

    P, _ = hw._partd(cfg)
    od = pd.out_dir(P)
    pj = read_json(od / "partd.json")
    srec = [s for s in pj["steps"] if int(s["step"]) == int(step)]
    ref = read_json(od / "reference_order.json")
    o = ref["order"][int(step) - 1]
    rd = Path(ref["run_dir"])
    jsha = sha256_file(rd / "journal.jsonl")
    its = {int(j["iteration"]): j for j in (json.loads(x) for x in (rd / "journal.jsonl").read_text(encoding="utf-8").splitlines()
                                             if x.strip()) if j.get("type") == "iteration"}
    j = its[int(o["iteration"])]
    mf = Path(o["mask_file"])
    fsha = sha256_file(mf)
    side = mf.with_suffix(".sha256")
    side_sha = side.read_text(encoding="utf-8").split()[0] if side.exists() else None
    mh = _mask_file_hash(mf)
    t = read_json(od / "eval" / "steps" / f"T{int(step):02d}.json")
    total = int(pj["total_parameters"])
    checks = {"partd_json_has_step": len(srec) == 1, "reference_step": int(o["step"]) == int(step),
              "journal_sha256_equals_reference": jsha == ref["journal_sha256"],
              "journal_outcome_accept": j["outcome"] == "accept",
              "params_removed_agree": bool(srec) and int(j["params_removed"]) == int(o["params_removed"]) == int(srec[0]["params_removed"]),
              "file_sha256_equals_reference": fsha == o["mask_sha256"],
              "file_sha256_equals_sidecar": side_sha == fsha,
              "mask_hash_equals_journal": mh == j["trial_mask_hash"] == o["mask_hash"],
              "mask_hash_equals_scored_step": t["mask_hash"] == mh,
              "scored_materialized_parameters": int(t["materialized_parameters"]) == total - int(o["params_removed"])}
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit(f"Part D step {step}: checks failed: {bad}: stop and report")
    return {"step": int(step), "iteration": int(o["iteration"]), "cand_id": o["cand_id"], "mask_file": str(mf),
            "mask_sha256": fsha, "mask_hash": mh, "journal_sha256": jsha, "params_removed": int(o["params_removed"]),
            "total_parameters": total, "share_of_all": int(o["params_removed"]) / total, "checks": checks,
            "mmlu": {"source": str(od / "eval" / "steps" / f"T{int(step):02d}.json"), "loss_points": t["loss_points"],
                     "worst_points": 100 * t["worst"], "counts_n_lost_gained": t["counts"], "ppl_trial": t["ppl_trial"]}}


def _require_clean_pushed() -> dict:
    head = hw._git("rev-parse", "HEAD")
    branch = hw._git("rev-parse", "--abbrev-ref", "HEAD")
    if hw._git("status", "--porcelain") != "":
        raise SystemExit("commit first: the tree is not clean")
    if f"origin/{branch}" not in hw._git("branch", "-r", "--contains", head).split():
        raise SystemExit(f"push {head[:12]} to origin/{branch} first")
    return {"commit": head, "branch": branch}


def _account(cfg: dict, phase: str, t0: float, ok: bool, **extra) -> None:
    p = out_dir(cfg) / "gpu_time.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"phase": phase, "card": int(hw._H(cfg)["card"]), "started": t0, "seconds": time.time() - t0,
                             "finished_ok": ok, "commit": hw.process_git()["commit"], **extra}) + "\n")


def trajectory(cfg: dict) -> Path:
    import torch

    from . import allocation_partd as pd
    from . import study2 as s2
    from .eval.freebaseqa import evaluate
    from .model import build_units, load_model, load_tokenizer
    from .nm_generation import paired
    from .population_regate import population_bounds
    from .pruning.masks import PruneState
    from .pruning.materialize import materialize

    H, X = hw._H(cfg), _E(cfg)
    GF, G = cfg["study2_generation"]["fqa"], cfg["study2_generation"]
    code = _require_clean_pushed()
    st0 = hw.guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    ok = False
    try:
        rows, fewshot, src = _fqa_inputs(cfg)
        F = read_json(hw.out_dir(cfg) / "fqa.json")
        recorded = _answers(resolve_path(cfg, H["fqa"]["dense_record"]), H["fqa"]["dense_record_sha256"])
        verified = {s: verify_step(cfg, s) for s in X["steps"]}  # every file before any model is loaded
        P, rc = hw._partd(cfg)
        pin8 = s2.model_rc(cfg, H["masks"]["model"])["model"]
        for k in ("name_or_path", "revision", "dtype", "attn_implementation"):
            if str(rc["model"].get(k)) != str(pin8.get(k)):
                raise SystemExit(f"Part D's run config differs from the Study 2 pin in {k}")
        files = pd.model_record(P)
        model = load_model(rc)
        tok = load_tokenizer(rc)
        units = build_units(model, "structured", rc["pruning"].get("eligible", []))
        total = int(sum(p.numel() for p in model.parameters()))
        if total != int(H["partd"]["total_parameters"]):
            raise SystemExit(f"dense has {total} parameters")
        mnt, ibs = int(GF["max_new_tokens"]), int(GF["initial_bs"])

        def run(m) -> tuple[dict, float]:
            store: dict = {}
            t0 = time.perf_counter()
            r = evaluate(m, tok, rows, fewshot, store, mnt, ibs)
            torch.cuda.synchronize()
            if store:
                raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): stop and report")
            if set(r) != {x["qid"] for x in rows}:
                raise SystemExit("FreebaseQA returned a different item set")
            return {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])} for q, v in sorted(r.items())}, time.perf_counter() - t0

        dense, td = run(model)
        diff = [q for q in dense if dense[q] != recorded.get(q)]
        (od / "trajectory").mkdir(parents=True, exist_ok=True)
        atomic_write_json(od / "trajectory" / "dense_fqa.json", dense)
        if diff or set(recorded) != set(dense):
            raise SystemExit(f"dense FreebaseQA differs from the recorded answers on {len(diff)} items: stop and report")
        qids = sorted(dense)
        dv = np.array([dense[q]["correct"] for q in qids])
        out_steps = []
        for s in X["steps"]:
            v = verified[s]
            st = PruneState(units, "structured")
            st.load(v["mask_file"])
            if sha256_file(v["mask_file"]) != v["mask_sha256"]:
                raise SystemExit(f"step {s}: the mask file changed")
            mat, info = materialize(model, st, rc)
            torch.cuda.synchronize()
            n_mat = int(sum(p.numel() for p in mat.parameters()))
            if n_mat != total - v["params_removed"]:
                raise SystemExit(f"step {s}: materialized {n_mat} != {total} - {v['params_removed']}: stop and report")
            lc = hw.logits_check(cfg, {"model": model, "mat": mat, "tok": tok, "units": units, "state": st})
            ans, ts = run(mat)
            ap = od / "trajectory" / f"step{s:02d}_fqa.json"
            atomic_write_json(ap, ans)
            cv = np.array([ans[q]["correct"] for q in qids])
            pr = paired({q: dense[q]["correct"] for q in qids}, {q: ans[q]["correct"] for q in qids})
            lo, hi = hw.paired_bootstrap(dv, cv, int(H["fqa"]["bootstrap"]), int(H["fqa"]["bootstrap_seed"]))
            al = float(G["alpha"])
            lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], al, al)
            out_steps.append({**v, "materialized_parameters": n_mat, "materialize_info": info,
                              "logits_check": {"pass": lc["pass"], "top1_agreement": lc["top1_agreement"],
                                               "rel_l2": [p["materialized_vs_masked"]["rel_l2"] for p in lc["prompts"]],
                                               "masked_vs_dense_rel_l2": [p["masked_vs_dense"]["rel_l2"] for p in lc["prompts"]]},
                              "fqa": {"accuracy": float(cv.mean()), **pr, "bootstrap_ci95_points": [lo, hi],
                                      "cp_bounds_points": [100 * lb, 100 * ub], "answers_file": str(ap),
                                      "answers_sha256": sha256_file(ap), "seconds": ts}})
            del mat, st
            gc.collect()
            torch.cuda.empty_cache()
            log.info("step %d: FreebaseQA loss %+.2f", s, pr["loss_points"])
        s18 = {"step": 18, "source": str(hw.out_dir(cfg) / "fqa.json"), "share_of_all": F["step18"]["params_removed"] / total,
               "params_removed": F["step18"]["params_removed"], "mask_sha256": F["step18"]["mask_sha256"],
               "mmlu_worst_points": F["partd_mmlu_row"]["worst_points"], "fqa_accuracy": F["step18_fqa"]["accuracy"],
               "paired": F["paired"]}
        res = {"label": LABEL, "code": code, "pin": rc["model"], "weights": files, "items": src,
               "settings": {"max_new_tokens": mnt, "initial_bs": ibs, "bootstrap": int(H["fqa"]["bootstrap"]),
                            "bootstrap_seed": int(H["fqa"]["bootstrap_seed"]), "alpha_each_side": float(G["alpha"])},
               "dense": {"accuracy": float(dv.mean()), "equals_recorded": True, "answers_file": str(od / "trajectory" / "dense_fqa.json"),
                         "answers_sha256": sha256_file(od / "trajectory" / "dense_fqa.json"), "seconds": td},
               "steps": out_steps, "step18_from_task_c": s18,
               "card": {"start": st0, "end": hw.card_state(int(H["card"]))}, "meta": hw._meta()}
        atomic_write_json(od / "trajectory.json", res)
        ok = True
    finally:
        _account(cfg, "trajectory", t_start, ok)
    return od / "trajectory.json"


# ============================================================================ 3. decode bound (CPU)
def decode_bound(cfg: dict) -> Path:
    X = _E(cfg)["bandwidth"]
    B = read_json(hw.out_dir(cfg) / "bench.json")
    bw = float(X["spec_gb_s"]) * 1e9
    emb_bytes = int(B["ceiling"]["input_embedding"]) * 2  # bf16
    mem_clocks = sorted({B["card"][k]["clocks.mem"] for k in ("before_rounds", "after_warmup", "after_rounds")})
    per = {}
    for n, m in B["models"].items():
        wb = int(m["weights_bytes"])
        dec = float(m["decode_ms_per_token_median"])
        lb = bound_ms(wb, bw)
        per[n] = {"weights_bytes": wb, "prefill_ms_median": float(m["prefill_ms_median"]), "prefill_iqr": float(m["prefill_iqr"]),
                  "decode_ms_per_token_median": dec, "decode_iqr": float(m["decode_iqr"]),
                  "prefill_ms_mean": float(np.mean(m["prefill_ms"])), "decode_ms_per_token_mean": float(np.mean(m["decode_ms_per_token"])),
                  "prefill_ms_per_prompt_token": float(m["prefill_ms_median"]) / int(B["settings"]["prompt_len"]),
                  "lower_bound_ms": lb, "decode_over_bound": dec / lb,
                  "lower_bound_ms_without_input_embedding": bound_ms(wb - emb_bytes, bw),
                  "effective_weight_read_gb_s": wb / (dec / 1000) / 1e9}
    res = {"label": LABEL, "source": str(hw.out_dir(cfg) / "bench.json"), "source_sha256": sha256_file(hw.out_dir(cfg) / "bench.json"),
           "bandwidth": {"spec_gb_s": float(X["spec_gb_s"]), "source": X["source"],
                         "nvidia_smi_max_memory_clock": B["card"]["start"]["clocks.max.mem"],
                         "nvidia_smi_memory_clock_during_rounds": mem_clocks},
           "definition": "lower bound per decode token = weight bytes / spec memory bandwidth (every weight read once per "
                         "token; KV-cache reads and activations ignored)",
           "models": per, "meta": hw._meta()}
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "decode_bound.json", res)
    return od / "decode_bound.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capprune.hw_followup_extra", description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["format", "trajectory", "decode-bound"])
    ap.add_argument("--config", default=str(REPO / "configs" / "hw_followup_extra.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    print({"format": format_check, "trajectory": trajectory, "decode-bound": decode_bound}[a.phase](cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
