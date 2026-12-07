"""Study 3: factual-QA confirmation of Study 2's certified levels (docs/study3_plan.md). CONFIRMATORY, pre-registered.
Study 2's records are never changed (nothing is written under ``study2/`` or ``confirmatory/``; no MMLU ``sealed/``
folder is opened).

The sealed set is the repository's FreebaseQA dev file (``fqa_dev.jsonl``, data/prepare.py: FreebaseQA ``dev``, 3,994
items). Models, masks, seeds and levels are exactly Study 2's (its freeze list); the scorer, prompt format and decoding
are exactly the study2-generation run's (``eval/freebaseqa.py`` unchanged; 5 exemplars, greedy, at most 24 new tokens,
exact match; Granite as plain text).

``capprune study3 <phase>``:
* ``provenance``     (CPU) rule 1: proves from the run records that nothing has scored the sealed file, and that it
                     shares no question with ``fqa_final.jsonl`` (nor with the exemplars); hashes its id list.
* ``zcrit --n N``    (CPU) the certified critical value of the exact score test v2 (secondary S1) at N items.
* ``attainability``  (CPU) step A, from the recorded DEV results of the study2-generation run.
* ``dryrun``         (GPU, one pinned card) step B: the full confirmation code on the 2,000 DEV items for Qwen3-4B, a
                     second dense pass (determinism), and the comparison with the recorded per-item results.
* ``seal``           (CPU) step C: refuses unless the plan is committed and pushed; copies the sealed file into
                     ``<out>/sealed/`` and writes ``registration.json``.
* ``confirm --model K`` (GPU, one pinned card) step D: model K's sealed invocation (read once; resumable).
* ``analyze``        (CPU) step E: claims, F1, F2, Holm, the secondaries.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np

from . import study2 as s2
from .config import data_dir, resolve_path
from .confirmatory import _git, _read_jsonl, set_sha
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("study3")
LABEL = "CONFIRMATORY, pre-registered (docs/study3_plan.md): Study 3, FreebaseQA at Study 2's frozen masks"
REPO = Path(__file__).resolve().parents[1]
CAT = "FreebaseQA"
_CODE_FILES = ("capprune/study3.py", "capprune/eval/freebaseqa.py", "capprune/study2_confirm.py", "capprune/study2.py",
               "capprune/screen_confirm.py", "capprune/population_regate.py", "capprune/bounds.py",
               "capprune/pruning/wanda.py", "capprune/pruning/masks.py", "capprune/pruning/reload.py",
               "capprune/unstructured_feasibility.py", "capprune/model.py", "capprune/utils/gpu.py")


def _G(cfg: dict) -> dict:
    return cfg["study3"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _G(cfg)["out_dir"])


def code_sha256() -> dict[str, str]:
    return {f: sha256_file(REPO / f) for f in _CODE_FILES}


def _meta() -> dict:
    m = {"commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
         "code_sha256": {k: v[:16] for k, v in code_sha256().items()}, "written_at": time.time()}
    try:
        import torch

        m["torch"] = torch.__version__
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None) and torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return m


# ============================================================================ pure rules (CPU-tested)
def normalize(s: str) -> str:
    from .eval.freebaseqa import normalize as n

    return n(s)


def relaxed_correct(pred: str, answers: list[str]) -> bool:
    """Secondary scorer: exact match, or a normalised gold answer that occurs in the normalised prediction as whole
    words (" gold " inside " pred ")."""
    p = normalize(pred)
    golds = [normalize(a) for a in answers]
    if p in set(golds):
        return True
    return any(g and f" {g} " in f" {p} " for g in golds)


def batches_of(rows: list[dict], lengths: list[int], size: int) -> list[list[dict]]:
    """``rows`` in id order; ``lengths[i]`` is row i's prompt length in tokens. Stable sort by length, longest first
    (Python's sort keeps equal keys in input order with ``reverse=True``, as the scorer's ``list.sort``), then
    consecutive batches of ``size``."""
    if [r["qid"] for r in rows] != sorted(r["qid"] for r in rows):
        raise ValueError("rows must be in id order")
    order = sorted(range(len(rows)), key=lambda i: lengths[i], reverse=True)
    srt = [rows[i] for i in order]
    return [srt[i : i + int(size)] for i in range(0, len(srt), int(size))]


def layout_sha(batches: list[list[dict]]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps([[r["qid"] for r in b] for b in batches]).encode()).hexdigest()


def counts(dense: dict[str, bool], cand: dict[str, bool], qids=None) -> tuple[int, int, int]:
    """(n, lost, gained) over ``qids`` (default: all of dense's)."""
    q = list(dense) if qids is None else list(qids)
    lost = sum(1 for k in q if dense[k] and not cand[k])
    gained = sum(1 for k in q if cand[k] and not dense[k])
    return len(q), lost, gained


def ladder_test(n: int, lost: int, gained: int, alpha: float, tol: float) -> dict:
    """Study 2's per-checkpoint decision (``screen_confirm.iut_test``) on the one FreebaseQA "category": pass iff the
    one-sided (1 - alpha) Clopper-Pearson union upper bound on the paired loss is <= tol."""
    from .screen_confirm import iut_test

    r = iut_test({CAT: (int(n), int(lost), int(gained))}, float(alpha), float(tol))
    return {"pass": bool(r["pass"]), "upper": float(r["upper"][CAT]), "estimate": float(r["estimate"][CAT])}


def lower_bound(n: int, lost: int, gained: int, alpha: float) -> float:
    """The one-sided (1 - alpha) lower end of the same CP union bound (``population_bounds``)."""
    from .population_regate import population_bounds

    return float(population_bounds(int(n), int(lost), int(gained), float(alpha), float(alpha))[0])


def harm_test(n: int, lost: int, gained: int, alpha: float, limit: float) -> dict:
    lb = lower_bound(n, lost, gained, alpha)
    return {"lower": lb, "shown": bool(lb > float(limit)), "estimate": (lost - gained) / n}


def harm_p(n: int, lost: int, gained: int, limit: float, tol: float = 1e-10) -> float:
    """The p-value of the harm test (H0: loss <= limit): the smallest alpha at which the CP union lower bound exceeds
    ``limit``. The lower bound rises with alpha, so bisection; 1.0 if it does not exceed the limit as alpha -> 1."""
    def lb(a):
        return lower_bound(n, lost, gained, a)

    hi = 1 - 1e-9
    if lb(hi) <= limit:
        return 1.0
    lo = 1e-15
    if lb(lo) > limit:
        return lo
    for _ in range(200):
        mid = math.sqrt(lo * hi) if hi / lo > 10 else 0.5 * (lo + hi)
        if lb(mid) > limit:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tol * max(hi, 1e-12):
            break
    return hi


def holm(pvals: dict[str, float], alpha: float) -> dict[str, dict]:
    """Holm's step-down procedure: adjusted p-values and decisions at family level ``alpha``."""
    keys = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(keys)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = {"p": pvals[k], "p_holm": run, "rejected": run <= alpha}
    return out


def sequence_over(positions_ok: dict[int, bool], n_levels: int) -> dict:
    """A fixed sequence over positions 1..n_levels where only some positions were scored: ``positions_ok[k]`` is the
    decision at a scored position k. Testing stops at the first failure or at the first unscored position (then the
    claim is censored: at least the last passing position)."""
    claim, censored, first_fail = 0, False, None
    for k in range(1, int(n_levels) + 1):
        if k not in positions_ok:
            censored = True
            break
        if not positions_ok[k]:
            first_fail = k
            break
        claim = k
    return {"position": claim, "censored": censored, "first_failure": first_fail}


def f1_support(fqa_pos: dict[str, int], mmlu_pos: dict[str, int]) -> bool:
    """F1: in every run the FreebaseQA claim is below the MMLU claim (grid positions)."""
    return all(int(fqa_pos[r]) < int(mmlu_pos[r]) for r in mmlu_pos)


def f2_support(shown: dict[str, bool], model_of: dict[str, str], need_runs: int = 6, need_models: int = 3) -> dict:
    """F2: harm is shown in at least ``need_runs`` runs, covering at least ``need_models`` models."""
    runs = [r for r, v in shown.items() if v]
    models = sorted({model_of[r] for r in runs})
    return {"supported": len(runs) >= need_runs and len(models) >= need_models, "runs": len(runs), "models": models}


def needed_loss(n: int, q: float, alpha: float, bound: str, limit: float) -> float:
    """The smallest observed loss (points) at ``n`` items and discordance ``q`` for which the CP union ``bound``
    ("upper": exceeds ``limit``; "lower": exceeds ``limit``) holds. Searched over integer counts."""
    D = int(round(q * n))
    best = None
    for lost in range((D + 1) // 2, D + 1):
        gained = D - lost
        from .population_regate import population_bounds

        lb, ub = population_bounds(n, lost, gained, alpha, alpha)
        v = ub if bound == "upper" else lb
        if v > limit:
            best = 100.0 * (lost - gained) / n
            break
    return best if best is not None else float("nan")


# ============================================================================ rule 1: provenance (CPU)
_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}
_NO_SCAN = {".png", ".jpg", ".jpeg", ".gif", ".pdf"}


def _needles(prefix: str) -> list:
    """An item id: the prefix followed by a digit, in UTF-8, UTF-16-LE and UTF-32-LE (a file that only names the prefix,
    such as this study's config, is not a record of an item)."""
    return [re.compile(re.escape(prefix.encode("utf-8")) + rb"[0-9]"),
            re.compile(re.escape(prefix.encode("utf-16-le")) + rb"[0-9]\x00"),
            re.compile(re.escape(prefix.encode("utf-32-le")) + rb"[0-9]\x00\x00\x00")]


def _scan_bytes(b: bytes, needles: list) -> bool:
    return any(nd.search(b) for nd in needles)


def _scan_zip(data_or_path, needles: list[bytes], depth: int = 0) -> list[str]:
    hits = []
    try:
        z = zipfile.ZipFile(data_or_path)
    except zipfile.BadZipFile:
        return ["<not a zip: scanned raw>"] if _scan_bytes(Path(data_or_path).read_bytes() if not isinstance(
            data_or_path, (bytes, bytearray)) else data_or_path, needles) else []
    with z:
        for m in z.infolist():
            if needles[0].search(m.filename.encode("utf-8")):
                hits.append(m.filename)
                continue
            with z.open(m) as f:
                data = f.read()
            low = m.filename.lower()
            if depth < 3 and (low.endswith(".zip") or low.endswith(".npz") or low.endswith(".pt") or low.endswith(".docx")):
                import io

                hits += [f"{m.filename}!{h}" for h in _scan_zip(io.BytesIO(data), needles, depth + 1)]
            elif _scan_bytes(data, needles):
                hits.append(m.filename)
    return hits


def _scan_file(p: Path, needles: list[bytes]) -> tuple[str, list[str]]:
    """(kind, hits) for one file."""
    suf = p.suffix.lower()
    if suf in _NO_SCAN:
        return "image/pdf (not scanned)", []
    if suf == ".safetensors":
        with open(p, "rb") as f:
            hl = int.from_bytes(f.read(8), "little")
            head = f.read(min(hl, 100_000_000))
        return "safetensors header", (["header"] if _scan_bytes(head, needles) else [])
    if suf in (".zip", ".npz", ".pt", ".docx", ".xlsx", ".pptx") and zipfile.is_zipfile(p):
        return "zip members", _scan_zip(p, needles)
    hit = False
    keep = 4 * 64
    with open(p, "rb") as f:
        tail = b""
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            if _scan_bytes(tail + chunk, needles):
                hit = True
                break
            tail = chunk[-keep:]
    return "raw bytes", (["raw"] if hit else [])


def scan_roots(roots: list[Path], prefix: str, sources: set[Path]) -> dict:
    """Every file under ``roots`` (directories named ``sealed`` are never entered; they are listed): does it hold the
    sealed set's id prefix (UTF-8, UTF-16 or UTF-32; inside zip, npz and checkpoint archives)? ``sources`` are the
    sealed file's own copies and its raw download, reported apart."""
    needles = _needles(prefix)
    rec = {"roots": [str(r) for r in roots], "prefix": prefix, "files": 0, "bytes": 0, "by_kind": {}, "sealed_dirs_not_entered": [],
           "sources": [], "hits": [], "errors": []}
    srcs = {Path(s).resolve() for s in sources}
    for root in roots:
        if not root.exists():
            rec["errors"].append(f"{root}: missing")
            continue
        for cur, dirs, files in os.walk(root):
            keep = []
            for d in sorted(dirs):
                if d == "sealed":
                    rec["sealed_dirs_not_entered"].append(str(Path(cur) / d))
                elif d not in _SKIP_DIRS:
                    keep.append(d)
            dirs[:] = keep
            for fn in sorted(files):
                p = Path(cur) / fn
                try:
                    if p.resolve() in srcs:
                        rec["sources"].append(str(p))
                        continue
                    kind, hits = _scan_file(p, needles)
                    rec["files"] += 1
                    rec["bytes"] += p.stat().st_size
                    rec["by_kind"][kind] = rec["by_kind"].get(kind, 0) + 1
                    if hits:
                        rec["hits"].append({"path": str(p), "where": hits[:20]})
                except Exception as e:  # noqa: BLE001
                    rec["errors"].append(f"{p}: {type(e).__name__}: {e}")
    return rec


def dev_split_runs(root: Path) -> list[dict]:
    """Every runner run (``run.json``) configured with ``final_eval.split: dev`` (the only code path that reads the
    sealed file), with whether its FreebaseQA stage is enabled and has a record."""
    out = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "sealed" and d not in _SKIP_DIRS)
        if "run.json" in files:
            try:
                cfg = (read_json(Path(cur) / "run.json").get("config") or {})
            except (ValueError, AttributeError, OSError):
                continue
            fe = cfg.get("final_eval") or {}
            if str(fe.get("split", "final")) == "dev":
                out.append({"run": str(Path(cur)), "model": (cfg.get("model") or {}).get("name_or_path"),
                            "data_source": (cfg.get("data") or {}).get("source"),
                            "freebaseqa_enabled": bool(fe.get("freebaseqa", True)),
                            "freebaseqa_record": (Path(cur) / "final" / "freebaseqa.json").exists()})
    return out


def fqa_records(root: Path, sealed_ids: set[str], final_ids: set[str]) -> dict:
    """Every per-item FreebaseQA record by file name (``freebaseqa.json``, ``fqa.json``, ``*_fqa.json``): how many of
    its ids are sealed-set ids, eval-file ids, or other."""
    tot = {"files": 0, "sealed_ids": 0, "final_ids": 0, "other_ids": 0, "files_with_sealed_ids": []}
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "sealed" and d not in _SKIP_DIRS)
        for fn in files:
            if fn == "freebaseqa.json" or fn == "fqa.json" or fn.endswith("_fqa.json"):
                try:
                    r = read_json(Path(cur) / fn)
                except (ValueError, OSError):
                    continue
                ids = set((r.get("per_question") or {}) if isinstance(r, dict) and "per_question" in r else
                          (r if isinstance(r, dict) else {}))
                tot["files"] += 1
                s, f = len(ids & sealed_ids), len(ids & final_ids)
                tot["sealed_ids"] += s
                tot["final_ids"] += f
                tot["other_ids"] += len(ids) - s - f
                if s:
                    tot["files_with_sealed_ids"].append(str(Path(cur) / fn))
    return tot


def _tokens(s: str) -> set[str]:
    return set(normalize(s).split())


def max_jaccard(a: list[str], b: list[str]) -> np.ndarray:
    """For each question in ``a``, the largest token-set Jaccard similarity (tokens of the scorer's normalisation) with
    any question in ``b``; an inverted index over tokens."""
    tb = [_tokens(x) for x in b]
    index: dict[str, list[int]] = {}
    for j, t in enumerate(tb):
        for w in t:
            index.setdefault(w, []).append(j)
    best = []
    for x in a:
        ta = _tokens(x)
        cand: dict[int, int] = {}
        for w in ta:
            for j in index.get(w, ()):
                cand[j] = cand.get(j, 0) + 1
        m = 0.0
        for j, inter in cand.items():
            u = len(ta) + len(tb[j]) - inter
            if u:
                m = max(m, inter / u)
        best.append(m)
    return np.array(best, dtype=float)


def _num(qid: str) -> int:
    return int(qid.rsplit("-", 1)[1])


def exclusion_list(sealed: list[dict], others: list[str], threshold: float) -> dict[str, str]:
    """The registered exclusion (the user's option B, 2026-12-07), from question text only: ``{qid: reason}`` for
    (1) a sealed question equal, after the scorer's normalisation, to a question in ``others`` (fqa_final.jsonl and the
    exemplars), or with token-set Jaccard >= ``threshold`` with one; (2) a repeat of a question that occurs more than
    once in the sealed file (the lowest numeric id is kept)."""
    eq = {normalize(x) for x in others}
    mj = max_jaccard([r["question"] for r in sealed], others)
    out = {}
    for r, j in zip(sealed, mj):
        if normalize(r["question"]) in eq:
            out[r["qid"]] = "equal to an eval or exemplar question"
        elif j >= float(threshold) - 1e-12:
            out[r["qid"]] = f"token Jaccard {j:.3f} >= {float(threshold):g} with an eval or exemplar question"
    seen: dict[str, str] = {}
    for r in sorted(sealed, key=lambda r: _num(r["qid"])):
        k = normalize(r["question"])
        if k in seen and r["qid"] not in out:
            out[r["qid"]] = f"a repeat of {seen[k]} in the same file"
        seen.setdefault(k, r["qid"])
    return out


def provenance(cfg: dict, extra_roots: list[str]) -> Path:
    """Rule 1. Writes ``<out>/provenance/provenance.json``; returns its path. Stops (SystemExit) if either proof fails."""
    G = _G(cfg)
    S = G["sealed"]
    F = G["fqa"]
    runs_root = resolve_path(cfg, G["runs_root"])
    copies, srcs = [], set()
    for key in s2.model_keys(cfg):
        dd = data_dir(s2.model_rc(cfg, key))
        man = read_json(dd / "manifest.json")
        p = dd / S["source"]
        h = sha256_file(p)
        copies.append({"model": key, "path": str(p), "sha256": h, "manifest_sha256": man["files"][S["source"]]["sha256"],
                       "manifest_count": man["counts"].get(S["source"].replace(".jsonl", ""))})
    for dd in sorted(runs_root.glob("data*")):
        for p in (dd / S["source"], dd / "raw" / "FreebaseQA-dev.json"):
            if p.exists():
                srcs.add(p)
                if p.name == S["source"] and str(p) not in {c["path"] for c in copies}:
                    copies.append({"model": None, "path": str(p), "sha256": sha256_file(p)})
    bad = [c for c in copies if c["sha256"] != S["sha256"] or c.get("manifest_sha256", S["sha256"]) != S["sha256"]]
    if bad:
        raise SystemExit(f"a copy of the sealed file differs from {S['sha256'][:16]}: {bad}")
    canon = Path(copies[0]["path"])
    rows = [{"qid": r["qid"], "question": r["question"]} for r in _read_jsonl(canon)]   # ids and questions only; nothing is scored
    ids = [r["qid"] for r in rows]
    if len(ids) != int(S["file_n"]) or len(set(ids)) != len(ids) or not all(i.startswith(S["id_prefix"]) for i in ids):
        raise SystemExit("the sealed file's ids are not the registered number of unique ids with the registered prefix")
    dd0 = canon.parent
    fin_p, few_p = dd0 / F["final_file"], dd0 / F["fewshot_file"]
    if sha256_file(fin_p) != F["final_sha256"] or sha256_file(few_p) != F["fewshot_sha256"]:
        raise SystemExit("fqa_final.jsonl or fqa_fewshot.jsonl differs from its pinned hash")
    fin = _read_jsonl(fin_p)
    few = _read_jsonl(few_p)
    others = [r["question"] for r in fin] + [r["question"] for r in few]
    thr = float(S["exclusion"]["jaccard"])

    def overlap_of(rs: list[dict]) -> dict:
        nq = [normalize(r["question"]) for r in rs]
        nf = {normalize(r["question"]) for r in fin}
        ne = {normalize(r["question"]) for r in few}
        mj = max_jaccard([r["question"] for r in rs], others)
        return {"items": len(rs), "shared_ids_with_final": len({r["qid"] for r in rs} & {r["qid"] for r in fin}),
                "shared_questions_with_final": sum(q in nf for q in nq), "shared_questions_with_exemplars": sum(q in ne for q in nq),
                "repeats_within": len(nq) - len(set(nq)),
                f"token_jaccard_at_least_{thr:g}_with_eval_or_exemplars": int((mj >= thr - 1e-12).sum()),
                "token_jaccard_at_least_0.7_with_eval_or_exemplars (description)": int((mj >= 0.7 - 1e-12).sum()),
                "max_token_jaccard": float(mj.max()) if len(mj) else 0.0}

    excl = exclusion_list(rows, others, thr)
    kept = [r for r in rows if r["qid"] not in excl]
    kept_ids = sorted(r["qid"] for r in kept)
    before, after = overlap_of(rows), overlap_of(kept)
    overlap = {"definition": "a shared question is an equal question after the scorer's normalisation (lower case, "
                             "punctuation and articles removed, whitespace collapsed); near-duplicates by token-set "
                             f"Jaccard >= {thr:g} with a question of fqa_final.jsonl or an exemplar",
               "whole_file_as_found": before,
               "exclusion": {"rule": exclusion_list.__doc__, "decision": S["exclusion"]["decision"],
                             "excluded": [{"qid": q, "reason": excl[q]} for q in sorted(excl, key=_num)],
                             "n": len(excl), "sha256": set_sha(excl)},
               "retained": after}
    shared_ids = after["shared_ids_with_final"]
    shared_q = after["shared_questions_with_final"] or after[f"token_jaccard_at_least_{thr:g}_with_eval_or_exemplars"]
    shared_e = after["shared_questions_with_exemplars"] or after["repeats_within"]
    del rows
    roots = [runs_root] + [Path(os.path.expanduser(r)) for r in G["provenance"]["other_roots"]] + [REPO] + \
            [Path(os.path.expanduser(r)) for r in extra_roots]
    t0 = time.time()
    scan = scan_roots(roots, S["id_prefix"], srcs)
    scan["seconds"] = time.time() - t0
    dsr = dev_split_runs(runs_root)
    recs = fqa_records(runs_root, set(ids), {r["qid"] for r in fin})
    # a run configured with split "dev" reads the sealed file only if its data are the real prepared data: the test
    # suite's runs use synthetic data (ids "syn-dev-N"); any record of a real one would also be a scan hit
    real_dev = [r for r in dsr if r["freebaseqa_enabled"] and r["data_source"] != "synthetic"]
    never = not scan["hits"] and not recs["sealed_ids"] and not real_dev and not scan["errors"]
    verdict = {"never_scored": bool(never),
               "no_shared_question": not shared_q and not shared_ids,
               "no_question_shared_with_exemplars": not shared_e}
    rec = {"label": LABEL, "sealed": {"source_copies": copies, "file_n": len(ids), "file_id_sha256": set_sha(ids),
                                     "excluded_n": len(excl), "excluded_sha256": set_sha(excl),
                                     "n": len(kept_ids), "id_sha256": set_sha(kept_ids), "id_prefix": S["id_prefix"],
                                     "sha256": S["sha256"]},
           "final": {"path": str(fin_p), "sha256": F["final_sha256"], "n": len(fin)},
           "overlap": overlap, "scan": scan, "dev_split_runs": dsr, "fqa_records": recs,
           "code_paths": "eval/freebaseqa.evaluate is called by runner._stage_final_fqa (rows = PreparedData.eval_sets"
                         "(final_eval.split)[1]: fqa_dev only when split is 'dev'), nm_generation and study2_generation "
                         "(fqa_final DEV only); nothing else reads fqa_dev.jsonl except data/prepare.py (writes and counts it)",
           "verdict": verdict, "meta": _meta()}
    od = out_dir(cfg) / "provenance"
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "provenance.json", rec)
    if not (verdict["never_scored"] and verdict["no_shared_question"] and verdict["no_question_shared_with_exemplars"]):
        raise SystemExit(f"rule 1 fails: {verdict} (see {od / 'provenance.json'}): stop")
    pinned = {k: S.get(k) for k in ("file_id_sha256", "excluded_sha256", "id_sha256", "n")}
    found = {k: rec["sealed"][k] for k in pinned}
    if any(v is not None and v != found[k] for k, v in pinned.items()):
        raise SystemExit(f"the provenance record differs from the pinned values: {pinned} vs {found}")
    return od / "provenance.json"


# ============================================================================ records read from Study 2 (read only)
def freeze_list(cfg: dict) -> dict:
    p = resolve_path(cfg, cfg["study2"]["out_dir"]) / "freeze_list.json"
    h = sha256_file(p)
    if h != _G(cfg)["freeze_list_sha256"]:
        raise SystemExit(f"the Study 2 freeze list hashes to {h[:16]}, not {_G(cfg)['freeze_list_sha256'][:16]}")
    return read_json(p)


def check_mmlu_claims(cfg: dict) -> list[str]:
    """Every configured MMLU claim must equal the run's recorded ``claim.json`` (Study 2, read only)."""
    root = resolve_path(cfg, cfg["study2"]["out_dir"]) / "confirm"
    bad = []
    for key, by_seed in _G(cfg)["mmlu_claims"].items():
        for s, name in by_seed.items():
            rec = read_json(root / key / "runs" / f"seed{s}" / "claim.json")
            if rec["claim"] != name:
                bad.append(f"{key} seed {s}: configured {name}, recorded {rec['claim']}")
    return bad


def frozen_runs(cfg: dict, fl: dict, key: str) -> tuple[dict[int, list[dict]], dict[int, int]]:
    """Per seed, the 12 frozen levels in ascending order, and the 1-based position of the run's MMLU claim."""
    from .study2_confirm import frozen_levels

    seeds = [int(s) for s in cfg["study2"]["seeds"]]
    frozen = frozen_levels(fl, key, seeds, cfg["study2"]["levels"])
    pos = {}
    for s in seeds:
        name = _G(cfg)["mmlu_claims"][key][str(s)]
        hit = [k for k, e in enumerate(frozen[s], start=1) if e["name"] == name]
        if len(hit) != 1:
            raise SystemExit(f"{key} seed {s}: the MMLU claim {name} is not a frozen level")
        pos[s] = hit[0]
    return frozen, pos


# ============================================================================ S1: the exact score test's critical value
def zcrit(cfg: dict, n: int) -> Path:
    from . import bounds as B

    R = _G(cfg)["rule"]
    tol, alpha = float(R["tolerance"]), float(R["alpha"])
    p = out_dir(cfg) / "zcrit.json"
    rec = read_json(p) if p.exists() else {"label": LABEL, "definition": "bounds.exact_score_critical_v2 (Study 2's S1)",
                                           "results": []}
    if any(r["n"] == int(n) and r["tol"] == tol and r["alpha"] == alpha for r in rec["results"]):
        return p
    t0 = time.time()
    r = B.exact_score_critical_v2(int(n), tol, alpha)
    rec["results"].append({"n": int(n), "tol": tol, "alpha": alpha, "z": float(r["z"]), "certified": bool(r["certified"]),
                           "certified_sup_bound": float(r["certified_sup_bound"]), "seconds": time.time() - t0})
    rec["meta"] = _meta()
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, rec)
    return p


def zcrit_value(cfg: dict, n: int) -> float | None:
    R = _G(cfg)["rule"]
    p = out_dir(cfg) / "zcrit.json"
    if not p.exists():
        return None
    for r in read_json(p)["results"]:
        if r["n"] == int(n) and r["tol"] == float(R["tolerance"]) and r["alpha"] == float(R["alpha"]) and r["certified"] \
                and r["certified_sup_bound"] <= r["alpha"]:
            return float(r["z"])
    return None


def v2_test(n: int, lost: int, gained: int, tol: float, z: float) -> bool:
    from . import bounds as B

    return bool(float(B.score_z(n, np.array([lost]), np.array([gained]), tol)[0]) <= z)


# ============================================================================ step A: attainability (CPU)
def _recorded(cfg: dict, root: Path, key: str, seed: int, name: str) -> tuple[dict, dict]:
    """The study2-generation run's per-item DEV results (dense, and the run at ``name``), checked against their hashes."""
    dense_rec = read_json(root / key / "dense.json")
    dp = root / key / "dense_fqa.json"
    if sha256_file(dp) != dense_rec["answers_sha256"]:
        raise SystemExit(f"{dp} does not match its recorded hash")
    ed = root / key / f"{key}_seed{int(seed)}_{name}"
    res = read_json(ed / "result.json")
    if sha256_file(ed / "fqa.json") != res["fqa"]["answers_sha256"]:
        raise SystemExit(f"{ed / 'fqa.json'} does not match its recorded hash")
    return read_json(dp), read_json(ed / "fqa.json")


def attainability(cfg: dict) -> Path:
    """Plug-in: the DEV per-item outcomes (2,000 items) are treated as the population, the sealed set is drawn from it
    with replacement (3,994 items, one draw shared by all 12 runs, which share the items), and the rules are applied.
    F1 is evaluated at the MMLU-claimed level only (a ladder that fails there fails at or before it), so its
    probability is a lower bound."""
    from .population_regate import population_bounds

    G = _G(cfg)
    A, R = G["attainability"], G["rule"]
    root = resolve_path(cfg, A["recorded"])
    n_seal = int(G["sealed"]["n"])
    alpha, tol, lim = float(R["alpha"]), float(R["tolerance"]), float(R["harm_limit"])
    runs, lost_ind, gained_ind = [], [], []
    qids = None
    for key, by_seed in G["mmlu_claims"].items():
        for s in sorted(by_seed, key=int):
            d, c = _recorded(cfg, root, key, int(s), by_seed[s])
            if qids is None:
                qids = sorted(d)
            if sorted(d) != qids or sorted(c) != qids:
                raise SystemExit("the recorded DEV results do not share the 2,000 items")
            dv = np.array([d[q]["correct"] for q in qids])
            cv = np.array([c[q]["correct"] for q in qids])
            lost_ind.append(dv & ~cv)
            gained_ind.append(~dv & cv)
            n = len(qids)
            kp, km = int(lost_ind[-1].sum()), int(gained_ind[-1].sum())
            q = (kp + km) / n
            runs.append({"run": f"{key}/seed{s}", "model": key, "seed": int(s), "level": by_seed[s], "dev_n": n,
                         "dev_lost": kp, "dev_gained": km, "dev_loss_points": 100 * (kp - km) / n, "dev_discordance": q,
                         "needed_for_f1_points": needed_loss(n_seal, q, alpha, "upper", tol),
                         "needed_for_harm_points": needed_loss(n_seal, q, alpha, "lower", lim)})
    L, Gm = np.array(lost_ind, dtype=np.int64), np.array(gained_ind, dtype=np.int64)
    rng = np.random.default_rng(int(A["seed"]))
    draws = int(A["draws"])
    models = np.array([r["model"] for r in runs])
    nq = len(qids)

    def simulate(predictive: bool):
        """Plug-in: the sealed set drawn from the DEV items. Predictive (sensitivity): a pseudo-population of 2,000
        items is drawn from DEV first, then the sealed set from it, so DEV's own sampling error enters."""
        f1 = np.zeros((draws, len(runs)), bool)
        hm = np.zeros((draws, len(runs)), bool)
        for b in range(draws):
            idx = rng.integers(0, nq, n_seal)
            if predictive:
                idx = rng.integers(0, nq, nq)[idx % nq]
            w = np.bincount(idx, minlength=nq)
            kp, km = L @ w, Gm @ w
            for j in range(len(runs)):
                lb, ub = population_bounds(n_seal, int(kp[j]), int(km[j]), alpha, alpha)
                f1[b, j], hm[b, j] = ub > tol + 1e-12, lb > lim
        f2 = np.array([hm[b].sum() >= int(G["hypotheses"]["f2_runs"]) and
                       len(set(models[hm[b]])) >= int(G["hypotheses"]["f2_models"]) for b in range(draws)])
        return f1, hm, f2

    f1, hm, f2 = simulate(False)
    pf1, phm, pf2 = simulate(True)
    for j, r in enumerate(runs):
        r["p_fail_at_mmlu_claim"] = float(f1[:, j].mean())
        r["p_harm_shown"] = float(hm[:, j].mean())
        r["predictive_p_fail_at_mmlu_claim"] = float(pf1[:, j].mean())
        r["predictive_p_harm_shown"] = float(phm[:, j].mean())
    rec = {"label": LABEL, "method": attainability.__doc__, "draws": draws, "seed": int(A["seed"]), "sealed_n": n_seal,
           "runs": runs, "p_f1_at_least": float(f1.all(axis=1).mean()), "p_f2": float(f2.mean()),
           "harm_runs_distribution": {int(k): int(v) for k, v in zip(*np.unique(hm.sum(axis=1), return_counts=True))},
           "predictive": {"p_f1_at_least": float(pf1.all(axis=1).mean()), "p_f2": float(pf2.mean()),
                          "harm_runs_distribution": {int(k): int(v) for k, v in zip(*np.unique(phm.sum(axis=1), return_counts=True))}},
           "meta": _meta()}
    p = out_dir(cfg) / "attainability" / "attainability.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, rec)
    if rec["p_f2"] < 0.5:
        raise SystemExit(f"F2's plug-in probability is {rec['p_f2']:.3f} < 0.5: stop and report before registering")
    return p


# ============================================================================ the engine (CPU-testable)
class Engine:
    """One model's invocation. Before any item row is read, the first level's regenerated mask must equal its frozen
    hash. The rows are then read (the only read; a restart continues the same invocation, re-reads the rows to score
    the remaining batches, and is logged). The batch layout is fixed from the rows (the scorer's own: id order, then
    longest prompt first, batches of the configured size). Dense is scored, then per seed the ladder over the 12 levels
    in ascending order, stopping at the first failure, then the MMLU-claimed level if the ladder stopped below it (the
    harm test). Every batch's per-item results are stored as soon as the batch is scored, and no stored batch is scored
    again.

    ``prune(seed, level) -> dict`` (at least ``mask_hash``) prunes the live model from its dense weights; ``restore()``
    restores them; ``score(rows) -> {qid: {"pred", "correct"}}`` scores one batch on the live model; ``layout(rows)``
    returns the batches."""

    def __init__(self, out: Path, frozen: dict[int, list[dict]], mmlu_pos: dict[int, int], load_items, layout, prune,
                 restore, score, alpha: float, tol: float, harm_limit: float, record: dict, kind: str,
                 dense_twice: bool = False, peak=None, reset_peak=None):
        from .utils.cache import KVCache

        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.frozen = {int(s): list(v) for s, v in frozen.items()}
        self.seeds = sorted(self.frozen)
        self.mmlu_pos = {int(s): int(v) for s, v in mmlu_pos.items()}
        self.load_items, self.layout, self.prune_fn, self.restore_fn, self.score_fn = load_items, layout, prune, restore, score
        self.alpha, self.tol, self.lim = float(alpha), float(tol), float(harm_limit)
        self.record, self.kind, self.dense_twice = dict(record), kind, bool(dense_twice)
        self.peak = peak or (lambda: None)
        self.reset_peak = reset_peak or (lambda: None)
        self.cache = KVCache(self.out / "items.sqlite")
        self.dirty, self.current, self.last_prune = False, None, None
        self.stats = {"prunes": 0, "restores": 0, "batches_scored": 0, "batches_already_stored": 0}

    # ---- the live model
    def _dense(self):
        if self.dirty:
            self.restore_fn()
            self.stats["restores"] += 1
            self.dirty, self.current = False, None

    def _pruned(self, seed: int, e: dict):
        if self.current == (seed, e["name"]):
            return
        self._dense()
        info = self.prune_fn(seed, float(e["level"]))
        self.stats["prunes"] += 1
        self.dirty = True
        if info["mask_hash"] != e["mask_hash"]:
            raise SystemExit(f"seed {seed} {e['name']}: the regenerated mask {info['mask_hash'][:16]} differs from the frozen "
                             f"{e['mask_hash'][:16]}; the level is not scored: stop")
        self.current, self.last_prune = (seed, e["name"]), info

    # ---- passes (one stored record per batch)
    def _pass(self, tag: str, setup) -> dict[str, dict]:
        todo = [i for i in range(len(self.batches)) if self.cache.get(f"{tag}|b{i}") is None]
        self.stats["batches_already_stored"] += len(self.batches) - len(todo)
        if todo:
            setup()
        for i in todo:
            b = self.batches[i]
            res = self.score_fn(b)
            if set(res) != {r["qid"] for r in b}:
                raise SystemExit(f"{tag} batch {i}: the scorer returned a different item set: stop")
            self.cache.put(f"{tag}|b{i}", {"items": {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])}
                                                     for q, v in res.items()}, "t": time.time()})
            self.stats["batches_scored"] += 1
        out = {}
        for i in range(len(self.batches)):
            out.update(self.cache.get(f"{tag}|b{i}")["items"])
        return out

    def _outcomes(self, items: dict[str, dict]) -> dict[str, list]:
        return {q: [bool(items[q]["correct"]), relaxed_correct(items[q]["pred"], self.answers[q]), items[q]["pred"]]
                for q in self.qids}

    @staticmethod
    def _write(path: Path, obj) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, obj)
        return sha256_file(path)

    # ---- one level
    def _level(self, s: int, k: int, e: dict, role: str) -> dict:
        ld = self.out / "runs" / f"seed{s}" / e["name"]
        if (ld / "result.json").exists():
            r = read_json(ld / "result.json")
            if sha256_file(ld / "outcomes.json") != r["outcomes_sha256"] or r["mask_hash"] != e["mask_hash"]:
                raise SystemExit(f"{ld}: the stored level does not verify")
            return r
        self.reset_peak()
        t0 = time.perf_counter()
        st0 = dict(self.stats)
        items = self._pass(f"s{s}|{e['name']}|{e['mask_hash'][:16]}", lambda: self._pruned(s, e))
        sec = time.perf_counter() - t0
        oc = self._outcomes(items)
        h = self._write(ld / "outcomes.json", oc)
        dc = {q: v[0] for q, v in self.dense_oc.items()}
        dr = {q: v[1] for q, v in self.dense_oc.items()}
        n, lost, gained = counts(dc, {q: v[0] for q, v in oc.items()})
        rn, rlost, rgained = counts(dr, {q: v[1] for q, v in oc.items()})
        r = {"label": LABEL, "kind": self.kind, "seed": s, "position": k, "name": e["name"], "level": float(e["level"]),
             "zeroed": int(e["zeroed"]), "share_of_all": float(e["share_of_all"]), "layer_sparsity": e.get("layer_sparsity"),
             "mask_hash": e["mask_hash"], "role": role, "counts": {CAT: [n, lost, gained]},
             "accuracy": {"dense": sum(dc.values()) / n, "pruned": sum(v[0] for v in oc.values()) / n},
             "ladder": ladder_test(n, lost, gained, self.alpha, self.tol),
             "lower": lower_bound(n, lost, gained, self.alpha),
             "relaxed": {"counts": [rn, rlost, rgained], "accuracy": {"dense": sum(dr.values()) / n,
                                                                       "pruned": sum(v[1] for v in oc.values()) / n}},
             "prune": {kk: v for kk, v in (self.last_prune or {}).items() if kk != "mask_hash"}
                      if self.current == (s, e["name"]) else None,
             "work": {kk: self.stats[kk] - st0[kk] for kk in self.stats}, "seconds": sec, "peak_bytes": self.peak(),
             "card": self.record.get("card"), "outcomes_sha256": h, "meta": _meta()}
        atomic_write_json(ld / "result.json", r)
        log.info("%s seed %d %s (%s): loss %+.2f points (%d lost / %d gained), upper %.2f, lower %.2f, pass=%s, %.0f s",
                 self.record.get("model"), s, e["name"], role, 100 * (lost - gained) / n, lost, gained,
                 100 * r["ladder"]["upper"], 100 * r["lower"], r["ladder"]["pass"], sec)
        return r

    # ---- one run's claim
    def _claim(self, s: int, lad: list[dict], hr: dict) -> dict:
        from .screen_confirm import fixed_sequence

        fs = fixed_sequence([{"id": r["name"], "params_removed": r["zeroed"], "counts": {CAT: tuple(r["counts"][CAT])}}
                             for r in lad], self.alpha, self.tol)
        k = next((i for i, r in enumerate(lad, start=1) if r["name"] == fs["claim"]), 0)
        own = max([0] + [i for i, r in enumerate(lad, start=1) if all(x["ladder"]["pass"] for x in lad[:i])])
        if k != own:
            raise SystemExit(f"seed {s}: the fixed sequence and the ladder disagree")
        e = self.frozen[s]
        m = self.mmlu_pos[s]
        j = min(k, m)
        n, lost, gained = hr["counts"][CAT]
        ht = harm_test(n, lost, gained, self.alpha, self.lim)
        claim = {"label": LABEL, "kind": self.kind, "seed": s,
                 "fqa_claim": {"position": k, "name": e[k - 1]["name"] if k else None, "level": e[k - 1]["level"] if k else 0.0,
                               "share_of_all": e[k - 1]["share_of_all"] if k else 0.0, "zeroed": e[k - 1]["zeroed"] if k else 0},
                 "tested": [r["name"] for r in lad],
                 "first_failure": lad[-1]["name"] if lad and not lad[-1]["ladder"]["pass"] else None,
                 "mmlu_claim": {"position": m, "name": e[m - 1]["name"]},
                 "joint_claim": {"position": j, "name": e[j - 1]["name"] if j else None,
                                 "share_of_all": e[j - 1]["share_of_all"] if j else 0.0},
                 "fqa_below_mmlu": k < m,
                 "harm": {"position": m, "name": e[m - 1]["name"], "n": n, "lost": lost, "gained": gained, **ht,
                          "p": harm_p(n, lost, gained, self.lim), "scored_as": hr["role"]},
                 "rule": f"fixed sequence, CP union bound, {100 * self.tol:g} points, alpha {self.alpha:g}; harm shown iff "
                         f"the one-sided {100 * (1 - self.alpha):g} % lower bound > {100 * self.lim:g} points"}
        p = self.out / "runs" / f"seed{s}" / "claim.json"
        if p.exists():
            old = read_json(p)
            if (old["fqa_claim"], old["harm"]["shown"]) != (claim["fqa_claim"], claim["harm"]["shown"]):
                raise SystemExit(f"seed {s}: the claim from the stored levels differs from the recorded claim")
            return old
        atomic_write_json(p, {**claim, "meta": _meta()})
        log.info("%s seed %d: FreebaseQA claim %s (MMLU %s), joint %s; harm at %s: lower %.2f, shown=%s",
                 self.record.get("model"), s, claim["fqa_claim"]["name"], claim["mmlu_claim"]["name"],
                 claim["joint_claim"]["name"], claim["harm"]["name"], 100 * ht["lower"], ht["shown"])
        return claim

    # ---- the invocation
    def run(self) -> dict:
        inv_p = self.out / "invocations.jsonl"
        events = [json.loads(x) for x in inv_p.read_text(encoding="utf-8").splitlines() if x.strip()] if inv_p.exists() else []
        if any(ev["event"] == "finished" for ev in events):
            raise SystemExit(f"{self.out}: this invocation has finished; its items are not read again")
        first = next((ev for ev in events if ev["event"] == "items_read"), None)
        t_start = time.time()
        base = {"invocation": first["invocation"] if first else uuid.uuid4().hex, "kind": self.kind, "pid": os.getpid(),
                "started": t_start, "commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
                "card": self.record.get("card")}
        s0 = self.seeds[0]
        self._pruned(s0, self.frozen[s0][0])     # the first regenerated mask equals its frozen hash before any row is read
        base["first_mask_check"] = {"seed": s0, "level": self.frozen[s0][0]["name"], "match": True}
        rows = sorted(self.load_items(), key=lambda r: r["qid"])     # the read (or, after a restart, its continuation)
        at = time.time()
        self.qids = [r["qid"] for r in rows]
        if len(set(self.qids)) != len(self.qids):
            raise SystemExit("duplicate item ids")
        self.answers = {r["qid"]: list(r["answers"]) for r in rows}
        self.batches = self.layout(rows)
        if sorted(r["qid"] for b in self.batches for r in b) != self.qids:
            raise SystemExit("the batch layout does not hold every item once")
        lay = layout_sha(self.batches)
        if first and first["layout_sha256"] != lay:
            raise SystemExit("the batch layout differs from the first read's: stop")
        stored = len(self.cache.keys_with_prefix(""))
        ev = {"event": "items_read" if first is None else "resumed", "at": at, **base, "n": len(rows),
              "id_sha256": set_sha(self.qids), "layout_sha256": lay, "batches": len(self.batches), "stored_batches": stored}
        with open(inv_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")
        items = {"n": len(rows), "id_sha256": set_sha(self.qids), "layout_sha256": lay, "batches": len(self.batches)}
        # ---- dense
        t0 = time.perf_counter()
        d1 = self._pass("dense", self._dense)
        self.dense_oc = self._outcomes(d1)
        dp = self.out / "dense_outcomes.json"
        if (self.out / "dense.json").exists():
            if sha256_file(dp) != read_json(self.out / "dense.json")["outcomes_sha256"]:
                raise SystemExit(f"{dp} changed after it was written")
        else:
            h = self._write(dp, self.dense_oc)
            n = len(self.qids)
            atomic_write_json(self.out / "dense.json", {
                "label": LABEL, "kind": self.kind, "items": items, "accuracy": sum(v[0] for v in self.dense_oc.values()) / n,
                "relaxed_accuracy": sum(v[1] for v in self.dense_oc.values()) / n, "outcomes_sha256": h,
                "seconds": time.perf_counter() - t0, "card": self.record.get("card"), "meta": _meta()})
        log.info("%s dense: exact match %.4f", self.record.get("model"), read_json(self.out / "dense.json")["accuracy"])
        if self.dense_twice:   # the dry run only: a second dense pass must give identical answers
            d2 = self._pass("dense2", self._dense)
            diff = sorted(q for q in d1 if d1[q] != d2[q])
            atomic_write_json(self.out / "dense_repeat.json", {"label": LABEL, "identical": not diff,
                                                               "items_differing": len(diff), "examples": diff[:5]})
            if diff:
                raise SystemExit(f"two dense passes differ on {len(diff)} items: stop")
        # ---- the runs
        claims = {}
        for s in self.seeds:
            lad = []
            for k, e in enumerate(self.frozen[s], start=1):
                r = self._level(s, k, e, "ladder")
                if r["role"] != "ladder":
                    raise SystemExit(f"seed {s} {e['name']}: stored as {r['role']}, needed for the ladder")
                lad.append(r)
                if not r["ladder"]["pass"]:
                    break
            m = self.mmlu_pos[s]
            hr = lad[m - 1] if m <= len(lad) else self._level(s, m, self.frozen[s][m - 1], "harm only")
            claims[str(s)] = self._claim(s, lad, hr)
        self._dense()
        rec = {"label": LABEL, **self.record, "kind": self.kind, "items": items, "dense": read_json(self.out / "dense.json"),
               "claims": claims, "alpha": self.alpha, "tolerance": self.tol, "harm_limit": self.lim, "work": self.stats,
               "invocation_seconds_this_process": time.time() - t_start, "meta": _meta()}
        with open(inv_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "finished", "at": time.time(), **base, "work": self.stats}) + "\n")
        rec["invocations"] = [json.loads(x) for x in inv_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        atomic_write_json(self.out / "confirm.json", rec)
        self.cache.close()
        return rec


# ============================================================================ the GPU wiring (one model, one pinned card)
def pinned_card() -> dict:
    import torch

    from .allocation_headroom import card_uuids, gpu_python_processes

    vis, order = os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER")
    if vis is None or not re.fullmatch(r"[0-9]", vis) or order != "PCI_BUS_ID":
        raise SystemExit("pin one card: CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<one index>")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("exactly one visible card is required")
    u = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
    u = u if u.startswith("GPU-") else f"GPU-{u}"
    if card_uuids().get(int(vis)) != u:
        raise SystemExit(f"the visible card {u} is not card {vis}")
    busy = [p for p in gpu_python_processes() if p["gpu_uuid"] == u and p["pid"] != os.getpid()]
    if busy:
        raise SystemExit(f"card {vis} holds another Python process: {[(p['pid'], p['cmdline'][:100]) for p in busy]}")
    return {"index": int(vis), "uuid": u, "name": torch.cuda.get_device_name(0), "cuda_visible_devices": vis,
            "device_order": order}


def _engine(cfg: dict, key: str, out: Path, loader, kind: str, record: dict, dense_twice: bool = False) -> Engine:
    import torch

    from . import unstructured_feasibility as uf
    from .eval.freebaseqa import build_prompt, evaluate
    from .model import build_units, load_model, load_tokenizer
    from .pruning.masks import LiveDenseStore
    from .study2_confirm import make_prune, make_restore

    G = _G(cfg)
    F, R = G["fqa"], G["rule"]
    card = pinned_card()
    fl = freeze_list(cfg)
    bad = check_mmlu_claims(cfg)
    if bad:
        raise SystemExit("the configured MMLU claims differ from Study 2's records: " + "; ".join(bad))
    frozen, mpos = frozen_runs(cfg, fl, key)
    rc = s2.model_rc(cfg, key)
    M = s2._M(rc)
    if uf.verify_model_files(M)["files"] != fl["models"][key]["weights"]:
        raise SystemExit(f"{key}: the weight files differ from the freeze list")
    snap = uf.snapshot_dir(M)
    pool, seed_win, _, cal_sha = s2.load_calibration(cfg, key)
    if cal_sha != fl["models"][key]["calibration_sha256"]:
        raise SystemExit(f"{key}: the calibration record differs from the freeze list")
    dd = data_dir(rc)
    man = read_json(dd / "manifest.json")
    fp = dd / F["fewshot_file"]
    if sha256_file(fp) != F["fewshot_sha256"] or man["files"][F["fewshot_file"]]["sha256"] != F["fewshot_sha256"]:
        raise SystemExit(f"{fp} differs from its pinned hash")
    fewshot = _read_jsonl(fp)
    tok = load_tokenizer(rc)
    model = load_model(rc)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    units = build_units(model, "unstructured", cfg["pruning"]["eligible"])
    total = int(sum(p.numel() for p in model.parameters()))
    if total != int(fl["models"][key]["parameters"]):
        raise SystemExit(f"{key}: {total} parameters, the freeze list says {fl['models'][key]['parameters']}")
    live = LiveDenseStore(units)
    restore = make_restore(model, units, snap, live)
    prune = make_prune(model, units, live, pool, seed_win, cfg, int(cfg["study2"]["calibration"]["batch_size"]), total)
    dev = next(model.parameters()).device

    def layout(rows):
        lengths = [len(tok(build_prompt(r["question"], fewshot), add_special_tokens=False)["input_ids"]) for r in rows]
        return batches_of(rows, lengths, int(F["batch"]))

    def score(rows):
        store: dict = {}
        res = evaluate(model, tok, rows, fewshot, store, int(F["max_new_tokens"]), int(F["batch"]))
        torch.cuda.synchronize()
        if store:
            raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): stop and report")
        return res

    return Engine(out, frozen, mpos, loader, layout, prune, restore, score, float(R["alpha"]), float(R["tolerance"]),
                  float(R["harm_limit"]),
                  record={**record, "model": key, "card": card, "pin": rc["model"], "weights_verified": True,
                          "freeze_list_sha256": G["freeze_list_sha256"], "calibration_sha256": cal_sha, "parameters": total,
                          "code_sha256": code_sha256()},
                  kind=kind, dense_twice=dense_twice,
                  peak=lambda: int(torch.cuda.max_memory_allocated(dev)),
                  reset_peak=lambda: torch.cuda.reset_peak_memory_stats(dev))


# ============================================================================ step B: the dry run on known data
def dev_loader(cfg: dict, key: str):
    """The dry run's items: the 2,000 DEV items of fqa_final.jsonl (the nm-generation split), hash-checked."""
    from .nm_generation import dev_rows

    G = _G(cfg)
    D, F = G["dryrun"], G["fqa"]

    def load() -> list[dict]:
        sp = json.loads(resolve_path(cfg, D["split_file"]).read_text(encoding="utf-8"))
        ids = sp["dev"]["ids"]
        if set_sha(ids) != D["dev_sha256"] or sp["dev"]["sha256"] != D["dev_sha256"]:
            raise SystemExit("the DEV split does not match its hash")
        p = data_dir(s2.model_rc(cfg, key)) / F["final_file"]
        if sha256_file(p) != F["final_sha256"]:
            raise SystemExit(f"{p} differs from its pinned hash")
        return dev_rows(_read_jsonl(p), ids)

    return load


def dryrun_root(cfg: dict) -> Path:
    return out_dir(cfg) / "dryrun"


def dryrun(cfg: dict) -> Path:
    key = _G(cfg)["dryrun"]["model"]
    if _git("status", "--porcelain") != "":
        raise SystemExit("the working tree is not clean: commit first")
    out = dryrun_root(cfg) / key
    with process_time(out, "dryrun"):
        _engine(cfg, key, out, dev_loader(cfg, key), "DRY RUN on the 2,000 DEV items of fqa_final.jsonl (no sealed item)",
                {}, dense_twice=True).run()
    return dryrun_check(cfg)


def dryrun_check(cfg: dict) -> Path:
    """Every per-item result of the dry run that the study2-generation run also recorded (dense, and the levels both
    scored) must be identical: the prediction text and its correctness."""
    G = _G(cfg)
    key = G["dryrun"]["model"]
    R = resolve_path(cfg, G["dryrun"]["recorded"])
    out = dryrun_root(cfg) / key
    conf = read_json(out / "confirm.json")
    mine = read_json(out / "dense_outcomes.json")
    rec_d = read_json(R / key / "dense_fqa.json")
    if sha256_file(R / key / "dense_fqa.json") != read_json(R / key / "dense.json")["answers_sha256"]:
        raise SystemExit("the recorded dense answers do not match their hash")

    def same(a: dict, b: dict) -> list[str]:
        return sorted(q for q in b if q not in a or a[q][2] != b[q]["pred"] or a[q][0] != b[q]["correct"]) + \
            sorted(set(a) - set(b))

    cmp = [{"what": "dense", "items": len(rec_d), "differing": len(same(mine, rec_d))}]
    for rp in sorted((out / "runs").glob("seed*/*/result.json")):
        r = read_json(rp)
        ed = R / key / f"{key}_seed{r['seed']}_{r['name']}"
        if (ed / "fqa.json").exists():
            rr = read_json(ed / "result.json")
            if sha256_file(ed / "fqa.json") != rr["fqa"]["answers_sha256"]:
                raise SystemExit(f"{ed} does not match its recorded hash")
            oc = read_json(rp.parent / "outcomes.json")
            cmp.append({"what": f"seed {r['seed']} {r['name']} ({r['role']})", "items": len(oc),
                        "differing": len(same(oc, read_json(ed / "fqa.json")))})
    rep = read_json(out / "dense_repeat.json")
    harm_levels = {f"seed {s} {c['harm']['name']}" for s, c in conf["claims"].items()}
    compared = {c["what"].split(" (")[0] for c in cmp}
    passed = (all(c["differing"] == 0 for c in cmp) and rep["identical"] and harm_levels <= compared
              and all(c["items"] == 2000 for c in cmp))
    rec = {"label": LABEL, "model": key, "passed": bool(passed), "compared": cmp, "dense_repeat": rep,
           "claims_on_dev": {s: {"fqa_claim": c["fqa_claim"]["name"], "first_failure": c["first_failure"],
                                 "harm": {k: c["harm"][k] for k in ("name", "lost", "gained", "lower", "shown")}}
                             for s, c in conf["claims"].items()},
           "work": conf["work"], "invocations": conf["invocations"], "code_sha256": code_sha256(),
           "commit": conf["meta"]["commit"], "clean_tree": conf["meta"]["clean_tree"], "meta": _meta()}
    p = dryrun_root(cfg) / "check.json"
    atomic_write_json(p, rec)
    if not passed:
        raise SystemExit(f"the dry run does not reproduce the recorded results ({p}): stop")
    return p


# ============================================================================ step C: seal
def plan_commit(cfg: dict) -> dict:
    """The registered commit: the plan's last commit, which must be HEAD, on a clean tree, and pushed."""
    pf = resolve_path(cfg, _G(cfg)["plan_file"])
    rel = pf.resolve().relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"commit {rel} first")
    if _git("status", "--porcelain") != "":
        raise SystemExit("the working tree is not clean")
    if _git("rev-parse", "HEAD") != commit:
        raise SystemExit(f"HEAD is not the plan's commit {commit[:12]}: the registered commit must be the plan's")
    if not _git("branch", "-r", "--contains", commit).strip():
        raise SystemExit("push the plan's commit first")
    return {"path": rel, "commit": commit, "sha256": sha256_file(pf)}


def seal(cfg: dict) -> Path:
    G = _G(cfg)
    S = G["sealed"]
    od = out_dir(cfg)
    reg_p = od / "registration.json"
    if reg_p.exists():
        raise SystemExit(f"{reg_p} exists: the file is sealed already")
    plan = plan_commit(cfg)
    text = resolve_path(cfg, G["plan_file"]).read_text(encoding="utf-8")
    for k in ("sha256", "file_id_sha256", "excluded_sha256", "id_sha256"):
        if not S.get(k) or S[k] not in text:
            raise SystemExit(f"the plan does not cite the sealed {k}")
    prov_p = od / "provenance" / "provenance.json"
    prov = read_json(prov_p)
    if not all(prov["verdict"].values()) or any(prov["sealed"][k] != S[k] for k in ("file_id_sha256", "excluded_sha256",
                                                                                     "id_sha256", "n")):
        raise SystemExit("the provenance record does not verify")
    excluded = [e["qid"] for e in prov["overlap"]["exclusion"]["excluded"]]
    if set_sha(excluded) != S["excluded_sha256"]:
        raise SystemExit("the exclusion list does not match its pinned hash")
    dck_p = dryrun_root(cfg) / "check.json"
    dck = read_json(dck_p)
    if not dck["passed"] or dck["code_sha256"] != code_sha256():
        raise SystemExit("the dry run did not pass, or the code differs from the dry run's")
    att_p = od / "attainability" / "attainability.json"
    if read_json(att_p)["p_f2"] < 0.5:
        raise SystemExit("F2's plug-in probability is below 0.5")
    if zcrit_value(cfg, int(S["n"])) is None:
        raise SystemExit(f"no certified critical value for n = {S['n']}: run zcrit first")
    src = data_dir(s2.model_rc(cfg, s2.model_keys(cfg)[0])) / S["source"]
    if sha256_file(src) != S["sha256"]:
        raise SystemExit(f"{src} differs from the registered hash")
    sd = od / "sealed"
    sd.mkdir(parents=True, exist_ok=True)
    dst = sd / "fqa_sealed.jsonl"
    tmp = sd / "fqa_sealed.jsonl.tmp"
    shutil.copyfile(src, tmp)                  # bytes only; nothing is parsed
    if sha256_file(tmp) != S["sha256"]:
        raise SystemExit("the sealed copy differs from its source")
    tmp.replace(dst)
    cfg_p = REPO / "configs" / "study3.yaml"
    reg = {"label": LABEL, "sealed_at": time.time(), "plan": plan,
           "config": {"path": "configs/study3.yaml", "sha256": sha256_file(cfg_p)},
           "sealed": {"path": str(dst), "sha256": S["sha256"], "file_n": int(S["file_n"]), "file_id_sha256": S["file_id_sha256"],
                      "exclusion": S["exclusion"], "excluded": excluded, "excluded_sha256": S["excluded_sha256"],
                      "n": int(S["n"]), "id_sha256": S["id_sha256"], "id_prefix": S["id_prefix"], "source": str(src)},
           "freeze_list_sha256": G["freeze_list_sha256"], "provenance_sha256": sha256_file(prov_p),
           "dryrun_check_sha256": sha256_file(dck_p), "attainability_sha256": sha256_file(att_p),
           "zcrit_sha256": sha256_file(od / "zcrit.json"), "code_sha256": code_sha256(),
           "models": list(G["mmlu_claims"]), "seeds": cfg["study2"]["seeds"], "levels": cfg["study2"]["levels"],
           "mmlu_claims": G["mmlu_claims"], "rule": G["rule"], "fqa": G["fqa"], "cards": G["cards"],
           "hypotheses": G["hypotheses"], "secondaries": G["secondaries"], "meta": _meta()}
    atomic_write_json(reg_p, reg)
    (od / "registration.sha256").write_text(sha256_file(reg_p) + "  registration.json\n", encoding="utf-8", newline="\n")
    return reg_p


# ============================================================================ step D: one model's sealed invocation
def preflight(cfg: dict, key: str) -> dict:
    G = _G(cfg)
    od = out_dir(cfg)
    reg_p = od / "registration.json"
    if not reg_p.exists():
        raise SystemExit("seal first")
    h = sha256_file(reg_p)
    if (od / "registration.sha256").read_text(encoding="utf-8").split()[0] != h:
        raise SystemExit("registration.json changed after sealing: stop")
    reg = read_json(reg_p)
    if _git("status", "--porcelain") != "":
        raise SystemExit("the working tree is not clean")
    if _git("rev-parse", "HEAD") != reg["plan"]["commit"]:
        raise SystemExit(f"HEAD is not the registered commit {reg['plan']['commit'][:12]}")
    if sha256_file(resolve_path(cfg, G["plan_file"])) != reg["plan"]["sha256"]:
        raise SystemExit("the plan differs from the registered plan")
    if sha256_file(REPO / "configs" / "study3.yaml") != reg["config"]["sha256"]:
        raise SystemExit("the config differs from the registered config")
    if code_sha256() != reg["code_sha256"]:
        raise SystemExit("the code differs from the registered code")
    if sha256_file(Path(reg["sealed"]["path"])) != reg["sealed"]["sha256"] or reg["sealed"]["sha256"] != G["sealed"]["sha256"]:
        raise SystemExit("the sealed file changed after sealing: stop")
    if key not in reg["models"]:
        raise SystemExit(f"{key} is not a registered model")
    return {"registration": reg, "registration_sha256": h}


def sealed_loader(reg: dict):
    def load() -> list[dict]:
        p = Path(reg["sealed"]["path"])
        if sha256_file(p) != reg["sealed"]["sha256"]:
            raise SystemExit("the sealed file changed after sealing")
        rows = _read_jsonl(p)
        if set_sha(r["qid"] for r in rows) != reg["sealed"]["file_id_sha256"] or len(rows) != int(reg["sealed"]["file_n"]):
            raise SystemExit("the sealed file's ids do not match the registration")
        ex = set(reg["sealed"]["excluded"])
        if set_sha(ex) != reg["sealed"]["excluded_sha256"]:
            raise SystemExit("the registered exclusion list does not verify")
        rows = [r for r in rows if r["qid"] not in ex]        # the registered exclusion (option B), before anything is scored
        if set_sha(r["qid"] for r in rows) != reg["sealed"]["id_sha256"] or len(rows) != int(reg["sealed"]["n"]):
            raise SystemExit("the retained rows do not match the registration")
        return rows

    return load


def confirm(cfg: dict, key: str) -> Path:
    pre = preflight(cfg, key)
    out = out_dir(cfg) / "confirm" / key
    with process_time(out, "confirm"):
        _engine(cfg, key, out, sealed_loader(pre["registration"]), "CONFIRMATION (sealed set)",
                {"registration_sha256": pre["registration_sha256"], "plan": pre["registration"]["plan"]}).run()
    return out / "confirm.json"


class process_time:
    """Appends one line per process to ``<out>/process_time.jsonl``: wall time from before the model is loaded to the
    end, the card, and how it ended (the GPU hours of the report)."""

    def __init__(self, out: Path, what: str):
        self.out, self.what = Path(out), what

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, et, ev, tb):
        self.out.mkdir(parents=True, exist_ok=True)
        rec = {"what": self.what, "pid": os.getpid(), "start": self.t0, "end": time.time(), "seconds": time.time() - self.t0,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "status": "ok" if et is None else f"{et.__name__}: {ev}"}
        with open(self.out / "process_time.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return False


def gpu_hours(root: Path) -> dict:
    out = {}
    for p in sorted(root.glob("*/process_time.jsonl")):
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        out[p.parent.name] = {"processes": len(recs), "hours": sum(r["seconds"] for r in recs) / 3600,
                              "cards": sorted({str(r["cuda_visible_devices"]) for r in recs})}
    return out


# ============================================================================ step E: the analysis (CPU; stored outcomes only)
def _level_arrays(ld: Path, qids: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    r = read_json(ld / "result.json")
    if sha256_file(ld / "outcomes.json") != r["outcomes_sha256"]:
        raise SystemExit(f"{ld}: the stored outcomes do not verify")
    oc = read_json(ld / "outcomes.json")
    return r, np.array([oc[q][0] for q in qids]), np.array([oc[q][1] for q in qids])


def _cnt(d: np.ndarray, c: np.ndarray, idx=None) -> tuple[int, int, int]:
    if idx is not None:
        d, c = d[idx], c[idx]
    return int(len(d)), int((d & ~c).sum()), int((~d & c).sum())


def half_draws(n: int, draws: int, seed: int) -> list[np.ndarray]:
    """S5's subsets: ``draws`` random halves (floor(n / 2) items without replacement), seeded per draw."""
    return [np.sort(np.random.default_rng([int(seed), d]).choice(n, n // 2, replace=False)) for d in range(int(draws))]


def analyze_model(cfg: dict, mdir: Path, key: str, frozen: dict, mpos: dict, z: float | None, halves: list) -> dict:
    G = _G(cfg)
    R, Sx = G["rule"], G["secondaries"]
    alpha, tol, lim, tol2 = float(R["alpha"]), float(R["tolerance"]), float(R["harm_limit"]), float(Sx["limit2"])
    conf = read_json(mdir / "confirm.json")
    drec = read_json(mdir / "dense.json")
    if sha256_file(mdir / "dense_outcomes.json") != drec["outcomes_sha256"]:
        raise SystemExit(f"{mdir}: the dense outcomes do not verify")
    doc = read_json(mdir / "dense_outcomes.json")
    qids = sorted(doc)
    dc, dr = np.array([doc[q][0] for q in qids]), np.array([doc[q][1] for q in qids])
    nl = len(frozen[min(frozen)])
    runs = {}
    for s in sorted(frozen):
        claim = read_json(mdir / "runs" / f"seed{s}" / "claim.json")
        L = {}
        for k, e in enumerate(frozen[s], start=1):
            ld = mdir / "runs" / f"seed{s}" / e["name"]
            if (ld / "result.json").exists():
                L[k] = _level_arrays(ld, qids)
        lad = {k: v for k, v in L.items() if v[0]["role"] == "ladder"}
        prim = sequence_over({k: ladder_test(*_cnt(dc, v[1]), alpha, tol)["pass"] for k, v in lad.items()}, nl)
        if prim["censored"] or prim["position"] != claim["fqa_claim"]["position"]:
            raise SystemExit(f"{key} seed {s}: the re-derived claim differs from the recorded claim")
        m = mpos[s]
        n, lost, gained = _cnt(dc, L[m][1])
        harm = {**harm_test(n, lost, gained, alpha, lim), "p": harm_p(n, lost, gained, lim), "n": n, "lost": lost, "gained": gained}
        if harm["shown"] != claim["harm"]["shown"]:
            raise SystemExit(f"{key} seed {s}: the re-derived harm test differs from the recorded one")
        desc = []
        for k, (r, c, cr) in sorted(L.items()):
            n_, l_, g_ = _cnt(dc, c)
            q = (l_ + g_) / n_
            d_ = (l_ - g_) / n_
            lt = ladder_test(n_, l_, g_, alpha, tol)
            desc.append({"position": k, "name": r["name"], "level": r["level"], "share_of_all": r["share_of_all"], "role": r["role"],
                         "n": n_, "lost": l_, "gained": g_, "loss_points": 100 * d_,
                         "se_points": 100 * math.sqrt(max(q - d_ * d_, 0.0) / n_), "upper": lt["upper"], "pass": lt["pass"],
                         "lower": lower_bound(n_, l_, g_, alpha), "accuracy_dense": float(dc.mean()), "accuracy": float(c.mean()),
                         "relaxed": dict(zip(("n", "lost", "gained"), _cnt(dr, cr))), "relaxed_accuracy": float(cr.mean()),
                         "v2_pass": v2_test(n_, l_, g_, tol, z) if z is not None else None, "seconds": r["seconds"]})
        s1 = sequence_over({k: v2_test(*_cnt(dc, v[1]), tol, z) for k, v in L.items()}, nl) if z is not None else None
        s2_ = sequence_over({k: ladder_test(*_cnt(dc, v[1]), alpha, tol2)["pass"] for k, v in L.items()}, nl)
        rn, rl, rg = _cnt(dr, L[m][2])
        s3 = {"ladder": sequence_over({k: ladder_test(*_cnt(dr, v[2]), alpha, tol)["pass"] for k, v in L.items()}, nl),
              "harm": {**harm_test(rn, rl, rg, alpha, lim), "p": harm_p(rn, rl, rg, lim), "n": rn, "lost": rl, "gained": rg}}
        hs = []
        for idx in halves:
            sq = sequence_over({k: ladder_test(*_cnt(dc, v[1], idx), alpha, tol)["pass"] for k, v in L.items()}, nl)
            hn, hl, hg = _cnt(dc, L[m][1], idx)
            hs.append({"position": sq["position"], "censored": sq["censored"],
                       "harm_shown": harm_test(hn, hl, hg, alpha, lim)["shown"]})
        runs[str(s)] = {"run": f"{key}/seed{s}", "model": key, "seed": s, "fqa_claim": claim["fqa_claim"],
                        "first_failure": claim["first_failure"], "mmlu_claim": claim["mmlu_claim"], "joint_claim": claim["joint_claim"],
                        "fqa_below_mmlu": claim["fqa_claim"]["position"] < m, "harm": {**harm, "position": m,
                                                                                         "name": frozen[s][m - 1]["name"],
                                                                                         "scored_as": L[m][0]["role"]},
                        "levels": desc, "S1_exact_v2": s1, "S2_limit2": s2_, "S3_relaxed": s3, "S5_halves": hs}
    return {"model": key, "dense": {"n": len(qids), "accuracy": float(dc.mean()), "relaxed_accuracy": float(dr.mean())},
            "runs": runs, "kind": conf["kind"], "card": conf.get("card"), "work": conf["work"],
            "invocations": conf["invocations"], "commit": conf["meta"]["commit"], "clean_tree": conf["meta"]["clean_tree"],
            "registration_sha256": conf.get("registration_sha256"), "qids_sha256": set_sha(qids)}


def analyze(cfg: dict, dry: bool = False) -> Path:
    G = _G(cfg)
    H = G["hypotheses"]
    alpha = float(G["rule"]["alpha"])
    root = dryrun_root(cfg) if dry else out_dir(cfg) / "confirm"
    fl = freeze_list(cfg)
    keys = [k for k in G["mmlu_claims"] if (root / k / "confirm.json").exists()]
    if not keys:
        raise SystemExit(f"nothing to analyse under {root}")
    first = read_json(root / keys[0] / "dense_outcomes.json")
    n = len(first)
    z = zcrit_value(cfg, n)
    halves = half_draws(n, int(G["secondaries"]["half_draws"]), int(G["secondaries"]["half_seed"]))
    models = {}
    for key in keys:
        frozen, mpos = frozen_runs(cfg, fl, key)
        models[key] = analyze_model(cfg, root / key, key, frozen, mpos, z, halves)
    if len({m["qids_sha256"] for m in models.values()}) != 1:
        raise SystemExit("the models were not scored on the same items")
    runs = {r["run"]: r for m in models.values() for r in m["runs"].values()}
    model_of = {k: r["model"] for k, r in runs.items()}
    complete = (not dry) and len(keys) == len(G["mmlu_claims"])
    fpos = {k: r["fqa_claim"]["position"] for k, r in runs.items()}
    mpos_ = {k: r["mmlu_claim"]["position"] for k, r in runs.items()}
    shown = {k: r["harm"]["shown"] for k, r in runs.items()}
    hol = holm({k: r["harm"]["p"] for k, r in runs.items()}, alpha)
    f2 = f2_support(shown, model_of, int(H["f2_runs"]), int(H["f2_models"]))
    f2h = f2_support({k: v["rejected"] for k, v in hol.items()}, model_of, int(H["f2_runs"]), int(H["f2_models"]))
    rel_shown = {k: r["S3_relaxed"]["harm"]["shown"] for k, r in runs.items()}
    nd = len(halves)
    half_f1 = [all(r["S5_halves"][d]["position"] < r["mmlu_claim"]["position"] for r in runs.values()) for d in range(nd)]
    half_f2 = [f2_support({k: r["S5_halves"][d]["harm_shown"] for k, r in runs.items()}, model_of, int(H["f2_runs"]),
                          int(H["f2_models"]))["supported"] for d in range(nd)]
    rec = {"label": LABEL, "dry_run": bool(dry), "complete": complete, "items": n, "zcrit": z, "models": models,
           "hypotheses": {
               "F1": {"criterion": "in every run the FreebaseQA claim is below the MMLU claim",
                      "supported": f1_support(fpos, mpos_) if complete else None,
                      "runs_below": sum(fpos[k] < mpos_[k] for k in runs), "of": len(runs)},
               "F2": {"criterion": f"harm shown in at least {H['f2_runs']} of 12 runs, covering at least {H['f2_models']} models",
                      "supported": f2["supported"] if complete else None, "runs": f2["runs"], "models": f2["models"]}},
           "holm": {"tests": hol, "F2_with_holm": f2h["supported"] if complete else None, "runs": f2h["runs"], "models": f2h["models"]},
           "secondaries": {
               "S3_relaxed": {"F1": f1_support({k: r["S3_relaxed"]["ladder"]["position"] for k, r in runs.items()}, mpos_)
                              if complete else None,
                              "F2": f2_support(rel_shown, model_of, int(H["f2_runs"]), int(H["f2_models"]))},
               "S5_halves": {"draws": nd, "F1_share": float(np.mean(half_f1)), "F2_share": float(np.mean(half_f2))}},
           "gpu_hours": gpu_hours(root), "meta": _meta()}
    od = (dryrun_root(cfg) if dry else out_dir(cfg)) / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "analysis.json", rec)
    (od / "analysis.md").write_text(render(rec), encoding="utf-8")
    return od / "analysis.json"


def _lv(x: float) -> str:
    return f"{100 * float(x):g} %"


def render(R: dict) -> str:
    L = [f"# Study 3 analysis{' (DRY RUN on DEV)' if R['dry_run'] else ''}", "", f"**{LABEL}**", "",
         f"Items: {R['items']}. Complete: {R['complete']}. z* (S1): {R['zcrit']}.", ""]
    H = R["hypotheses"]
    L += [f"* **F1** ({H['F1']['criterion']}): supported = {H['F1']['supported']} ({H['F1']['runs_below']} of {H['F1']['of']} runs)",
          f"* **F2** ({H['F2']['criterion']}): supported = {H['F2']['supported']} ({H['F2']['runs']} runs; models {H['F2']['models']})",
          f"* **F2 with Holm** (secondary): {R['holm']['F2_with_holm']} ({R['holm']['runs']} runs; models {R['holm']['models']})", "",
          "| run | FreebaseQA claim | first failure | MMLU claim | joint claim | harm level: loss (lost / gained) | lower | shown | p | Holm p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in R["models"].values():
        for r in m["runs"].values():
            h = r["harm"]
            hp = R["holm"]["tests"][r["run"]]
            L.append(f"| {r['run']} | {r['fqa_claim']['name'] or 'none'} | {r['first_failure'] or '-'} | {r['mmlu_claim']['name']} | "
                     f"{r['joint_claim']['name'] or 'none'} | {h['name']}: {100 * h['estimate']:+.2f} ({h['lost']} / {h['gained']}) | "
                     f"{100 * h['lower']:+.2f} | {h['shown']} | {h['p']:.2e} | {hp['p_holm']:.2e} |")
    L += ["", "## Every scored level", "", "| run | level | role | loss | lost / gained | SE | upper | lower | pass | v2 pass | relaxed loss |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in R["models"].values():
        for r in m["runs"].values():
            for d in r["levels"]:
                rl = d["relaxed"]
                L.append(f"| {r['run']} | {_lv(d['level'])} | {d['role']} | {d['loss_points']:+.2f} | {d['lost']} / {d['gained']} | "
                         f"{d['se_points']:.2f} | {100 * d['upper']:+.2f} | {100 * d['lower']:+.2f} | {d['pass']} | {d['v2_pass']} | "
                         f"{100 * (rl['lost'] - rl['gained']) / rl['n']:+.2f} |")
    L += ["", "## Secondaries", "", "| run | S1 (exact v2) | S2 (2 points) | S3 relaxed ladder | S3 relaxed harm | S5 halves: median position, censored, harm shown |",
          "|---|---|---|---|---|---|"]
    for m in R["models"].values():
        for r in m["runs"].values():
            def sq(x):
                return "n/a" if x is None else f"{x['position']}{' (censored)' if x['censored'] else ''}"
            hs = r["S5_halves"]
            L.append(f"| {r['run']} | {sq(r['S1_exact_v2'])} | {sq(r['S2_limit2'])} | {sq(r['S3_relaxed']['ladder'])} | "
                     f"{r['S3_relaxed']['harm']['shown']} | {float(np.median([h['position'] for h in hs])):g}, "
                     f"{sum(h['censored'] for h in hs)}, {sum(h['harm_shown'] for h in hs)} of {len(hs)} |")
    S = R["secondaries"]
    L += ["", f"* S3 relaxed: F1 {S['S3_relaxed']['F1']}, F2 {S['S3_relaxed']['F2']}",
          f"* S5 halves: F1 in {100 * S['S5_halves']['F1_share']:.0f} % of {S['S5_halves']['draws']} draws, F2 in "
          f"{100 * S['S5_halves']['F2_share']:.0f} %", "", f"GPU hours: {json.dumps(R['gpu_hours'])}", ""]
    return "\n".join(L)
