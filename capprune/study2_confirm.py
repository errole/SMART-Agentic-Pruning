"""Study 2 confirmation and analysis (docs/study2_plan.md, registered): ``capprune study2 confirm | dryrun | analyze``.

* ``confirm --model K``  (GPU) model K's sealed set is read once, by one invocation, after every check below passes. The
                         dense model and all 36 runs (calibration seeds 0, 1, 2 x 12 levels) are scored 0-shot in
                         identical batches (100 per batch, question order seed 2026, a 32,768-token budget, any
                         out-of-memory shrink applied to both sides); the fixed-sequence claim of every run (paper A's
                         rule: Clopper-Pearson union bound, per-category IUT, 3 points, alpha 0.05); S3 (5-shot) of the
                         dense model and of each run's claimed level. Per item, both sides' correctness, predicted letter
                         and four answer-letter log-probabilities are persisted before the next level.
                         Refused before any item row is read unless: the working tree is clean; the plan is committed,
                         unchanged and records all four registration hashes; the freeze list hashes to the registered
                         value (``study2.confirmation.freeze_list_sha256``) and records the same registrations; the
                         model's weight files, calibration pool and admissibility verify; and the first level's
                         regenerated mask equals its frozen hash. Every later level is scored only if its regenerated
                         mask equals its frozen hash; otherwise the invocation stops.
* ``dryrun``             (GPU) the same pipeline on Qwen3-8B seed 0 with the feasibility evaluation set (9,927 screening
                         items; never a sealed item) in place of the sealed set: dense plus the 8 levels shared with the
                         feasibility run. Every per-item result must equal the feasibility run's (dense correctness,
                         predicted letters and letter log-probabilities; pruned correctness; batch budgets), and the rule
                         must claim the 20 % level; otherwise it stops.
* ``analyze``            (CPU) per run: the primary claim (re-derived from the stored outcomes and checked against the
                         claim written at confirmation), the description of every level (estimates, one-sided bounds,
                         simultaneous Bonferroni bounds), S1-S7, and H1-H3 against their registered criteria. Arm A was
                         not run (user decision, 2026-11-29): H4 is "not evaluated".

The engine (``Engine``) takes the model-specific functions (prune, restore, score) as arguments, so the CPU tests run it
on a toy model with the real Wanda, restore and hashing code.
"""
from __future__ import annotations

import gc
import os
import json
import time
import zlib
from pathlib import Path

import numpy as np

from . import study2 as s2
from . import unstructured_feasibility as uf
from .config import data_dir, resolve_path
from .confirmatory import CATS, _git, _read_jsonl, counts_from_outcomes, set_sha
from .utils.io import atomic_write_json, atomic_write_text, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("study2.confirm")
LABEL = s2.LABEL
ARM_A = {"status": "not run", "H4": "not evaluated",
         "decision": "the user, 2026-11-29: arm A is not run (plan section 4: without a paid key supplied before the core "
                     "confirmation starts, arm A is recorded as not run and H4 as not evaluated)"}


def _C(cfg: dict) -> dict:
    return cfg["study2"]["confirmation"]


def confirm_root(cfg: dict) -> Path:
    return resolve_path(cfg, _C(cfg)["out_dir"])


def dryrun_root(cfg: dict) -> Path:
    return resolve_path(cfg, cfg["study2"]["dryrun"]["out_dir"])


def _meta() -> dict:
    return uf._meta()


# ============================================================================ pure rules (CPU-tested)
def make_batches(rows: list[dict], order_seed: int, size: int) -> list[tuple[str, int, list[dict]]]:
    """Per category (CATS order): the items in ``question_order(sorted qids, seed, category)``, in batches of ``size``
    (as the feasibility run and paper A's confirmation)."""
    from .adaptive.evaluator import question_order

    out = []
    for c in CATS:
        rmap = {r["qid"]: r for r in rows if r["category"] == c}
        order = question_order(sorted(rmap), int(order_seed), c)
        out += [(c, i, [rmap[q] for q in order[i : i + int(size)]]) for i in range(0, len(order), int(size))]
    return out


def cp_test(alpha: float, tol: float):
    """Paper A's per-checkpoint decision: ``screen_confirm.iut_test`` (CP union bound, per-category IUT)."""
    from .screen_confirm import iut_test

    return lambda counts: iut_test(counts, alpha, tol)


def exact_test(alpha: float, tol: float, zcrit):
    """S1: the exact score test (grid v2) in the same IUT: a category certifies iff its restricted-MLE score statistic
    is <= the certified critical value z*(n, tol, alpha)."""
    from . import bounds as B

    def test(counts):
        z = {c: float(B.score_z(n, np.array([kp]), np.array([km]), tol)[0]) for c, (n, kp, km) in counts.items()}
        zc = {c: float(zcrit(n, tol, alpha)) for c, (n, _, _) in counts.items()}
        ok = {c: z[c] <= zc[c] for c in counts}
        return {"pass": all(ok.values()), "z": z, "z_crit": zc, "certified": ok,
                "estimate": {c: (kp - km) / n for c, (n, kp, km) in counts.items()}}

    return test


def sequence(levels: list[dict], test) -> dict:
    """Fixed-sequence testing over ``levels`` (ascending; each {"name", "level", "zeroed", "counts"}): each level is
    decided by ``test``, testing stops at the first failure, the claim is the last passing level (position 0: none)."""
    z = [e["zeroed"] for e in levels]
    if z != sorted(z):
        raise ValueError("levels must be in ascending order")
    tested, claim = [], None
    for k, e in enumerate(levels, start=1):
        r = test(e["counts"])
        tested.append({"position": k, "name": e["name"], "level": e["level"], **r})
        if not r["pass"]:
            break
        claim = (k, e)
    return {"position": claim[0] if claim else 0, "claim": claim[1]["name"] if claim else None,
            "claim_level": float(claim[1]["level"]) if claim else 0.0, "tested": tested,
            "first_failure": tested[-1]["name"] if tested and not tested[-1]["pass"] else None}


def s6_draws(qids, cats, fractions, draws: int, seed: int) -> dict[str, list[np.ndarray]]:
    """S6's subsamples (as paper A's S4): per category n_c = floor(fraction x the category's size) items without
    replacement from the category's items sorted by qid, with ``default_rng([seed, n_c, d, crc32(category)])``."""
    qids, cats = np.asarray(qids), np.asarray(cats)
    by_cat = {}
    for c in CATS:
        ix = np.flatnonzero(cats == c)
        by_cat[c] = ix[np.argsort(qids[ix], kind="stable")]
    out = {}
    for f in fractions:
        lst = []
        for d in range(int(draws)):
            parts = []
            for c in CATS:
                n = int(np.floor(float(f) * len(by_cat[c])))
                rng = np.random.default_rng([int(seed), n, int(d), zlib.crc32(c.encode())])
                parts.append(np.sort(rng.choice(by_cat[c], size=n, replace=False)))
            lst.append(np.concatenate(parts))
        out[f"{float(f):g}"] = lst
    return out


def s7_category(dlogp: np.ndarray, answer: np.ndarray, dense: np.ndarray, cand: np.ndarray, cpred: np.ndarray) -> dict:
    """S7 in one category: the paired loss split into the part a constant answer-letter bias on the dense model's stored
    letter log-probabilities produces (``study2_groundwork.bias_shift``, fitted to the pruned model's accuracy per
    correct letter) and the remainder; with the pruned and dense models' predicted-letter distributions."""
    from .study2_groundwork import LETTERS, bias_shift

    if any(np.count_nonzero(answer == L) == 0 for L in range(4)):
        return {"explained": None, "remainder": None, "note": "a correct letter has no item in this category"}
    b = bias_shift(dlogp, answer, dense, cand)
    obs = b["loss_pruned"]
    return {"observed": obs, "explained": b["loss_model"], "remainder": obs - b["loss_model"], "bias": b["bias"],
            "fit_sq_error": b["fit_sq_error"], "acc_by_letter_pruned": b["acc_by_letter_pruned"],
            "acc_by_letter_bias_model": b["acc_by_letter_model"],
            "pruned_predicted_letters": {LETTERS[L]: int(np.count_nonzero(cpred == L)) for L in range(4)},
            "dense_predicted_letters": {LETTERS[L]: int(np.count_nonzero(dlogp.argmax(1) == L)) for L in range(4)}}


# ============================================================================ the engine (CPU-testable)
class Engine:
    """One model: the first level's mask check, then the item rows (read once), dense 0-shot and 5-shot, every level of
    every seed, each run's claim and S3 at the claim. ``prune(seed, level) -> dict`` prunes the live model from its
    dense weights and returns at least ``mask_hash``; ``restore() -> dict`` restores the dense weights;
    ``scorers[shots](rows, budget) -> (results, budget)`` scores the live model (results: qid -> logp, pred, correct)."""

    def __init__(self, out: Path, frozen: dict[int, list[dict]], seeds, load_items, prune, restore, scorers: dict,
                 max_batch_tokens: int, alpha: float, tol: float, order_seed: int, batch: int, s3_shots: int | None,
                 record: dict | None = None, peak=None, reset_peak=None):
        from .utils.cache import KVCache

        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.frozen = {int(s): list(v) for s, v in frozen.items()}
        self.seeds = [int(s) for s in seeds]
        self.load_items, self.prune_fn, self.restore_fn, self.scorers = load_items, prune, restore, scorers
        self.mbt, self.alpha, self.tol = int(max_batch_tokens), float(alpha), float(tol)
        self.order_seed, self.batch, self.s3_shots = int(order_seed), int(batch), s3_shots
        self.record = dict(record or {})
        self.peak = peak or (lambda: None)
        self.reset_peak = reset_peak or (lambda: None)
        self.cache = KVCache(self.out / "scores.sqlite")
        self.dirty, self.current, self.last_prune = False, None, None   # a freshly loaded model is dense
        self.stats = {"prunes": 0, "restores": 0, "batches_scored": 0, "batches_replayed": 0, "dense_rescored_batches": 0}
        self.rows = self.batches = None

    # ---- the live model's state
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
            raise SystemExit(f"seed {seed} {e['name']}: the regenerated mask {info['mask_hash'][:16]} differs from the "
                             f"frozen {e['mask_hash'][:16]}; the level is not scored: stop")
        self.current, self.last_prune = (seed, e["name"]), info

    # ---- cache keys
    @staticmethod
    def _bk(bt) -> str:
        c, i, rows = bt
        return f"{c}|{i}|{len(rows)}"

    def _dkey(self, shots, bt, b):
        return f"d{shots}|{self._bk(bt)}|b{int(b)}"

    def _dfirst(self, shots, bt):
        return f"d{shots}|{self._bk(bt)}|first"

    def _pkey(self, shots, seed, e, bt):
        return f"p{shots}|s{seed}|{e['name']}|{e['mask_hash'][:16]}|{self._bk(bt)}"

    def _score(self, shots, rows, b):
        res, used = self.scorers[shots](rows, int(b))
        self.stats["batches_scored"] += 1
        return res, int(used)

    # ---- dense and paired passes
    def dense_pass(self, shots: int):
        for bt in self.batches:
            if self.cache.get(self._dfirst(shots, bt)) is not None:
                self.stats["batches_replayed"] += 1
                continue
            self._dense()
            res, b = self._score(shots, bt[2], self.mbt)
            self.cache.put(self._dkey(shots, bt, b), {"items": res, "budget": b})
            self.cache.put(self._dfirst(shots, bt), {"budget": b})

    def pair_pass(self, shots: int, seed: int, e: dict) -> int:
        """The pruned side of every batch at the dense side's budget; if a side shrinks, the other side is rescored at
        the smaller budget (the dense weights are restored for that), until both sides of every batch share a layout.
        Returns the number of dense rescoring rounds."""
        rounds = 0
        while True:
            todo = [bt for bt in self.batches if not (self.cache.get(self._pkey(shots, seed, e, bt)) or {}).get("items")]
            if rounds == 0:
                self.stats["batches_replayed"] += len(self.batches) - len(todo)
            if todo:
                self._pruned(seed, e)
                for bt in todo:
                    rec = self.cache.get(self._pkey(shots, seed, e, bt))
                    b = int(rec["budget"]) if rec else int(self.cache.get(self._dfirst(shots, bt))["budget"])
                    res, bc = self._score(shots, bt[2], b)
                    self.cache.put(self._pkey(shots, seed, e, bt), {"items": res, "budget": bc})
            need = [bt for bt in self.batches
                    if self.cache.get(self._dkey(shots, bt, self.cache.get(self._pkey(shots, seed, e, bt))["budget"])) is None]
            if not need:
                return rounds
            rounds += 1
            self._dense()
            for bt in need:
                b = int(self.cache.get(self._pkey(shots, seed, e, bt))["budget"])
                res, bd = self._score(shots, bt[2], b)
                self.stats["dense_rescored_batches"] += 1
                self.cache.put(self._dkey(shots, bt, bd), {"items": res, "budget": bd})
                if bd != b:  # the dense side shrank further: the pruned side follows
                    self.cache.put(self._pkey(shots, seed, e, bt), {"items": None, "budget": bd})

    # ---- arrays
    def _index(self):
        return {q: i for i, q in enumerate(self.qids)}

    def dense_arrays(self, shots: int) -> dict:
        ix = self._index()
        n = len(self.qids)
        a = {"correct": np.zeros(n, bool), "pred": np.zeros(n, np.int8), "logp": np.zeros((n, 4)), "budget": np.zeros(n, np.int64)}
        for bt in self.batches:
            b = int(self.cache.get(self._dfirst(shots, bt))["budget"])
            d = self.cache.get(self._dkey(shots, bt, b))
            for r in bt[2]:
                v, i = d["items"][r["qid"]], ix[r["qid"]]
                a["correct"][i], a["pred"][i], a["logp"][i], a["budget"][i] = bool(v["correct"]), int(v["pred"]), v["logp"], b
        return a

    def pair_arrays(self, shots: int, seed: int, e: dict) -> dict:
        ix = self._index()
        n = len(self.qids)
        a = {k: np.zeros(n, bool) for k in ("dense", "cand")}
        a.update({"dense_pred": np.zeros(n, np.int8), "cand_pred": np.zeros(n, np.int8), "dense_logp": np.zeros((n, 4)),
                  "cand_logp": np.zeros((n, 4)), "budget": np.zeros(n, np.int64), "first_budget": np.zeros(n, np.int64)})
        for bt in self.batches:
            p = self.cache.get(self._pkey(shots, seed, e, bt))
            d = self.cache.get(self._dkey(shots, bt, p["budget"]))
            fb = int(self.cache.get(self._dfirst(shots, bt))["budget"])
            for r in bt[2]:
                q, i = r["qid"], ix[r["qid"]]
                a["dense"][i], a["cand"][i] = bool(d["items"][q]["correct"]), bool(p["items"][q]["correct"])
                a["dense_pred"][i], a["cand_pred"][i] = int(d["items"][q]["pred"]), int(p["items"][q]["pred"])
                a["dense_logp"][i], a["cand_logp"][i] = d["items"][q]["logp"], p["items"][q]["logp"]
                a["budget"][i], a["first_budget"][i] = int(p["budget"]), fb
        return a

    def _base(self) -> dict:
        return {"qids": np.array(self.qids), "category": self.cats, "source": self.sources, "answer": self.answers}

    @staticmethod
    def _save(path: Path, arrays: dict) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return sha256_file(path)

    # ---- the run
    def run(self) -> dict:
        t_start = time.time()
        inv = {"started": t_start, "commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == ""}
        s0 = self.seeds[0]
        self._pruned(s0, self.frozen[s0][0])  # the first regenerated mask equals its frozen hash before any row is read
        inv["first_mask_check"] = {"seed": s0, "level": self.frozen[s0][0]["name"], "match": True}
        rows = self.load_items()                 # the only read of the item rows in this invocation
        inv["items_read_at"] = time.time()
        with open(self.out / "invocations.jsonl", "a", encoding="utf-8") as f:   # every read is recorded
            f.write(json.dumps({"event": "items_read", **inv}) + "\n")
        rows = sorted(rows, key=lambda r: (CATS.index(r["category"]), r["qid"]))
        self.rows, self.qids = rows, [r["qid"] for r in rows]
        if len(set(self.qids)) != len(self.qids):
            raise SystemExit("duplicate item ids")
        self.cats = np.array([r["category"] for r in rows])
        self.sources = np.array([str(r.get("source", "")) for r in rows])
        self.answers = np.array([int(r["answer"]) for r in rows], dtype=np.int8)
        self.batches = make_batches(rows, self.order_seed, self.batch)
        items = {"n": len(rows), "qid_sha256": set_sha(self.qids), "per_category": {c: int((self.cats == c).sum()) for c in CATS}}
        # ---- dense: 0-shot, then 5-shot (S3)
        dense_files = {}
        for shots in [0] + ([int(self.s3_shots)] if self.s3_shots else []):
            p = self.out / f"dense{shots}.npz"
            t0 = time.perf_counter()
            self.dense_pass(shots)
            if not p.exists():
                a = self.dense_arrays(shots)
                h = self._save(p, {**self._base(), **a})
                acc = {c: float(a["correct"][self.cats == c].mean()) for c in CATS} | {"all": float(a["correct"].mean())}
                atomic_write_json(self.out / f"dense{shots}.json", {"label": LABEL, "shots": shots, "items": items,
                                                                    "accuracy": acc, "outcomes_sha256": h,
                                                                    "seconds": time.perf_counter() - t0, "meta": _meta()})
            rec = read_json(self.out / f"dense{shots}.json")
            if sha256_file(p) != rec["outcomes_sha256"]:
                raise SystemExit(f"{p} changed after it was written")
            dense_files[str(shots)] = {"file": p.name, "sha256": rec["outcomes_sha256"], "accuracy": rec["accuracy"]}
            log.info("dense %d-shot: accuracy %.4f", shots, rec["accuracy"]["all"])
        # ---- every level of every seed, each persisted before the next
        claims = {}
        for s in self.seeds:
            for k, e in enumerate(self.frozen[s], start=1):
                ld = self.out / "runs" / f"seed{s}" / e["name"]
                if (ld / "result.json").exists():
                    r = read_json(ld / "result.json")
                    if sha256_file(ld / "outcomes.npz") != r["outcomes_sha256"] or r["mask_hash"] != e["mask_hash"]:
                        raise SystemExit(f"{ld}: the stored level does not verify")
                    continue
                self.reset_peak()
                t0 = time.perf_counter()
                st0 = dict(self.stats)
                rounds = self.pair_pass(0, s, e)
                score_s = time.perf_counter() - t0
                a = self.pair_arrays(0, s, e)
                h = self._save(ld / "outcomes.npz", {**self._base(), **a})
                from .screen_confirm import iut_test

                counts = counts_from_outcomes(a["dense"], a["cand"], self.cats)
                r = {"label": LABEL, "seed": s, "position": k, "level": float(e["level"]), "name": e["name"],
                     "mask_hash": e["mask_hash"], "zeroed": int(e["zeroed"]), "layer_sparsity": e["layer_sparsity"],
                     "share_of_all": e["share_of_all"], "counts": {c: list(v) for c, v in counts.items()},
                     **iut_test(counts, self.alpha, self.tol),
                     "batches_shrunk": int(np.count_nonzero(a["budget"] < a["first_budget"])), "dense_rescore_rounds": rounds,
                     "prune": {kk: v for kk, v in (self.last_prune or {}).items() if kk != "mask_hash"}
                              if self.current == (s, e["name"]) else None,
                     "work": {kk: self.stats[kk] - st0[kk] for kk in self.stats}, "seconds": score_s,
                     "peak_bytes": self.peak(), "outcomes_sha256": h, "meta": _meta()}
                atomic_write_json(ld / "result.json", r)
                log.info("seed %d %s: pass=%s, worst upper %.2f points, %.0f s", s, e["name"], r["pass"],
                         100 * max(r["upper"].values()), score_s)
            claims[str(s)] = self._claim(s)
            if self.s3_shots and claims[str(s)]["position"]:
                self._s3(s, claims[str(s)])
        rec = {"label": LABEL, **self.record, "items": items, "dense": dense_files, "seeds": self.seeds,
               "levels": {str(s): [e["name"] for e in self.frozen[s]] for s in self.seeds}, "claims": claims,
               "alpha": self.alpha, "tolerance": self.tol, "order_seed": self.order_seed, "batch": self.batch,
               "max_batch_tokens": self.mbt, "s3_shots": self.s3_shots, "work": self.stats,
               "invocation_seconds": time.time() - t_start, "meta": _meta()}
        inv.update({"finished": time.time(), "work": self.stats})
        with open(self.out / "invocations.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "finished", **inv}) + "\n")
        rec["invocations"] = [json.loads(x) for x in (self.out / "invocations.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        atomic_write_json(self.out / "confirm.json", rec)
        self.cache.close()
        return rec

    def _claim(self, s: int) -> dict:
        """The run's primary claim: paper A's fixed sequence (``screen_confirm.fixed_sequence``) over the 12 levels."""
        from .screen_confirm import fixed_sequence

        res = [read_json(self.out / "runs" / f"seed{s}" / e["name"] / "result.json") for e in self.frozen[s]]
        fs = fixed_sequence([{"id": r["name"], "params_removed": r["zeroed"],
                              "counts": {c: tuple(r["counts"][c]) for c in CATS}} for r in res], self.alpha, self.tol)
        k = next((i for i, r in enumerate(res, start=1) if r["name"] == fs["claim"]), 0)
        cr = res[k - 1] if k else None
        claim = {"label": LABEL, "seed": s, "position": k, "claim": fs["claim"], "claim_level": cr["level"] if cr else 0.0,
                 "zeroed": cr["zeroed"] if cr else 0, "share_of_all": cr["share_of_all"] if cr else 0.0,
                 "layer_sparsity": cr["layer_sparsity"] if cr else 0.0, "mask_hash": cr["mask_hash"] if cr else None,
                 "tested": [t["id"] for t in fs["tested"]], "first_failure": fs["tested"][-1]["id"]
                 if fs["tested"] and not fs["tested"][-1]["pass"] else None,
                 "rule": f"fixed sequence, CP union bound, per-category IUT, {100 * self.tol:g} points, alpha {self.alpha:g}"}
        p = self.out / "runs" / f"seed{s}" / "claim.json"
        if p.exists():
            old = read_json(p)
            if (old["position"], old["claim"]) != (claim["position"], claim["claim"]):
                raise SystemExit(f"seed {s}: the claim from the stored levels differs from the recorded claim")
            return old
        atomic_write_json(p, {**claim, "meta": _meta()})
        log.info("seed %d: claim %s (position %d)", s, claim["claim"], k)
        return claim

    def _s3(self, s: int, claim: dict):
        shots = int(self.s3_shots)
        e = self.frozen[s][claim["position"] - 1]
        p = self.out / "runs" / f"seed{s}" / f"s3_{shots}shot.npz"
        jp = p.with_suffix(".json")
        if jp.exists():
            if sha256_file(p) != read_json(jp)["outcomes_sha256"]:
                raise SystemExit(f"{p} changed after it was written")
            return
        t0 = time.perf_counter()
        rounds = self.pair_pass(shots, s, e)
        a = self.pair_arrays(shots, s, e)
        h = self._save(p, {**self._base(), **a})
        atomic_write_json(jp, {"label": LABEL, "seed": s, "shots": shots, "claim": e["name"], "mask_hash": e["mask_hash"],
                               "accuracy_dense": float(a["dense"].mean()), "accuracy_claim": float(a["cand"].mean()),
                               "batches_shrunk": int(np.count_nonzero(a["budget"] < a["first_budget"])),
                               "dense_rescore_rounds": rounds, "seconds": time.perf_counter() - t0,
                               "outcomes_sha256": h, "meta": _meta()})
        log.info("seed %d: S3 %d-shot at %s: dense %.4f, claim %.4f", s, shots, e["name"], a["dense"].mean(), a["cand"].mean())


# ============================================================================ checks before any row is read
def preflight(cfg: dict, key: str) -> dict:
    """The refusals of the confirmation step that need no model: a clean tree, the registered plan (committed,
    unchanged, every registration hash), and the freeze list (its registered SHA-256 and the same registrations)."""
    C = _C(cfg)
    if _git("status", "--porcelain") != "":
        raise SystemExit("the working tree is not clean (or git is unavailable): commit first")
    plan = s2.require_registered_plan(cfg)
    fl_p = s2.out_dir(cfg) / "freeze_list.json"
    if not fl_p.exists():
        raise SystemExit(f"{fl_p} does not exist: freeze first")
    h = sha256_file(fl_p)
    if h != C["freeze_list_sha256"]:
        raise SystemExit(f"the freeze list hashes to {h[:16]}, not the registered {C['freeze_list_sha256'][:16]}: stop")
    fl = read_json(fl_p)
    if fl["plan"]["registrations"] != plan["registrations"] or key not in fl["models"]:
        raise SystemExit("the freeze list does not record the current registrations: stop")
    if fl["models"][key]["registration_sha256"] != plan["registrations"][key]:
        raise SystemExit(f"{key}: the freeze list's registration hash differs from the model's registration")
    return {"plan": plan, "freeze_list_sha256": h, "freeze_list": fl}


def frozen_levels(fl: dict, key: str, seeds, levels) -> dict[int, list[dict]]:
    want = [float(x) for x in levels]
    out = {}
    for s in seeds:
        seq = fl["models"][key]["seeds"][str(int(s))]
        sel = [e for e in seq if any(abs(e["level"] - x) < 1e-12 for x in want)]
        if [e["level"] for e in sel] != sorted(want) or len(sel) != len(want):
            raise SystemExit(f"{key} seed {s}: the freeze list does not hold the requested levels")
        out[int(s)] = sel
    return out


def sealed_loader(rc: dict):
    """The sealed confirmation rows, checked against the registration (called only after the first mask check)."""
    reg_p = s2.registration_path(rc)
    reg = read_json(reg_p)

    def load() -> list[dict]:
        p = Path(reg["files"]["confirmation_rows"]["path"])
        if sha256_file(p) != reg["files"]["confirmation_rows"]["sha256"]:
            raise SystemExit("the sealed confirmation file changed after sealing")
        rows = _read_jsonl(p)
        if set_sha(r["qid"] for r in rows) != reg["sets"]["confirmation"]["sha256"] or len(rows) != reg["sets"]["confirmation"]["n"]:
            raise SystemExit("the sealed rows do not match the registration")
        return rows

    return load


def feasibility_loader(cfg: dict):
    """The dry run's items: the feasibility evaluation set of Qwen3-8B (screening pool only), hash-checked."""
    D = cfg["study2"]["dryrun"]
    fdir = resolve_path(cfg, D["feasibility_dir"])

    def load() -> list[dict]:
        es = read_json(fdir / "eval" / "eval_set.json")
        if es.get("kind") != "screening_pool" or sha256_file(fdir / "eval" / "items.jsonl") != es["items_file_sha256"]:
            raise SystemExit("the feasibility evaluation set does not verify")
        rows = _read_jsonl(fdir / "eval" / "items.jsonl")
        if set_sha(r["qid"] for r in rows) != es["qid_sha256"]:
            raise SystemExit("the feasibility evaluation set's ids do not verify")
        return rows

    return load


# ============================================================================ the GPU wiring
def make_restore(model, units, snapshot, live):
    from .pruning.reload import fingerprint, restore_dense

    fp0 = fingerprint(units)

    def restore() -> dict:
        r = restore_dense(model, units, snapshot)
        if fingerprint(units) != fp0:
            raise SystemExit("the restored dense weights differ from the loaded ones: stop")
        live.reset()
        return r

    return restore


def make_prune(model, units, live, pool, seed_windows: dict, cfg: dict, batch_size: int, total_params: int):
    """Wanda as frozen: cached block inputs, masks on the CPU, from the live (restored) dense weights."""
    import torch

    from .pruning.masks import PruneState
    from .pruning.wanda import sequential_wanda

    def prune(seed: int, level: float) -> dict:
        st = PruneState(units, "unstructured", mask_device="cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        sequential_wanda(model, st, live, pool[seed_windows[int(seed)]], float(level), cfg, batch_size=batch_size,
                         cache_inputs=True, offload_masks=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        h = uf.mask_hash(st.masks)
        stats = uf.mask_stats(st, units, float(level), total_params)
        if not stats["per_row_exact"] or stats["masked_weights_not_zero"]:
            raise SystemExit(f"seed {seed} level {level}: the mask is not the requested per-row sparsity or is not applied")
        del st
        gc.collect()
        return {"mask_hash": h, "seconds": sec, "zeroed": stats["zeroed"], "share_of_all": stats["share_of_all"]}

    return prune


def _run_gpu(cfg: dict, key: str, out: Path, seeds, levels, loader, pre: dict, kind: str) -> dict:
    import torch

    from .data.prepare import PreparedData
    from .model import build_units, load_model, load_tokenizer, tokenizer_id
    from .pool_signals import LogprobScorer
    from .pruning.masks import LiveDenseStore
    from .study2_groundwork import _nvidia_compute_apps

    C = _C(cfg)
    S = cfg["study2"]
    rc = s2.model_rc(cfg, key)
    adm_p = s2.registration_path(rc).parent / "admissibility.json"
    if not adm_p.exists() or not read_json(adm_p)["admissible"]:
        raise SystemExit(f"{key} has not passed the admissibility test")
    fl = pre["freeze_list"]
    frozen = frozen_levels(fl, key, seeds, levels)
    M = s2._M(rc)
    files = uf.verify_model_files(M)
    if files["files"] != fl["models"][key]["weights"]:
        raise SystemExit(f"{key}: the weight files differ from the freeze list")
    snap = uf.snapshot_dir(M)
    pool, seed_win, cal_rec, cal_sha = s2.load_calibration(cfg, key)
    if cal_sha != fl["models"][key]["calibration_sha256"]:
        raise SystemExit(f"{key}: the calibration record differs from the freeze list")
    busy = [ln for ln in _nvidia_compute_apps() if "python" in ln.lower() and not ln.startswith(f"{os.getpid()},")]
    if busy:
        raise SystemExit(f"another python process is on the GPU: {busy}")
    data = PreparedData(data_dir(rc), tokenizer_id(rc))
    tok = load_tokenizer(rc)
    model = load_model(rc)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    units = build_units(model, "unstructured", cfg["pruning"]["eligible"])
    total = int(sum(p.numel() for p in model.parameters()))
    live = LiveDenseStore(units)
    restore = make_restore(model, units, snap, live)
    prune = make_prune(model, units, live, pool, seed_win, cfg, int(S["calibration"]["batch_size"]), total)
    t = cfg["testing"]
    mbt, max_len = int(t.get("max_batch_tokens", 32768)), int(rc["model"].get("max_seq_len", 2048))
    shots3 = int(C["s3_shots"])
    sc = {k: LogprobScorer(model, tok, data.mmlu_fewshot, k, max_len, mbt) for k in (int(t.get("shots", 0)), shots3)}
    scorers = {k: (lambda rows, b, _s=v: _s.score(rows, b)) for k, v in sc.items()}
    dev = next(model.parameters()).device
    eng = Engine(out, frozen, seeds, loader, prune, restore, scorers, mbt, float(C["alpha"]), float(C["tolerance"]),
                 int(C["order_seed"]), int(C["batch"]), shots3,
                 record={"kind": kind, "model": key, "pin": rc["model"], "weights_verified": True,
                         "plan": pre["plan"], "freeze_list_sha256": pre["freeze_list_sha256"],
                         "calibration_sha256": cal_sha, "parameters": total, "arm_a": ARM_A},
                 peak=lambda: int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
                 reset_peak=lambda: torch.cuda.reset_peak_memory_stats(dev) if dev.type == "cuda" else None)
    return eng.run()


def confirm(cfg: dict, key: str) -> Path:
    S = cfg["study2"]
    pre = preflight(cfg, key)
    rc = s2.model_rc(cfg, key)
    out = confirm_root(cfg) / key
    _run_gpu(cfg, key, out, S["seeds"], S["levels"], sealed_loader(rc), pre, "confirmation (sealed set)")
    return out / "confirm.json"


# ============================================================================ the dry run (known data)
def dryrun(cfg: dict) -> Path:
    D = cfg["study2"]["dryrun"]
    key = D["model"]
    pre = preflight(cfg, key)
    out = dryrun_root(cfg) / key
    _run_gpu(cfg, key, out, [int(D["seed"])], D["levels"], feasibility_loader(cfg), pre,
             "DRY RUN on the feasibility evaluation set (screening pool; no sealed item)")
    chk = dryrun_check(cfg)
    analyze_model(cfg, key, out, [int(D["seed"])], D["levels"], out / "analysis.json")
    if not chk["all_equal"] or not chk["claim_ok"]:
        raise SystemExit(f"the dry run does not reproduce the feasibility run: {dryrun_root(cfg) / 'check.json'}")
    return dryrun_root(cfg) / "check.json"


def dryrun_check(cfg: dict) -> dict:
    """Every per-item result of the dry run against the feasibility run's stored records."""
    import sqlite3

    D = cfg["study2"]["dryrun"]
    key, seed = D["model"], int(D["seed"])
    out = dryrun_root(cfg) / key
    fdir = resolve_path(cfg, D["feasibility_dir"])
    es = read_json(fdir / "eval" / "eval_set.json")
    set16 = es["qid_sha256"][:16]
    rows = _read_jsonl(fdir / "eval" / "items.jsonl")
    batches = make_batches(rows, int(_C(cfg)["order_seed"]), int(_C(cfg)["batch"]))
    con = sqlite3.connect(f"file:{(fdir / 'eval' / 'scores.sqlite').as_posix()}?mode=ro", uri=True)

    def fget(k):
        r = con.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    from .utils.cache import KVCache

    mine = KVCache(out / "scores.sqlite")
    res = {"label": "dry run check", "items": len(rows), "batches": len(batches), "dense": {}, "levels": {}}
    # ---- dense: batch budgets, per-item correctness, predicted letters, letter log-probabilities
    mism = {"budget": 0, "correct": 0, "pred": 0, "logp": 0, "missing": 0}
    for c, i, br in batches:
        f = fget(f"dense|{set16}|{c}|{i}|{len(br)}")
        first = mine.get(f"d0|{c}|{i}|{len(br)}|first")
        m = mine.get(f"d0|{c}|{i}|{len(br)}|b{first['budget']}") if first else None
        if f is None or m is None:
            mism["missing"] += 1
            continue
        mism["budget"] += int(int(f["budget"]) != int(m["budget"]))
        for r in br:
            a, b = f["items"][r["qid"]], m["items"][r["qid"]]
            mism["correct"] += int(bool(a["correct"]) != bool(b["correct"]))
            mism["pred"] += int(int(a["pred"]) != int(b["pred"]))
            mism["logp"] += int([float(x) for x in a["logp"]] != [float(x) for x in b["logp"]])
    with np.load(fdir / "dense.npz", allow_pickle=False) as z:
        fd = dict(zip(z["qids"].tolist(), z["dense"].tolist()))
    with np.load(out / "dense0.npz", allow_pickle=False) as z:
        md = dict(zip(z["qids"].tolist(), z["correct"].tolist()))
    mism["dense_npz"] = int(sum(1 for q in fd if fd[q] != md.get(q))) + int(set(fd) != set(md))
    res["dense"] = mism
    all_equal = all(v == 0 for v in mism.values())
    # ---- every level: batch budgets and both sides' correctness, against the cache and the outcome files
    fl = read_json(s2.out_dir(cfg) / "freeze_list.json")
    for e in frozen_levels(fl, key, [seed], D["levels"])[seed]:
        lm = {"budget": 0, "dense": 0, "cand": 0, "missing": 0, "npz_dense": 0, "npz_cand": 0}
        for c, i, br in batches:
            f = fget(f"ckpt|{e['mask_hash']}|{set16}|{c}|{i}|{len(br)}")
            p = mine.get(f"p0|s{seed}|{e['name']}|{e['mask_hash'][:16]}|{c}|{i}|{len(br)}")
            if f is None or p is None:
                lm["missing"] += 1
                continue
            d = mine.get(f"d0|{c}|{i}|{len(br)}|b{p['budget']}")
            lm["budget"] += int(int(f["budget"]) != int(p["budget"]))
            for r in br:
                q = r["qid"]
                lm["dense"] += int(bool(f["d"][q]) != bool(d["items"][q]["correct"]))
                lm["cand"] += int(bool(f["t"][q]) != bool(p["items"][q]["correct"]))
        fo = fdir / "levels" / uf.level_name(e["level"]) / "outcomes.npz"
        with np.load(fo, allow_pickle=False) as z:
            fdd, fcc = dict(zip(z["qids"].tolist(), z["dense"].tolist())), dict(zip(z["qids"].tolist(), z["cand"].tolist()))
        with np.load(out / "runs" / f"seed{seed}" / e["name"] / "outcomes.npz", allow_pickle=False) as z:
            mdd, mcc = dict(zip(z["qids"].tolist(), z["dense"].tolist())), dict(zip(z["qids"].tolist(), z["cand"].tolist()))
        lm["npz_dense"] = int(sum(1 for q in fdd if fdd[q] != mdd.get(q))) + int(set(fdd) != set(mdd))
        lm["npz_cand"] = int(sum(1 for q in fcc if fcc[q] != mcc.get(q))) + int(set(fcc) != set(mcc))
        lm["mask_hash"] = e["mask_hash"]
        lm["feasibility_mask_hash"] = read_json(fo.parent / "mask.json")["mask_hash"]
        lm["mask_equal"] = lm["mask_hash"] == lm["feasibility_mask_hash"]
        res["levels"][e["name"]] = lm
        all_equal &= all(v == 0 for k, v in lm.items() if isinstance(v, int) and not isinstance(v, bool)) and lm["mask_equal"]
    con.close()
    mine.close()
    claim = read_json(out / "runs" / f"seed{seed}" / "claim.json")
    res.update({"all_equal": bool(all_equal), "claim": claim["claim"], "claim_level": claim["claim_level"],
                "expected_claim_level": float(D["expected_claim_level"]),
                "claim_ok": abs(float(claim["claim_level"]) - float(D["expected_claim_level"])) < 1e-12,
                "meta": _meta()})
    atomic_write_json(dryrun_root(cfg) / "check.json", res)
    return res


# ============================================================================ analysis (CPU)
def _zcrit_factory(cfg: dict):
    """z*(n, tol, alpha) of the exact score test v2: the certified values recorded by groundwork P4 where they exist,
    else computed (and certified) here."""
    from . import bounds as B

    table = {}
    p = resolve_path(cfg, _C(cfg)["exact_test_record"])
    if p.exists():
        for r in read_json(p)["results"]:
            if r.get("certified") and r["certified_sup_bound"] <= r["alpha"]:
                table[(int(r["n"]), round(float(r["tol"]), 6), round(float(r["alpha"]), 6))] = float(r["z"])
    computed = {}

    def zcrit(n, tol, alpha):
        k = (int(n), round(float(tol), 6), round(float(alpha), 6))
        if k in table:
            return table[k]
        if k not in computed:
            r = B.exact_score_critical_v2(int(n), float(tol), float(alpha))
            if not r["certified"]:
                raise RuntimeError(f"z* for n={n} is not certified")
            computed[k] = float(r["z"])
        return computed[k]

    zcrit.table, zcrit.computed = table, computed
    return zcrit


def _load_npz(p: Path, sha: str) -> dict:
    if sha256_file(p) != sha:
        raise SystemExit(f"{p} changed after it was written")
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _acc(correct: np.ndarray, cats: np.ndarray, sources: np.ndarray) -> dict:
    cf = np.char.startswith(sources.astype(str), "mmlu-cf")
    out = {c: float(correct[cats == c].mean()) for c in CATS}
    out.update({"all": float(correct.mean()), "mmlu": float(correct[~cf].mean()) if (~cf).any() else None,
                "mmlu_cf": float(correct[cf].mean()) if cf.any() else None, "n_mmlu": int((~cf).sum()), "n_mmlu_cf": int(cf.sum())})
    return out


def analyze_model(cfg: dict, key: str, cdir: Path, seeds, levels, out_path: Path | None = None) -> dict:
    """One model's runs from their stored files: the primary claim (re-derived; must equal ``claim.json``), every level's
    description, S1-S7."""
    C = _C(cfg)
    alpha, tol, tol2 = float(C["alpha"]), float(C["tolerance"]), float(C["s2_tolerance"])
    zcrit = _zcrit_factory(cfg)
    conf = read_json(cdir / "confirm.json")
    d0 = _load_npz(cdir / "dense0.npz", read_json(cdir / "dense0.json")["outcomes_sha256"])
    cats, qids, answer = d0["category"], d0["qids"], d0["answer"]
    fz_dir = s2.out_dir(cfg) / key / "freeze"
    dense_ppl = read_json(fz_dir / "model.json")["dense_ppl"]["value"]
    s3_shots = int(C["s3_shots"])
    d5p = cdir / f"dense{s3_shots}.npz"
    d5 = _load_npz(d5p, read_json(cdir / f"dense{s3_shots}.json")["outcomes_sha256"]) if d5p.exists() else None
    draws = s6_draws(qids, cats, C["s6"]["fractions"], int(C["s6"]["draws"]), int(C["s6"]["seed"]))
    res = {"label": LABEL, "model": key, "items": conf["items"], "dense": {"0-shot": _acc(d0["correct"], cats, d0["source"])},
           "dense_ppl": dense_ppl, "runs": {}}
    if d5 is not None:
        res["dense"][f"{s3_shots}-shot"] = _acc(d5["correct"], cats, d5["source"])
    names = [s2.level_name(float(x)) for x in sorted(float(v) for v in levels)]
    for s in seeds:
        s = int(s)
        rd = cdir / "runs" / f"seed{s}"
        L, A = [], []
        for nm in names:
            r = read_json(rd / nm / "result.json")
            a = _load_npz(rd / nm / "outcomes.npz", r["outcomes_sha256"])
            if not np.array_equal(a["qids"], qids):
                raise SystemExit(f"{rd / nm}: item order differs")
            L.append(r)
            A.append(a)
        lv = [{"name": r["name"], "level": r["level"], "zeroed": r["zeroed"],
               "counts": counts_from_outcomes(a["dense"], a["cand"], cats)} for r, a in zip(L, A)]
        prim = sequence(lv, cp_test(alpha, tol))
        claim = read_json(rd / "claim.json")
        if (prim["position"], prim["claim"]) != (claim["position"], claim["claim"]):
            raise SystemExit(f"{key} seed {s}: the stored outcomes do not reproduce the recorded claim")
        by = {r["name"]: r for r in L}
        cl = by.get(prim["claim"])
        run = {"claim": prim["claim"], "position": prim["position"], "claim_level": prim["claim_level"],
               "share_of_all": cl["share_of_all"] if cl else 0.0, "zeroed": cl["zeroed"] if cl else 0,
               "layer_sparsity": cl["layer_sparsity"] if cl else 0.0, "first_failure": prim["first_failure"],
               "tested": [t["name"] for t in prim["tested"]], "source": str(rd / "claim.json")}
        # ---- description of every level (scored for description; simultaneous Bonferroni bounds)
        from .screen_confirm import iut_test

        desc = []
        for r, a, e in zip(L, A, lv):
            it = iut_test(e["counts"], alpha, tol)
            desc.append({"name": r["name"], "level": r["level"], "share_of_all": r["share_of_all"], "pass": it["pass"],
                         "tested": r["name"] in run["tested"], "estimate": it["estimate"], "upper": it["upper"],
                         "upper_bonferroni_descriptive": it["upper_bonferroni_descriptive"],
                         "counts": {c: list(v) for c, v in e["counts"].items()},
                         "S5": {c: {"lost": int(v[1]), "gained": int(v[2]), "disagreement": (v[1] + v[2]) / v[0]}
                                for c, v in e["counts"].items()},
                         "accuracy_dense": _acc(a["dense"], cats, a["source"]), "accuracy_pruned": _acc(a["cand"], cats, a["source"]),
                         "batches_shrunk": r["batches_shrunk"], "source": str(rd / r["name"] / "result.json")})
        run["levels"] = desc
        # ---- S1 (exact score v2), S2 (2-point limit)
        s1 = sequence(lv, exact_test(alpha, tol, zcrit))
        s2r = sequence(lv, cp_test(alpha, tol2))
        run["S1"] = {"label": "secondary bound; method development", "claim": s1["claim"], "position": s1["position"],
                     "claim_level": s1["claim_level"], "share_of_all": by[s1["claim"]]["share_of_all"] if s1["claim"] else 0.0,
                     "tested": [{"name": t["name"], "pass": t["pass"], "z": t["z"], "z_crit": t["z_crit"]} for t in s1["tested"]]}
        run["S2"] = {"tolerance": tol2, "claim": s2r["claim"], "position": s2r["position"], "claim_level": s2r["claim_level"],
                     "share_of_all": by[s2r["claim"]]["share_of_all"] if s2r["claim"] else 0.0}
        # ---- S3 (5-shot at the claim)
        s3p = rd / f"s3_{s3_shots}shot.npz"
        if prim["claim"] and s3p.exists():
            j = read_json(s3p.with_suffix(".json"))
            a3 = _load_npz(s3p, j["outcomes_sha256"])
            run["S3"] = {"shots": s3_shots, "claim": j["claim"], "dense": _acc(a3["dense"], cats, a3["source"]),
                         "claim_accuracy": _acc(a3["cand"], cats, a3["source"]),
                         "dense_equals_dense_record": bool(d5 is not None and np.array_equal(a3["dense"], d5["correct"])),
                         "batches_shrunk": j["batches_shrunk"], "source": str(s3p.with_suffix(".json"))}
        else:
            run["S3"] = {"shots": s3_shots, "claim": None, "note": "no level claimed" if not prim["claim"] else "not scored"}
        # ---- S4 (C4 perplexity relative to dense, from the freeze)
        def ppl(nm):
            if nm is None:
                return None
            f = read_json(fz_dir / "levels" / f"seed{s}_{nm}.json")
            return {"level": nm, "ppl": f["ppl"]["value"], "ratio": f["ppl"]["value"] / dense_ppl,
                    "source": str(fz_dir / "levels" / f"seed{s}_{nm}.json")}
        run["S4"] = {"at_claim": ppl(prim["claim"]), "at_first_failure": ppl(prim["first_failure"]),
                     "every_level": {nm: ppl(nm)["ratio"] for nm in names}}
        # ---- S6 (claims on subsamples)
        s6 = {}
        for f, lst in draws.items():
            vals, poss = [], []
            for idx in lst:
                sub = [{**e, "counts": counts_from_outcomes(a["dense"], a["cand"], cats, idx)} for e, a in zip(lv, A)]
                q = sequence(sub, cp_test(alpha, tol))
                poss.append(q["position"])
                vals.append(by[q["claim"]]["share_of_all"] if q["claim"] else 0.0)
            v = np.array(vals)
            s6[f] = {"draws": len(lst), "per_category_n": {c: int(np.floor(float(f) * int((cats == c).sum()))) for c in CATS},
                     "median_share": float(np.median(v)), "q25_share": float(np.percentile(v, 25)),
                     "q75_share": float(np.percentile(v, 75)), "positions": poss}
        run["S6"] = s6
        # ---- S7 (letter-preference decomposition at every level)
        run["S7"] = {}
        for r, a in zip(L, A):
            run["S7"][r["name"]] = {c: s7_category(a["dense_logp"][cats == c], answer[cats == c], a["dense"][cats == c],
                                                   a["cand"][cats == c], a["cand_pred"][cats == c]) for c in CATS}
        res["runs"][str(s)] = run
    res["zcrit"] = {"recorded": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in zcrit.table.items()},
                    "computed": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in zcrit.computed.items()}}
    res["meta"] = _meta()
    if out_path is not None:
        atomic_write_json(out_path, res)
    return res


def hypotheses(models: dict, seeds) -> dict:
    """H1-H3 against the registered criteria (plan section 7); H4 not evaluated (arm A not run)."""
    def lv(key):
        m = models.get(key)
        if not m or any(str(s) not in m["runs"] for s in seeds):
            return None
        return [float(m["runs"][str(s)]["claim_level"]) for s in seeds]

    l4, l8, l14, lg = lv("qwen3-4b"), lv("qwen3-8b"), lv("qwen3-14b"), lv("granite-3.3-8b")
    out = {}
    if None in (l4, l8, l14):
        out["H1"] = {"result": "incomplete"}
    else:
        per = [{"seed": int(s), "4b": a, "8b": b, "14b": c, "holds": bool(a <= b <= c and c > a)}
               for s, a, b, c in zip(seeds, l4, l8, l14)]
        out["H1"] = {"criterion": "in every seed: level(4B) <= level(8B) <= level(14B) and level(14B) > level(4B)",
                     "per_seed": per, "supported": s2.h1_support(l4, l8, l14)}
    out["H2"] = ({"result": "incomplete"} if l8 is None else
                 {"criterion": "Qwen3-8B claims at least the 20 % level in every seed (a replication check of a result "
                               "already seen on its screening pool)", "levels": l8,
                  "supported": all(x >= 0.20 - 1e-12 for x in l8)})
    out["H3"] = ({"result": "incomplete"} if lg is None else
                 {"criterion": "Granite-3.3-8B-Instruct claims at least the 15 % level in every seed", "levels": lg,
                  "supported": all(x >= 0.15 - 1e-12 for x in lg)})
    out["H4"] = {"result": "not evaluated", "reason": ARM_A["decision"]}
    return out


def analyze(cfg: dict) -> Path:
    S = cfg["study2"]
    root = confirm_root(cfg)
    models = {}
    for key in s2.model_keys(cfg):
        if (root / key / "confirm.json").exists():
            models[key] = analyze_model(cfg, key, root / key, S["seeds"], S["levels"], root / key / "analysis.json")
    res = {"label": LABEL, "arm_a": ARM_A, "models": models, "hypotheses": hypotheses(models, S["seeds"]),
           "freeze_list_sha256": _C(cfg)["freeze_list_sha256"], "meta": _meta()}
    atomic_write_json(root / "analysis.json", res)
    atomic_write_text(root / "analysis.md", render(res, S["seeds"]))
    return root / "analysis.md"


def render(R: dict, seeds) -> str:
    pc = lambda v: "n/a" if v is None else f"{100 * v:.2f} %"  # noqa: E731
    pt = lambda v: "n/a" if v is None else f"{100 * v:+.2f}"  # noqa: E731
    L = ["# Study 2: confirmation analysis", "", f"Arm A: {R['arm_a']['status']}; H4: {R['arm_a']['H4']}.", "",
         "| model | seed | claim | layer sparsity | share of all parameters | S1 (exact v2) | S2 (2 points) |", "|---|---|---|---|---|---|---|"]
    for key, m in R["models"].items():
        for s in seeds:
            r = m["runs"].get(str(s))
            if r:
                L.append(f"| {key} | {s} | {r['claim'] or 'none'} | {pc(r['layer_sparsity'])} | {pc(r['share_of_all'])} | "
                         f"{r['S1']['claim'] or 'none'} | {r['S2']['claim'] or 'none'} |")
    L += ["", "## Hypotheses", ""]
    for h, v in R["hypotheses"].items():
        L.append(f"* **{h}**: " + (f"supported: {v['supported']}" if "supported" in v else v.get("result", "")) +
                 (f" ({v['criterion']})" if "criterion" in v else ""))
    for key, m in R["models"].items():
        L += ["", f"## {key}", "", f"Dense 0-shot accuracy {pc(m['dense']['0-shot']['all'])}"
              + (f"; 5-shot {pc(m['dense'].get('5-shot', {}).get('all'))}" if "5-shot" in m["dense"] else "") + "."]
        for s in seeds:
            r = m["runs"].get(str(s))
            if not r:
                continue
            L += ["", f"### seed {s}: claim {r['claim'] or 'none'}", "",
                  "| level | tested | pass | " + " | ".join(f"{c}: est / UB / Bonf. UB" for c in CATS) + " |",
                  "|---|---|---|" + "---|" * len(CATS)]
            for x in r["levels"]:
                L.append(f"| {x['name']} | {x['tested']} | {x['pass']} | " + " | ".join(
                    f"{pt(x['estimate'][c])} / {pt(x['upper'][c])} / {pt(x['upper_bonferroni_descriptive'][c])}" for c in CATS) + " |")
    return "\n".join(L) + "\n"
