"""2:4 ladder follow-up, a generation check on Qwen3-8B: EXPLORATORY (docs/nm_generation_plan.md). Nothing here is
certified, and no speed is measured.

Question: Order D (deepest block first, docs/nm_ladder_report.md) kept every MMLU category within 2 points up to the
30 % level but raised C4 perplexity by 26 %. Does it also hurt answers the model has to write?

* Items: the repository's prepared FreebaseQA file (``fqa_final.jsonl``, the FreebaseQA eval split), split once with a
  fixed seed into DEV (2,000 items, scored here) and HELD (the rest, never scored by this experiment; its id list is
  hashed and recorded for a later certified study).
* Scorer: the repository's FreebaseQA scorer (``eval/freebaseqa.py``) unchanged: 5 exemplars, greedy generation of at
  most 24 tokens, exact match after normalisation. Each pruned model is paired with the dense model on the same card,
  in identical batches (a batch-size change after an out-of-memory error stops the run).
* Models (calibration seed 0, then Order D at the 30 % level for seeds 1 and 2): Order D at 10, 20, 30 and 40 %;
  Order S at 10, 20 and 30 % (the 2:4 masks of the nm-ladder's frozen orders; each mask's hash must equal the ladder's
  where the ladder made it); uniform unstructured Wanda at Study 2's 5, 10, 15 and 20 % (hash = the frozen hash).
* Also recorded: WikiText-2 test perplexity and C4 perplexity for every model; 5-shot MMLU on the 9,927 feasibility
  items for Order D at the 30 % level (paired with dense 5-shot on the same card).

``capprune nm-generation <phase>``:
* ``split``                         (CPU) DEV and HELD, their hashes, and every earlier FreebaseQA score found under the
  runs root (``sealed/`` folders are never entered): ``split/split.json`` and ``docs/nm_generation_split.json``.
* ``run --phase check --cards 0,1`` (GPU) per card: dense FreebaseQA twice (the answers must be identical), WikiText-2
  and C4 perplexity, and one mask regenerated against its recorded hash. No pruned model is scored.
* ``run --phase main --cards 0,1``  (GPU) refuses unless the plan and the split file are committed unchanged. Each
  worker first scores dense FreebaseQA once more (it must equal the check), then its fixed task list.
* ``analyze``                       (CPU) the table, the reading and, if it does not hold, the joint reach.
* ``worker``                        (internal) one card's worker, driven over stdin and stdout by ``run``.

Every evaluation is written when it finishes, keyed by its id; a restart continues. While ``<out_dir>/STOP`` exists no
new task is handed out. One process per card, pinned; a model never spans both cards; every record carries its card.
A worker whose task list is done exits, so its card stops counting against the budget.
"""
from __future__ import annotations

import gc
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import nm_ladder as nl
from . import study2 as s2
from . import unstructured_feasibility as uf
from .config import data_dir, load_config, resolve_path
from .confirmatory import CATS, _git, _read_jsonl, set_sha
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("nm_generation")
LABEL = ("EXPLORATORY (Qwen3-8B; FreebaseQA DEV: 2,000 items of the repository's FreebaseQA eval file; nothing here is "
         "certified; no speed measured)")
REPO = Path(__file__).resolve().parents[1]
PROTO = "@@NG@@ "
PHASES = ("check", "main")


def _G(cfg: dict) -> dict:
    return cfg["nm_generation"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _G(cfg)["out_dir"])


_CODE_FILES = ("capprune/nm_generation.py", "capprune/nm_ladder.py", "capprune/eval/freebaseqa.py",
               "capprune/eval/perplexity.py", "capprune/eval/mmlu.py", "capprune/pool_signals.py",
               "capprune/pruning/wanda.py", "capprune/pruning/masks.py", "capprune/study2.py")
_PROCESS_GIT: dict = {}


def process_git() -> dict:
    """The commit, tree state and code-file hashes at this process's start (what it runs)."""
    if not _PROCESS_GIT:
        _PROCESS_GIT.update({"commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
                             "code_sha256": {f: sha256_file(REPO / f)[:16] for f in _CODE_FILES if (REPO / f).exists()},
                             "at": time.time()})
    return dict(_PROCESS_GIT)


def _meta() -> dict:
    import torch

    gpu = None
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        try:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                gpu = torch.cuda.get_device_name(0)
        except (AssertionError, RuntimeError):
            gpu = None
    pg = process_git()
    return {"commit": pg["commit"], "clean_tree": pg["clean_tree"], "code_sha256": pg["code_sha256"],
            "tree_now": {"commit": _git("rev-parse", "HEAD"), "clean": _git("status", "--porcelain") == ""},
            "gpu": gpu, "torch": torch.__version__, "written_at": time.time()}


# ============================================================================ pure rules (CPU-tested)
def split_ids(qids: list[str], seed: int, dev_size: int) -> tuple[list[str], list[str]]:
    """DEV and HELD, each sorted: the ids sorted, permuted with ``default_rng([seed, 7919])``; DEV = the first
    ``dev_size`` of the permutation, HELD = the rest."""
    q = sorted(qids)
    if len(set(q)) != len(q):
        raise ValueError("duplicate item ids")
    if not 0 < int(dev_size) < len(q):
        raise ValueError(f"dev_size {dev_size} must lie strictly between 0 and {len(q)}")
    perm = np.random.default_rng([int(seed), 7_919]).permutation(len(q))
    return sorted(q[i] for i in perm[: int(dev_size)]), sorted(q[i] for i in perm[int(dev_size):])


def dev_rows(rows: list[dict], dev: list[str]) -> list[dict]:
    """The DEV rows only, sorted by id; every DEV id must be present once."""
    want = set(dev)
    out = sorted((r for r in rows if r["qid"] in want), key=lambda r: r["qid"])
    if [r["qid"] for r in out] != sorted(want):
        raise SystemExit("the FreebaseQA file does not hold every DEV item exactly once")
    return out


def se_points(n: int, discordance: float, loss: float = 0.0) -> float:
    """Standard error (points) of a paired accuracy difference over ``n`` items: sqrt((q - d^2) / n), with q the share
    of items whose correctness differs and d the difference."""
    return 100.0 * math.sqrt(max(float(discordance) - float(loss) ** 2, 0.0) / int(n))


def paired(dense: dict[str, bool], cand: dict[str, bool]) -> dict:
    """Items lost (dense right, pruned wrong) and gained, the loss in points (positive = lost) and its standard error."""
    if set(dense) != set(cand):
        raise ValueError("the two sides do not hold the same items")
    n = len(dense)
    lost = sum(1 for k in dense if dense[k] and not cand[k])
    gained = sum(1 for k in dense if cand[k] and not dense[k])
    d, q = (lost - gained) / n, (lost + gained) / n
    return {"n": n, "dense_correct": int(sum(bool(v) for v in dense.values())), "correct": int(sum(bool(v) for v in cand.values())),
            "lost": lost, "gained": gained, "loss_points": 100.0 * d, "discordance": q, "se_points": se_points(n, q, d)}


def reading(loss_by_seed: dict[int, float | None], limit_points: float, seeds_needed: int, first_seed: int = 0) -> str | None:
    """HOLDS: the loss is at most ``limit_points`` in ``first_seed`` and in at least ``seeds_needed`` seeds; DOES NOT
    HOLD otherwise; None while a seed is missing."""
    if any(v is None for v in loss_by_seed.values()) or first_seed not in loss_by_seed:
        return None
    ok = {s: float(v) <= float(limit_points) + 1e-9 for s, v in loss_by_seed.items()}
    return "HOLDS" if ok[first_seed] and sum(ok.values()) >= int(seeds_needed) else "DOES NOT HOLD"


def joint_reach(levels: list[float], fqa_loss: list[float | None], mmlu_worst: list[float | None],
                limit_points: float) -> float:
    """The highest level (ascending ``levels``) with the FreebaseQA loss and every MMLU category's loss (points) within
    ``limit_points`` at it and at every lower level; 0.0 when the first level already fails or is missing."""
    r = 0.0
    for x, f, m in zip(levels, fqa_loss, mmlu_worst):
        if f is None or m is None or float(f) > limit_points + 1e-9 or float(m) > limit_points + 1e-9:
            break
        r = float(x)
    return r


def next_task(tasks: list[str], done: set[str]) -> str | None:
    """A card's next task: the first of its fixed list not yet done."""
    for t in tasks:
        if t not in done:
            return t
    return None


# ============================================================================ records and refusals
def split_record(cfg: dict) -> dict:
    p = out_dir(cfg) / "split" / "split.json"
    if not p.exists():
        raise SystemExit("run `nm-generation split` first")
    return read_json(p)


def plan_record(cfg: dict) -> dict:
    """The plan and the split file must be committed and unchanged; the split file must equal the run's record."""
    out = {}
    for key in ("plan_file", "split_file"):
        pf = resolve_path(cfg, _G(cfg)[key])
        rel = pf.resolve().relative_to(REPO).as_posix()
        commit = _git("log", "-1", "--format=%H", "--", rel)
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
            raise SystemExit(f"commit {rel} (unchanged) first: no pruned model is scored on DEV before the plan")
        out[key] = {"path": rel, "commit": commit, "sha256": sha256_file(pf)}
    committed = json.loads(resolve_path(cfg, _G(cfg)["split_file"]).read_text(encoding="utf-8"))
    if committed != split_record(cfg):
        raise SystemExit("the committed split file differs from split/split.json")
    return out


def lf_sha256(p: Path) -> str:
    """SHA-256 of a text file with CRLF line endings read as LF: the committed blob's bytes, whatever the checkout."""
    import hashlib

    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def orders(cfg: dict) -> dict:
    """The nm-ladder's frozen orders (the committed file, hash-checked with LF line endings; the nm-ladder plan's
    ``dbd2feeb...`` is the same file as first written on Windows, with CRLF endings)."""
    p = resolve_path(cfg, _G(cfg)["orders_file"])
    h = lf_sha256(p)
    if h != _G(cfg)["orders_file_sha256"]:
        raise SystemExit(f"{p} hashes to {h[:16]}, not the frozen orders {_G(cfg)['orders_file_sha256'][:16]}")
    return json.loads(p.read_text(encoding="utf-8"))


def model_specs(cfg: dict) -> dict[str, dict]:
    """Every scored model, by id: 2:4 models carry the frozen selection and achieved shares; Wanda models the level."""
    G = _G(cfg)
    ladder = nl.ladder_specs(cfg, orders(cfg))
    out = {}
    for m in G["models"]:
        m = dict(m)
        if m["kind"] == "nm":
            run = ladder[f"{m['order']}-s{int(m['seed'])}"]
            sp = [x for x in run if abs(x["level"] - float(m["level"])) < 1e-12]
            if len(sp) != 1 or sp[0]["id"] != m["id"]:
                raise SystemExit(f"{m['id']}: not a level of the frozen ladder")
            m.update({"selected": sp[0]["selected"], "achieved": sp[0]["achieved"]})
        elif m["kind"] == "wanda":
            if m["id"] != f"W-s{int(m['seed'])}-{nl.lname(float(m['level']))}":
                raise SystemExit(f"{m['id']}: the id does not name its seed and level")
        else:
            raise SystemExit(f"{m['id']}: unknown kind {m['kind']}")
        out[m["id"]] = m
    return out


def reference_hash(cfg: dict, m: dict, fl: dict) -> tuple[str | None, str]:
    """The recorded mask hash a regenerated mask must equal: the nm-ladder's for its 2:4 masks (where the ladder made
    the mask), the Study 2 freeze list's for uniform Wanda."""
    if m["kind"] == "nm":
        p = resolve_path(cfg, _G(cfg)["ladder_out_dir"]) / "evals" / m["id"] / "mask.json"
        return (read_json(p)["mask_hash"], f"nm-ladder evals/{m['id']}/mask.json") if p.exists() else (None, "none (new mask)")
    key = _G(cfg).get("model_key") or nl.model_key(cfg)
    seq = fl["models"][key]["seeds"][str(int(m["seed"]))]
    hit = [e for e in seq if abs(float(e["level"]) - float(m["level"])) < 1e-12]
    if len(hit) != 1:
        raise SystemExit(f"{m['id']}: level {m['level']} is not a Study 2 level")
    return hit[0]["mask_hash"], f"study2 freeze_list.json seed {int(m['seed'])} {hit[0]['name']}"


def prior_scoring(root: Path, dev: set[str], held: set[str]) -> list[dict]:
    """Every ``freebaseqa.json`` result under the runs root (``sealed`` folders and the test records are never
    entered): its items, how many are DEV or HELD, and the model its run names."""
    out = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "sealed" and not (Path(cur) == root and (d == "_tests" or d.startswith("data"))))
        if "freebaseqa.json" in files:
            p = Path(cur) / "freebaseqa.json"
            r = read_json(p)
            q = set(r.get("per_question", {}))
            run = Path(cur).parent / "run.json"
            model = None
            if run.exists():
                try:
                    model = (read_json(run).get("config", {}).get("model") or {}).get("name_or_path")
                except (ValueError, AttributeError):
                    model = None
            out.append({"path": p.relative_to(root).as_posix(), "n": len(q), "dev": len(q & dev), "held": len(q & held),
                        "exact_match": r.get("exact_match"), "model": model})
    return out


# ============================================================================ split (CPU)
def split(cfg: dict) -> Path:
    G = _G(cfg)
    F = G["fqa"]
    rc = s2.model_rc(cfg, nl.model_key(cfg))
    dd = data_dir(rc)
    man = read_json(dd / "manifest.json")
    f = dd / F["file"]
    h = sha256_file(f)
    if h != F["file_sha256"] or h != man["files"][F["file"]]["sha256"]:
        raise SystemExit(f"{f} hashes to {h[:16]}: not the prepared FreebaseQA file")
    rows = _read_jsonl(f)
    dev, held = split_ids([r["qid"] for r in rows], int(F["split_seed"]), int(F["dev_size"]))
    od = out_dir(cfg) / "split"
    od.mkdir(parents=True, exist_ok=True)
    root = resolve_path(cfg, G["runs_root"])
    prior = prior_scoring(root, set(dev), set(held))
    rec = {"label": LABEL, "source": {"file": f"{dd.name}/{F['file']}", "sha256": h, "items": len(rows),
                                      "role": "the repository's FreebaseQA eval split (data/prepare.py: fqa_final)"},
           "method": "ids sorted, permuted with numpy default_rng([split_seed, 7919]); DEV = the first dev_size, HELD = "
                     "the rest; each list sorted; hash = SHA-256 of the sorted ids, newline-joined",
           "split_seed": int(F["split_seed"]), "dev": {"n": len(dev), "sha256": set_sha(dev), "ids": dev},
           "held": {"n": len(held), "sha256": set_sha(held), "ids": held,
                    "note": "never scored by this experiment; recorded for a later certified study"},
           "prior_scoring": prior}
    atomic_write_json(od / "split.json", rec)
    docs = resolve_path(cfg, G["split_file"])
    docs.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")  # LF: the committed bytes
    return od / "split.json"


# ============================================================================ the worker (one card, one model)
class GenCard(nl.Card):
    """The nm-ladder's card (model, units, calibration windows, 2:4 pruning and checks, C4 perplexity, MMLU batches),
    plus FreebaseQA, WikiText-2, uniform Wanda and 5-shot MMLU. Writes only under this experiment's out_dir."""

    def __init__(self, cfg: dict):
        from safetensors.torch import load_file

        from .eval.perplexity import stream_to_windows
        from .pool_signals import LogprobScorer

        super().__init__(cfg)
        G = self.G = _G(cfg)
        self.gdir = out_dir(cfg)
        dd = data_dir(self.rc)
        man = read_json(dd / "manifest.json")

        def verified(name: str, pinned: str | None = None) -> Path:
            p = dd / name
            h = sha256_file(p)
            if h != man["files"][name]["sha256"] or (pinned and h != pinned):
                raise SystemExit(f"{p} differs from its manifest or its pinned hash")
            return p

        F = G["fqa"]
        sp = split_record(cfg)
        self.fqa_rows = dev_rows(_read_jsonl(verified(F["file"], F["file_sha256"])), sp["dev"]["ids"])
        if set_sha([r["qid"] for r in self.fqa_rows]) != sp["dev"]["sha256"] or len(self.fqa_rows) != int(F["dev_size"]):
            raise SystemExit("the DEV rows do not match the split")
        self.fqa_fewshot = _read_jsonl(verified(F["fewshot_file"], F["fewshot_sha256"]))
        W = G["wikitext"]
        self.wiki = stream_to_windows(load_file(str(verified(W["file"], W["sha256"])))["tokens"].long(), int(W["seq_len"]))
        mf = _read_jsonl(verified("mmlu_fewshot.jsonl"))
        self.scorer5 = LogprobScorer(self.model, self.tok, mf, int(G["mmlu5"]["shots"]), self.max_len, self.mbt)
        self.s2cfg = load_config(str(REPO / "configs" / "study2.yaml"))
        self.specs = model_specs(cfg)
        self.u12 = self.card["uuid"][:12]

    # ---- scorers
    def fqa(self) -> tuple[dict, float]:
        from .eval.freebaseqa import evaluate

        F = self.G["fqa"]
        store: dict = {}
        t0 = time.perf_counter()
        res = evaluate(self.model, self.tok, self.fqa_rows, self.fqa_fewshot, store, int(F["max_new_tokens"]),
                       int(F["initial_bs"]))
        self.torch.cuda.synchronize()
        if store:
            raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): the batches would "
                             "differ from the dense side: stop and report")
        if set(res) != {r["qid"] for r in self.fqa_rows}:
            raise SystemExit("FreebaseQA returned a different item set")
        return {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])} for q, v in sorted(res.items())}, time.perf_counter() - t0

    def wikitext(self) -> tuple[float, float, int | None]:
        from .eval.perplexity import perplexity

        store: dict = {}
        t0 = time.perf_counter()
        v = perplexity(self.model, self.wiki, store, "wikitext_bs", int(self.G["wikitext"]["initial_bs"]))
        return float(v), time.perf_counter() - t0, store.get("wikitext_bs")

    def _score_with(self, scorer, budgets_from: dict | None) -> tuple[dict, float]:
        """= ``Card._score`` with the given scorer: every batch at the dense side's budget; a smaller budget stops."""
        scored, budgets = {}, {}
        t0 = time.perf_counter()
        for c, i, br in self.batches():
            if budgets_from is None:
                res, b = scorer.score(br, self.mbt)
            else:
                b = int(budgets_from["budget"][np.flatnonzero(budgets_from["qids"] == br[0]["qid"])[0]])
                res, bc = scorer.score(br, b)
                if int(bc) != b:
                    raise SystemExit(f"5-shot batch {c}/{i} shrank from {b} to {bc} tokens (out of memory): stop and report")
            scored.update(res)
            budgets.update({r["qid"]: int(b) for r in br})
        self.torch.cuda.synchronize()
        return self._arrays(scored, budgets), time.perf_counter() - t0

    # ---- records
    def _write_answers(self, path: Path, res: dict) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, res)
        return sha256_file(path)

    def dense_record(self) -> dict:
        p = self.gdir / "dense" / f"card-{self.u12}.json"
        if not p.exists():
            raise SystemExit(f"no dense check on this card ({p}): run the check phase first")
        r = read_json(p)
        a = self.gdir / "dense" / r["answers_file"]
        if sha256_file(a) != r["answers_sha256"]:
            raise SystemExit(f"{a} changed after it was written")
        if not r["identical"]:
            raise SystemExit("this card's two dense FreebaseQA runs differed: it cannot be used")
        r["answers"] = read_json(a)
        return r

    # ---- check phase
    def dense_check(self) -> dict:
        """Dense FreebaseQA twice (identical answers required), WikiText-2 and C4 perplexity."""
        d = self.gdir / "dense"
        p = d / f"card-{self.u12}.json"
        if p.exists():
            return read_json(p)
        self.restore()
        a, ta = self.fqa()
        b, tb = self.fqa()
        diff = [q for q in a if a[q] != b[q]]
        wiki, ws, wbs = self.wikitext()
        c4, cs = self._ppl()
        ladder_dense = read_json(resolve_path(self.cfg, self.G["ladder_out_dir"]) / "dense" / f"card-{self.u12}.json")
        sha = self._write_answers(d / f"card-{self.u12}_fqa.json", a)
        r = {"label": LABEL, "card": self.card, "n": len(a), "exact_match": sum(v["correct"] for v in a.values()) / len(a),
             "identical": not diff, "items_differing": len(diff),
             "differing_examples": [{"qid": q, "first": a[q], "second": b[q]} for q in diff[:10]],
             "identical_correct": all(a[q]["correct"] == b[q]["correct"] for q in a),
             "answers_file": f"card-{self.u12}_fqa.json", "answers_sha256": sha,
             "wikitext2_ppl": wiki, "wikitext2_windows": int(self.wiki.shape[0]), "wikitext2_batch_after_oom": wbs,
             "c4_ppl": c4, "c4_ppl_nm_ladder_dense": ladder_dense["ppl"],
             "seconds": {"fqa_first": ta, "fqa_second": tb, "wikitext2": ws, "c4": cs}, "load_seconds": self.load_seconds,
             "total_parameters": self.total, "meta": _meta()}
        atomic_write_json(p, r)
        if diff:
            raise SystemExit(f"two dense FreebaseQA runs gave different answers on {len(diff)} items: stop and report")
        return r

    def mask_task(self, mid: str) -> dict:
        """One mask regenerated and checked against its recorded hash; not scored."""
        cd = self.gdir / "check" / f"card-{self.u12}"
        p = cd / f"mask-{mid}.json"
        if p.exists():
            return read_json(p)
        info = self.prune_model(self.specs[mid])
        r = {"label": LABEL, "card": self.card, "id": mid, **{k: v for k, v in info.items() if k != "state"}, "meta": _meta()}
        del info
        gc.collect()
        cd.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, r)
        return r

    # ---- pruning
    def prune_model(self, m: dict) -> dict:
        """Prune ``m`` from the dense weights; the mask must be exact, applied, and equal its recorded hash."""
        from .pruning.masks import PruneState
        from .pruning.wanda import sequential_wanda

        ref, ref_src = reference_hash(self.cfg, m, self.fl)
        if m["kind"] == "nm":
            st, rest, prune_s, peak = self.prune(int(m["seed"]), m["selected"])
            chk = self.mask_check(st, m["selected"])
            ok = chk["pattern_exact"] and not chk["masked_weights_not_zero"] and chk["selected_units_with_zeros"] \
                and chk["zeroed"] == int(m["achieved"]["zeroed"])
            share = {"zeroed": chk["zeroed"], "zeroed_share_of_all": chk["zeroed"] / self.total,
                     "share_of_prunable_under_pattern": m["achieved"]["share_of_prunable_under_pattern"]}
        else:
            rest = self.restore()
            st = PruneState(self.units, "unstructured", mask_device="cpu")
            gc.collect()
            self.torch.cuda.empty_cache()
            self.torch.cuda.reset_peak_memory_stats(self.dev)
            self.torch.cuda.synchronize()
            t0 = time.perf_counter()
            sequential_wanda(self.model, st, self.live, self.pool[self.seed_win[int(m["seed"])]], float(m["level"]),
                             self.s2cfg, batch_size=self.bs, cache_inputs=True, offload_masks=True)
            self.torch.cuda.synchronize()
            self.dirty = True
            prune_s, peak = time.perf_counter() - t0, int(self.torch.cuda.max_memory_allocated(self.dev))
            stats = uf.mask_stats(st, self.units, float(m["level"]), self.total)
            chk = {k: stats[k] for k in ("per_row_exact", "masked_weights_not_zero", "zeroed", "layer_sparsity")}
            ok = bool(stats["per_row_exact"]) and not stats["masked_weights_not_zero"]
            share = {"zeroed": stats["zeroed"], "zeroed_share_of_all": stats["share_of_all"], "layer_sparsity": stats["layer_sparsity"]}
        mh = uf.mask_hash(st.masks)
        del st
        gc.collect()
        if not ok:
            raise SystemExit(f"{m['id']}: the mask is not exact or not applied ({chk}): stop")
        if ref is not None and mh != ref:
            raise SystemExit(f"{m['id']}: the regenerated mask {mh[:16]} differs from the recorded {ref[:16]} ({ref_src}): stop")
        return {"mask_hash": mh, "reference_hash": ref, "reference": ref_src, "matches_reference": None if ref is None else True,
                "checks": chk, **share, "prune_seconds": prune_s, "prune_peak_bytes": peak,
                "restore_seconds": (rest or {}).get("seconds")}

    # ---- main phase
    def dense_recheck(self, dense: dict) -> dict:
        """At a main-phase start: dense FreebaseQA once more, in this process; it must equal the check's answers."""
        p = self.gdir / "dense" / f"card-{self.u12}_recheck.jsonl"
        self.restore()
        a, t = self.fqa()
        diff = [q for q in a if a[q] != dense["answers"][q]]
        rec = {"at": time.time(), "identical": not diff, "items_differing": len(diff), "seconds": t,
               "commit": process_git()["commit"]}
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if diff:
            raise SystemExit(f"dense FreebaseQA in this process differs from the check on {len(diff)} items: stop and report")
        return rec

    def dense5(self) -> dict:
        d = self.gdir / "dense5"
        p, f = d / f"card-{self.u12}.json", d / f"card-{self.u12}.npz"
        if p.exists():
            rec = read_json(p)
            if sha256_file(f) != rec["items_sha256"]:
                raise SystemExit(f"{f} changed after it was written")
            with np.load(f, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        self.restore()
        a, sec = self._score_with(self.scorer5, None)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"card-{self.u12}.tmp.npz"
        np.savez_compressed(tmp, **a)
        tmp.replace(f)
        atomic_write_json(p, {"label": LABEL, "card": self.card, "shots": int(self.G["mmlu5"]["shots"]), "n": len(self.rows),
                              "set_sha256": set_sha([r["qid"] for r in self.rows]),
                              "accuracy": {c: float(a["correct"][a["category"] == c].mean()) for c in CATS},
                              "shrunk_batches": int(sum(1 for b in a["budget"] if int(b) != self.mbt)),
                              "seconds": sec, "items_file": f.name, "items_sha256": sha256_file(f), "meta": _meta()})
        return a

    def evaluate(self, m: dict, dense: dict, plan: dict) -> dict:
        ed = self.gdir / "evals" / m["id"]
        if (ed / "result.json").exists():
            return read_json(ed / "result.json")
        ed.mkdir(parents=True, exist_ok=True)
        info = self.prune_model(m)
        mp = ed / "mask.json"
        spec = {k: v for k, v in m.items() if k != "selected"}
        if mp.exists():
            prior = read_json(mp)
            if prior["mask_hash"] != info["mask_hash"]:
                raise SystemExit(f"{m['id']}: the regenerated mask differs from the persisted one: stop")
            regenerated = True
        else:
            atomic_write_json(mp, {"label": LABEL, "spec": spec, "selected": m.get("selected"), **info, "card": self.card,
                                   "meta": _meta()})
            regenerated = False
        res, fqa_s = self.fqa()
        wiki, wiki_s, wbs = self.wikitext()
        c4, c4_s = self._ppl()
        pr = paired({q: v["correct"] for q, v in dense["answers"].items()}, {q: v["correct"] for q, v in res.items()})
        from .population_regate import population_bounds

        a = float(self.G["alpha"])
        lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], a, a)
        sha = self._write_answers(ed / "fqa.json", res)
        r = {"label": LABEL, "id": m["id"], "spec": spec, "card": self.card, **{k: v for k, v in info.items()},
             "fqa": {**pr, "accuracy": pr["correct"] / pr["n"], "dense_accuracy": pr["dense_correct"] / pr["n"],
                     "cp_bounds_points": [100 * lb, 100 * ub], "answers_file": "fqa.json", "answers_sha256": sha},
             "wikitext2": {"ppl": wiki, "dense_ppl": dense["wikitext2_ppl"], "ratio": wiki / dense["wikitext2_ppl"],
                           "batch_after_oom": wbs},
             "c4": {"ppl": c4, "dense_ppl": dense["c4_ppl"], "ratio": c4 / dense["c4_ppl"]},
             "seconds": {"prune": info["prune_seconds"], "fqa": fqa_s, "wikitext2": wiki_s, "c4": c4_s},
             "regenerated_after_restart": regenerated, "plan": plan}
        if m.get("mmlu5"):
            d5 = self.dense5_arrays()
            t5 = time.perf_counter()
            x, _ = self._score_with(self.scorer5, d5)
            if not np.array_equal(x["qids"], d5["qids"]) or not np.array_equal(x["budget"], d5["budget"]):
                raise SystemExit(f"{m['id']}: 5-shot items or batch budgets differ from the dense side")
            cn = nl.counts(d5["correct"].astype(bool), x["correct"].astype(bool), x["category"])
            w, wc = nl.worst_loss(cn)
            f5 = ed / "mmlu5.npz"
            tmp = ed / "mmlu5.tmp.npz"
            np.savez_compressed(tmp, qids=x["qids"], category=x["category"], correct=x["correct"], pred=x["pred"], logp=x["logp"])
            tmp.replace(f5)
            r["mmlu5"] = {"shots": int(self.G["mmlu5"]["shots"]), "counts": cn,
                          "loss_points": {c: 100 * (cn[c][1] - cn[c][2]) / cn[c][0] for c in CATS},
                          "worst_points": 100 * w, "worst_category": wc,
                          "cp_bounds_points": {c: [100 * v for v in b] for c, b in nl.cp_bounds(cn, a).items()},
                          "accuracy": {c: float(x["correct"][x["category"] == c].mean()) for c in CATS},
                          "dense_accuracy": {c: float(d5["correct"][d5["category"] == c].mean()) for c in CATS},
                          "items_file": f5.name, "items_sha256": sha256_file(f5)}
            r["seconds"]["mmlu5"] = time.perf_counter() - t5
        r["meta"] = _meta()
        atomic_write_json(ed / "result.json", r)
        return r

    def dense5_arrays(self) -> dict:
        p = self.gdir / "dense5" / f"card-{self.u12}.json"
        if not p.exists():
            raise SystemExit("5-shot needs this card's dense 5-shot pass first (task dense5)")
        return self.dense5()


def _emit(obj: dict) -> None:
    sys.stdout.write(PROTO + json.dumps(obj) + "\n")
    sys.stdout.flush()


def worker(cfg: dict, phase: str) -> int:
    """One card. Reads tasks from stdin (one JSON line each), writes protocol lines to stdout; logs go to stderr."""
    import logging

    process_git()
    root = logging.getLogger("capprune")
    root.handlers.clear()
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S"))
    root.addHandler(h)
    root.setLevel(logging.INFO)
    root.propagate = False
    try:
        plan = plan_record(cfg) if phase == "main" else None
        card = GenCard(cfg)
        dense = None
        if phase == "main":
            dense = card.dense_record()
            card.dense_recheck(dense)
        _emit({"ready": card.card, "load_seconds": card.load_seconds})
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("exit"):
                break
            t = msg["task"]
            t0 = time.perf_counter()
            if t == "dense":
                r = card.dense_check()
                info = {"identical": r["identical"], "exact_match": round(r["exact_match"], 4), "fqa_s": round(r["seconds"]["fqa_first"])}
            elif t.startswith("mask:"):
                r = card.mask_task(t.split(":", 1)[1])
                info = {"hash": r["mask_hash"][:16], "matches": r["matches_reference"]}
            elif t == "dense5":
                card.dense5()
                info = {}
            else:
                r = card.evaluate(card.specs[t], dense, plan)
                info = {"fqa_loss": round(r["fqa"]["loss_points"], 2), "lost": r["fqa"]["lost"], "gained": r["fqa"]["gained"],
                        "wiki": round(r["wikitext2"]["ratio"], 3)}
                if "mmlu5" in r:
                    info["mmlu5_worst"] = round(r["mmlu5"]["worst_points"], 2)
            _emit({"done": t, "seconds": time.perf_counter() - t0, **info})
    except SystemExit as e:
        _emit({"error": str(e)})
        return 1
    except BaseException as e:  # noqa: BLE001
        import traceback

        _emit({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 1
    return 0


# ============================================================================ the driver
def card_tasks(cfg: dict, phase: str, card: int) -> list[str]:
    G = _G(cfg)
    if phase == "check":
        return ["dense", f"mask:{G['check_masks'][str(card)]}"]
    return list(G["cards"][str(card)])


def task_done(cfg: dict, phase: str, task: str, uuid12: str) -> bool:
    od = out_dir(cfg)
    if task == "dense":
        return (od / "dense" / f"card-{uuid12}.json").exists()
    if task.startswith("mask:"):
        return (od / "check" / f"card-{uuid12}" / f"mask-{task.split(':', 1)[1]}.json").exists()
    if task == "dense5":
        return (od / "dense5" / f"card-{uuid12}.json").exists()
    return (od / "evals" / task / "result.json").exists()


def gpu_hours(cfg: dict) -> dict:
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


def _reader(proc, q: queue.Queue, card: int) -> None:
    for line in proc.stdout:
        if line.startswith(PROTO):
            q.put((card, json.loads(line[len(PROTO):])))
    q.put((card, {"eof": True}))


def run(cfg: dict, phase: str, cards: list[int], config_path: str) -> Path:
    if phase not in PHASES:
        raise SystemExit(f"--phase must be one of {PHASES}")
    od = out_dir(cfg)
    process_git()
    split_record(cfg)
    if phase == "main":
        plan_record(cfg)
    budget = float(_G(cfg)["budget_hours"])
    past = gpu_hours(cfg).get("total_hours", 0.0)
    if past >= budget:
        raise SystemExit(f"the GPU budget is spent: {past:.2f} of {budget:.1f} hours recorded")
    g = nl.guard_cards(cards)
    u12 = {c: g["cards"][c][:12] for c in cards}
    todo = {c: [t for t in card_tasks(cfg, phase, c) if not task_done(cfg, phase, t, u12[c])] for c in cards}
    cards = [c for c in cards if todo[c]]
    if not cards:
        log.info("phase %s: nothing left to do", phase)
        return od
    launch = time.strftime("%Y%m%d-%H%M%S")
    (od / "logs").mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue()
    procs, logs, started, ended, tasks_done = {}, {}, {}, {}, {c: 0 for c in cards}
    for c in cards:
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(c), "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": str(REPO)}
        logs[c] = open(od / "logs" / f"{launch}_{phase}_card{c}.log", "a", encoding="utf-8")
        procs[c] = subprocess.Popen([sys.executable, "-m", "capprune", "nm-generation", "worker", "--config", config_path,
                                     "--phase", phase], cwd=str(REPO), env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=logs[c], text=True, encoding="utf-8")
        started[c] = time.time()
        threading.Thread(target=_reader, args=(procs[c], q, c), daemon=True).start()
    acct = od / "gpu_time.jsonl"

    def secs(c: int) -> float:
        return (ended.get(c) or time.time()) - started[c]

    def account(final: bool = False):
        with open(acct, "a", encoding="utf-8") as fh:
            for c in cards:
                fh.write(json.dumps({"launch": launch, "phase": phase, "card": c, "uuid": g["cards"][c], "seconds": secs(c),
                                     "tasks_done": tasks_done[c], "final": final or c in ended}) + "\n")

    def release(c: int) -> None:
        """A card with nothing left: its worker exits and its clock stops."""
        if c in ended:
            return
        try:
            procs[c].stdin.write(json.dumps({"exit": True}) + "\n")
            procs[c].stdin.flush()
            procs[c].stdin.close()
        except OSError:
            pass
        try:
            procs[c].wait(timeout=600)
        except subprocess.TimeoutExpired:
            procs[c].kill()
        ended[c] = time.time()
        log.info("card %d released (%.2f h)", c, secs(c) / 3600)

    in_flight: dict[int, str | None] = {c: None for c in cards}
    done: dict[int, set[str]] = {c: set() for c in cards}
    ready: set[int] = set()
    error = stopped = None
    stop_file = od / "STOP"
    last_account = time.time()
    log.info("launch %s phase %s on cards %s: %s", launch, phase, cards, todo)
    try:
        while True:
            if stop_file.exists() and not stopped:
                stopped = True
                log.info("STOP file found: no new tasks")
            spent = past + sum(secs(c) for c in cards) / 3600
            if spent >= budget and not stopped:
                stopped = "budget"
                log.warning("the GPU budget is reached (%.2f of %.1f hours): no new tasks", spent, budget)
            for c in sorted(ready):
                if c in ended or in_flight[c] is not None:
                    continue
                t = None if stopped else next_task(todo[c], done[c])
                if t is None:
                    release(c)
                    account()
                    continue
                in_flight[c] = t
                procs[c].stdin.write(json.dumps({"task": t}) + "\n")
                procs[c].stdin.flush()
                log.info("card %d <- %s", c, t)
            if len(ended) == len(cards):
                break
            try:
                c, msg = q.get(timeout=300)
            except queue.Empty:
                if time.time() - last_account > 290:
                    account()
                    last_account = time.time()
                continue
            if "ready" in msg:
                ready.add(c)
                log.info("card %d ready: %s (%.0f s load)", c, msg["ready"]["uuid"], msg["load_seconds"])
            elif "done" in msg:
                done[c].add(in_flight[c])
                tasks_done[c] += 1
                log.info("card %d done %s (%.0f s) %s", c, msg["done"], msg["seconds"],
                         {k: v for k, v in msg.items() if k not in ("done", "seconds")})
                in_flight[c] = None
                account()
                last_account = time.time()
            elif "error" in msg:
                error = f"card {c}: {msg['error']}"
                log.error("%s\n%s", error, msg.get("traceback", ""))
                break
            elif "eof" in msg and c not in ended:
                error = f"card {c}: the worker exited unexpectedly (see its log)"
                break
    finally:
        for c in cards:
            if c not in ended:
                try:
                    if procs[c].poll() is None:
                        procs[c].stdin.write(json.dumps({"exit": True}) + "\n")
                        procs[c].stdin.flush()
                        procs[c].stdin.close()
                except OSError:
                    pass
        for c in cards:
            if c not in ended:
                try:
                    procs[c].wait(timeout=600)
                except subprocess.TimeoutExpired:
                    procs[c].kill()
                ended[c] = time.time()
            logs[c].close()
        account(final=True)
    if error:
        raise SystemExit(error)
    if stopped == "budget":
        raise SystemExit(f"the GPU budget of {budget:.1f} hours is reached: stop and report")
    if stopped:
        log.info("stopped on request (%s): remove it and launch again to continue", stop_file)
    return od


# ============================================================================ analysis (CPU)
def _mmlu0(cfg: dict, m: dict) -> dict | None:
    """MMLU 0-shot on the same 9,927 items, from the recorded runs (read only): the nm-ladder's evaluation for a 2:4
    model, the unstructured feasibility run's level for uniform Wanda (seed 0 only)."""
    G = _G(cfg)
    if m["kind"] == "nm":
        p = resolve_path(cfg, G["ladder_out_dir"]) / "evals" / m["id"] / "result.json"
        if not p.exists():
            return None
        r = read_json(p)
        return {"worst_points": 100 * r["worst"], "worst_category": r["worst_category"], "source": f"nm-ladder evals/{m['id']}"}
    if int(m["seed"]) != 0:
        return None
    p = resolve_path(cfg, G["feasibility_dir"]) / "levels" / uf.level_name(float(m["level"])) / "result.json"
    if not p.exists():
        return None
    r = read_json(p)
    return {"worst_points": 100 * r["worst"], "worst_category": r["worst_category"],
            "source": f"unstructured-feasibility qwen3-8b/levels/{uf.level_name(float(m['level']))}"}


def analyze(cfg: dict) -> Path:
    G = _G(cfg)
    od = out_dir(cfg)
    specs = model_specs(cfg)
    sp = split_record(cfg)
    dense = {p.stem.replace("card-", ""): read_json(p) for p in sorted((od / "dense").glob("card-*.json")) if "_" not in p.stem}
    rows = []
    for mid, m in specs.items():
        p = od / "evals" / mid / "result.json"
        r = read_json(p) if p.exists() else None
        row = {"id": mid, "kind": m["kind"], "order": m.get("order"), "seed": int(m["seed"]), "level": float(m["level"]),
               "mmlu0": _mmlu0(cfg, m), "scored": r is not None}
        if r:
            row.update({"card": r["card"]["index"], "zeroed_share_of_all": r["zeroed_share_of_all"],
                        "mask_hash": r["mask_hash"], "matches_reference": r["matches_reference"], "reference": r["reference"],
                        "fqa": {k: r["fqa"][k] for k in ("n", "dense_correct", "correct", "lost", "gained", "loss_points",
                                                         "se_points", "discordance", "accuracy", "dense_accuracy",
                                                         "cp_bounds_points")},
                        "wikitext2": r["wikitext2"], "c4": r["c4"], "mmlu5": r.get("mmlu5"), "seconds": r["seconds"]})
        rows.append(row)
    by = {r["id"]: r for r in rows}
    R = G["reading"]
    lim = 100 * float(R["limit"])
    d30 = {int(s): (by.get(f"D-s{int(s)}-{nl.lname(float(R['level']))}") or {}).get("fqa", {}).get("loss_points")
           for s in R["seeds"]}
    rd = reading(d30, lim, int(R["seeds_needed"]))
    dl = sorted((r for r in rows if r["kind"] == "nm" and r["order"] == "D" and r["seed"] == 0), key=lambda r: r["level"])
    jr = joint_reach([r["level"] for r in dl], [(r.get("fqa") or {}).get("loss_points") for r in dl],
                     [(r.get("mmlu0") or {}).get("worst_points") for r in dl], lim)
    jr_row = by.get(f"D-s0-{nl.lname(jr)}") if jr > 0 else None
    A = {"label": LABEL, "split": {k: {"n": sp[k]["n"], "sha256": sp[k]["sha256"]} for k in ("dev", "held")},
         "prior_scoring": sp["prior_scoring"],
         "dense": {k: {x: v[x] for x in ("card", "n", "exact_match", "identical", "items_differing", "wikitext2_ppl", "c4_ppl",
                                         "c4_ppl_nm_ladder_dense", "seconds")} for k, v in dense.items()},
         "dense_rechecks": {p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
                            for p in sorted((od / "dense").glob("*_recheck.jsonl"))},
         "check_masks": [read_json(p) for p in sorted((od / "check").glob("card-*/mask-*.json"))],
         "models": rows, "reading_rule": R, "d30_fqa_loss_by_seed": d30, "reading": rd,
         "joint_reach": {"level": jr, "zeroed_share_of_all": (jr_row or {}).get("zeroed_share_of_all"),
                         "rule": "the highest Order D level (seed 0; 10, 20, 30, 40 %) with FreebaseQA and every MMLU "
                                 "category (0-shot, the nm-ladder) within 2 points at it and every lower one",
                         "reported_because": "DOES NOT HOLD" if rd == "DOES NOT HOLD" else "always computed; the reading holds" if rd else None},
         "complete": all(r["scored"] for r in rows), "gpu_hours": gpu_hours(cfg), "meta": _meta()}
    (od / "analysis").mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "analysis" / "analysis.json", A)
    (od / "analysis" / "analysis.md").write_text(render(A), encoding="utf-8")
    return od / "analysis" / "analysis.md"


def render(A: dict) -> str:
    L = [f"# 2:4 generation check on Qwen3-8B: analysis\n\n**{A['label']}**\n",
         f"Reading: **{A['reading'] or 'incomplete'}** (Order D at the 30 % level, FreebaseQA loss by seed: "
         + ", ".join(f"seed {s} {'%+.2f' % v if v is not None else '-'}" for s, v in A["d30_fqa_loss_by_seed"].items()) + ")\n",
         f"Joint reach (Order D, seed 0): the {100 * A['joint_reach']['level']:g} % level\n",
         "| model | zeroed (all) | FreebaseQA dense | pruned | loss (pts) | lost / gained | SE | bound | WikiText-2 ppl (ratio) "
         "| C4 ppl (ratio) | MMLU 0-shot worst | card |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in A["models"]:
        m0 = r.get("mmlu0")
        m0s = f"{m0['worst_points']:+.2f} ({m0['worst_category']})" if m0 else "-"
        if not r["scored"]:
            L.append(f"| {r['id']} | - | - | - | - | - | - | - | - | - | {m0s} | - |")
            continue
        f = r["fqa"]
        L.append(f"| {r['id']} | {100 * r['zeroed_share_of_all']:.2f} % | {100 * f['dense_accuracy']:.2f} % | "
                 f"{100 * f['accuracy']:.2f} % | {f['loss_points']:+.2f} | {f['lost']} / {f['gained']} | {f['se_points']:.2f} | "
                 f"[{f['cp_bounds_points'][0]:+.2f}, {f['cp_bounds_points'][1]:+.2f}] | "
                 f"{r['wikitext2']['ppl']:.3f} ({r['wikitext2']['ratio']:.3f}) | {r['c4']['ppl']:.3f} ({r['c4']['ratio']:.3f}) | "
                 f"{m0s} | {r['card']} |")
    for r in A["models"]:
        if r.get("mmlu5"):
            m5 = r["mmlu5"]
            L.append(f"\n{r['id']} 5-shot MMLU: worst {m5['worst_points']:+.2f} ({m5['worst_category']}); "
                     + "; ".join(f"{c} {m5['loss_points'][c]:+.2f} ({m5['counts'][c][1]}/{m5['counts'][c][2]})" for c in CATS))
    L.append(f"\nGPU hours: {json.dumps(A['gpu_hours'])}")
    return "\n".join(L) + "\n"
