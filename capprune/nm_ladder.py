"""Partial 2:4 ladder on Qwen3-8B: EXPLORATORY, screening level (docs/nm_ladder_plan.md). Nothing here is certified,
and no speed is measured.

Question: how large a share of the model can be put under the 2:4 pattern (2 zeros in every 4 consecutive weights),
with the rest left dense, before any MMLU category loses more than 2 points? Qwen3-8B, pinned as in Study 2; items: the
unstructured feasibility experiment's Qwen3-8B evaluation set (9,927 items of its screening pool, read only). No
``sealed/`` folder is opened; nothing under ``study2/`` or ``confirmatory/`` is written (the calibration windows and the
freeze list are read only).

The operator is the repository's existing N:M mode (``pruning/wanda.py``): a unit is one linear of one block; a
selected unit gets, in every output row and every group of 4 consecutive input columns, its 2 lowest
``|W| * ||X||_2`` weights zeroed (sequential Wanda, earlier blocks already pruned); an unselected unit is untouched.
A level is the share of prunable weights placed under 2:4: the smallest prefix of a fixed unit order that reaches it.

``capprune nm-ladder <phase>``:
* ``run --phase check --cards 0,1``  (GPU) A2 on each card: the dense pass (against the feasibility dense answers),
  the pass with no unit selected, Order S per seed, one 2:4 mask regenerated on both cards. No ladder level is scored.
* ``orders``                          (CPU) A2 summary, Order S and Order D, each level's units and achieved shares
  (A3-A5): ``orders/orders.json`` and ``docs/nm_ladder_orders.json`` (identical content; committed with the plan).
* ``run --phase ladder --cards 0,1``  (GPU) Part B; refuses unless the plan and the orders file are committed unchanged.
* ``analyze``                         (CPU) the reach per order and seed, the reading, the tables.
* ``worker``                          (internal) one card's worker, driven over stdin and stdout by ``run``.

Every evaluation is written when it finishes, keyed by its id; a restart continues. While ``<out_dir>/STOP`` exists the
driver hands out no new task. One process per card, pinned with ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and
``CUDA_VISIBLE_DEVICES``; a model never spans both cards; every record carries its card.
"""
from __future__ import annotations

import gc
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import study2 as s2
from . import unstructured_feasibility as uf
from .config import data_dir, resolve_path
from .confirmatory import CATS, _git, _read_jsonl, set_sha
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("nm_ladder")
LABEL = "EXPLORATORY (screening level; Qwen3-8B feasibility evaluation set; nothing here is certified; no speed measured)"
REPO = Path(__file__).resolve().parents[1]
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROTO = "@@NM@@ "
PHASES = ("check", "ladder")
CHECK_TASKS = ("empty", "orderS-s0", "orderS-s1", "orderS-s2", "mask")


def _N(cfg: dict) -> dict:
    return cfg["nm_ladder"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _N(cfg)["out_dir"])


def model_key(cfg: dict) -> str:
    return str(_N(cfg)["model"])


_CODE_FILES = ("capprune/nm_ladder.py", "capprune/pruning/wanda.py", "capprune/pruning/profile.py",
               "capprune/pruning/masks.py", "capprune/pool_signals.py", "capprune/study2.py")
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


def lname(level: float) -> str:
    return f"L{int(round(100 * float(level))):03d}"


def eval_id(order: str, seed: int, level: float) -> str:
    """The 100 % level selects every unit in either order, so it is one evaluation per seed, shared by both orders."""
    if float(level) >= 1.0 - 1e-12:
        return f"all-s{int(seed)}-{lname(level)}"
    return f"{order}-s{int(seed)}-{lname(level)}"


def seq_sha(seq: list[str]) -> str:
    """SHA-256 of a sequence of unit names, in order (newline-joined)."""
    import hashlib

    return hashlib.sha256("\n".join(seq).encode()).hexdigest()


# ============================================================================ pure rules (CPU-tested)
def order_D(units: list[tuple[str, int, str]]) -> list[str]:
    """Order D: the deepest block first, all seven matrices of a block together (in the order q, k, v, o, gate, up,
    down), moving toward the first block. ``units``: (name, layer, kind)."""
    return [n for n, _, _ in sorted(units, key=lambda t: (-int(t[1]), KINDS.index(t[2])))]


def order_S(z: dict[str, float]) -> list[str]:
    """Order S, exactly as the existing N:M mode (``runner._stage_prune_wanda``): units by z-scored sensitivity,
    least sensitive first, ties by name."""
    return sorted(z, key=lambda k: (z[k], k))


def select(order: list[str], numel: dict[str, int], level: float) -> list[str]:
    """The smallest prefix of ``order`` whose weights reach ``level`` of all prunable weights (units are whole)."""
    total = sum(numel.values())
    if set(order) != set(numel):
        raise ValueError("the order must hold every unit exactly once")
    acc, out = 0, []
    for n in order:
        if acc >= float(level) * total - 1e-6:
            break
        out.append(n)
        acc += int(numel[n])
    return out


def achieved(sel: list[str], numel: dict[str, int], total_params: int) -> dict:
    """Weights under 2:4, the zeroed count (exactly half of them: every group of 4 has 2 zeros) and their shares."""
    prunable = sum(numel.values())
    under = sum(int(numel[n]) for n in sel)
    zeroed = under // 2
    return {"units": len(sel), "weights_under_pattern": under, "share_of_prunable_under_pattern": under / prunable,
            "zeroed": zeroed, "zeroed_share_of_prunable": zeroed / prunable, "zeroed_share_of_all": zeroed / total_params}


def counts(dense: np.ndarray, cand: np.ndarray, cats: np.ndarray) -> dict[str, tuple[int, int, int]]:
    """Per category: (n, lost = dense right and pruned wrong, gained = dense wrong and pruned right)."""
    return {c: (int((cats == c).sum()), int((dense & ~cand)[cats == c].sum()), int((~dense & cand)[cats == c].sum()))
            for c in CATS}


def worst_loss(cn: dict[str, tuple[int, int, int]]) -> tuple[float, str]:
    loss = {c: (kp - km) / n for c, (n, kp, km) in cn.items()}
    c = max(loss, key=lambda k: (loss[k], -CATS.index(k)))
    return loss[c], c


def reach_index(worst: list[float], limit: float) -> int:
    """The number of leading levels (ladder order) whose worst-category loss is within ``limit``: the reach is the
    level at that position (0: none, the first level already exceeds it)."""
    r = 0
    for w in worst:
        if w > limit + 1e-12:
            break
        r += 1
    return r


def levels_needed(worst: list[float], limit: float, past: int, n_levels: int) -> int:
    """How many ladder levels the stop rule asks for, given the worst losses of the first ``len(worst)`` levels:
    two levels past the reach once a level has exceeded the limit, else every level."""
    r = reach_index(worst, limit)
    if r < len(worst):
        return min(n_levels, r + past)
    return n_levels


def certain_bound(st: dict, past: int, n_levels: int) -> int:
    """How many ladder levels are certainly asked for by the stop rule, whatever the results still running: with a
    level already over the limit, the rule's fixed count; otherwise the finished leading levels plus ``past`` (if the
    next level fails, the rule asks for ``past`` levels past the current reach; if it passes, for more)."""
    if st["reach"] < st["done"]:
        return st["need"]
    return min(n_levels, st["done"] + past)


def reading(reach_levels: list[float], go_level: float, nogo_below: float, seeds_needed: int) -> str:
    """GO: reach >= ``go_level`` in at least ``seeds_needed`` seeds; NO-GO: reach < ``nogo_below`` in at least
    ``seeds_needed`` seeds; MODEST otherwise. With three seeds and ``seeds_needed`` = 2 this is the median's reading."""
    if sum(1 for r in reach_levels if r >= go_level - 1e-12) >= seeds_needed:
        return "GO"
    if sum(1 for r in reach_levels if r < nogo_below - 1e-12) >= seeds_needed:
        return "NO-GO"
    return "MODEST"


def nm_check(mask, selected: bool, n: int = 2, m: int = 4) -> dict:
    """A selected unit: every group of ``m`` consecutive input columns of every row has exactly ``m - n`` zeros; an
    unselected unit: no zero."""
    import torch

    rows, cols = mask.shape
    if not selected:
        return {"ok": bool(torch.all(mask).item()), "zeros": int((~mask).sum().item())}
    g = (~mask).view(rows, cols // m, m).sum(dim=-1)
    return {"ok": bool(torch.all(g == (m - n)).item()), "zeros": int((~mask).sum().item())}


def cp_bounds(cn: dict[str, tuple[int, int, int]], alpha: float) -> dict[str, list[float]]:
    """Per category, the one-sided (1 - alpha) Clopper-Pearson union bounds (lower, upper) on the paired loss, as the
    confirmation rule computes them (``population_bounds``). Description only: not a certificate."""
    from .population_regate import population_bounds

    return {c: list(population_bounds(n, kp, km, alpha, alpha)) for c, (n, kp, km) in cn.items()}


# ============================================================================ records and refusals
def plan_record(cfg: dict) -> dict:
    """The plan and the orders file must be committed and unchanged; the orders file must equal the run's record."""
    out = {}
    for key in ("plan_file", "orders_file"):
        pf = resolve_path(cfg, _N(cfg)[key])
        rel = pf.resolve().relative_to(REPO).as_posix()
        commit = _git("log", "-1", "--format=%H", "--", rel)
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
            raise SystemExit(f"commit {rel} (unchanged) first: no ladder evaluation before the plan")
        out[key] = {"path": rel, "commit": commit, "sha256": sha256_file(pf)}
    committed = json.loads(resolve_path(cfg, _N(cfg)["orders_file"]).read_text(encoding="utf-8"))
    run_rec = read_json(out_dir(cfg) / "orders" / "orders.json")
    if committed != run_rec:
        raise SystemExit("the committed orders file differs from orders/orders.json")
    return out


def eval_rows(cfg: dict) -> list[dict]:
    E = _N(cfg)["eval"]
    p = resolve_path(cfg, E["dir"]) / "eval" / "items.jsonl"
    h = sha256_file(p)
    if h != E["items_file_sha256"]:
        raise SystemExit(f"{p} hashes to {h[:16]}, not the fixed evaluation set {E['items_file_sha256'][:16]}")
    return _read_jsonl(p)


def freeze_list(cfg: dict) -> dict:
    p = resolve_path(cfg, cfg["study2"]["out_dir"]) / "freeze_list.json"
    h = sha256_file(p)
    if h != _N(cfg)["freeze_list_sha256"]:
        raise SystemExit(f"the Study 2 freeze list hashes to {h[:16]}, not {_N(cfg)['freeze_list_sha256'][:16]}")
    return read_json(p)


def orders_record(cfg: dict) -> dict:
    p = out_dir(cfg) / "orders" / "orders.json"
    if not p.exists():
        raise SystemExit("run `nm-ladder orders` first")
    return read_json(p)


# ============================================================================ GPU guard
def _nvsmi(query: str, kind: str = "gpu") -> list[list[str]]:
    from .allocation_headroom import _nvsmi as f

    return f(query, kind)


def card_uuids() -> dict[int, str]:
    from .allocation_headroom import card_uuids as f

    return f()


def guard_cards(cards: list[int]) -> dict:
    """Refuse a card that holds any Python process (one model per card)."""
    from .allocation_headroom import guard_cards as f

    return f(cards)


# ============================================================================ the worker (one card, one model)
class Card:
    def __init__(self, cfg: dict):
        import torch

        from .data.prepare import PreparedData
        from .model import build_units, load_model, load_tokenizer, tokenizer_id
        from .pool_signals import LogprobScorer
        from .pruning.masks import LiveDenseStore
        from .pruning.reload import fingerprint
        from .study2_groundwork import c4_tokens_rc

        self.cfg, self.N = cfg, _N(cfg)
        self.key = model_key(cfg)
        self.rc = s2.model_rc(cfg, self.key)
        if self.rc["pruning"]["mode"] != "nm":
            raise SystemExit("this experiment's pruning mode must be nm")
        nm = self.rc["pruning"].get("nm", {"n": 2, "m": 4})
        self.nm = (int(nm["n"]), int(nm["m"]))
        if self.nm != (2, 4):
            raise SystemExit(f"the pattern must be 2:4, not {self.nm}")
        self.fl = freeze_list(cfg)
        M = s2._M(self.rc)
        files = uf.verify_model_files(M)
        if files["files"] != self.fl["models"][self.key]["weights"]:
            raise SystemExit("the weight files differ from the Study 2 freeze list")
        self.snap = uf.snapshot_dir(M)
        self.pool, self.seed_win, _, cal_sha = s2.load_calibration(cfg, self.key)
        if cal_sha != self.fl["models"][self.key]["calibration_sha256"]:
            raise SystemExit("the calibration record differs from the Study 2 freeze list")
        _, self.ppl_windows, _ = c4_tokens_rc(self.rc)
        data = PreparedData(data_dir(self.rc), tokenizer_id(self.rc))
        self.torch = torch
        self.dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        uuid = str(getattr(props, "uuid", ""))
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        self.card = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "device_order": os.environ.get("CUDA_DEVICE_ORDER"), "name": torch.cuda.get_device_name(0),
                     "uuid": uuid, "index": None}
        for i, u in card_uuids().items():
            if u == uuid:
                self.card["index"] = i
        if self.card["index"] is None or str(self.card["index"]) != self.card["cuda_visible_devices"]:
            raise SystemExit(f"the visible card {uuid} is not card {self.card['cuda_visible_devices']}")
        t0 = time.perf_counter()
        self.model = load_model(self.rc)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = load_tokenizer(self.rc)
        self.units = build_units(self.model, "nm", self.rc["pruning"]["eligible"])
        self.numel = {u.name: int(u.numel) for u in self.units}
        self.total = int(sum(p.numel() for p in self.model.parameters()))
        self.load_seconds = time.perf_counter() - t0
        self.live = LiveDenseStore(self.units)
        self.fp0 = fingerprint(self.units)
        self.dirty = False
        t = self.rc["testing"]
        self.mbt, self.max_len = int(t.get("max_batch_tokens", 32768)), int(self.rc["model"].get("max_seq_len", 2048))
        self.scorer = LogprobScorer(self.model, self.tok, data.mmlu_fewshot, int(t.get("shots", 0)), self.max_len, self.mbt)
        self.bs = int(cfg["study2"]["calibration"]["batch_size"])
        self.rows = eval_rows(cfg)
        self.cdir = out_dir(cfg) / "check" / f"card-{uuid[:12]}"

    # ---- dense weights
    def restore(self) -> dict | None:
        from .pruning.reload import fingerprint, restore_dense

        if not self.dirty:
            return None
        r = restore_dense(self.model, self.units, self.snap)
        if fingerprint(self.units) != self.fp0:
            raise SystemExit("the restored dense weights differ from the loaded ones: stop")
        self.live.reset()
        self.dirty = False
        return r

    def batches(self):
        from .adaptive.evaluator import question_order

        E = self.N["eval"]
        out = []
        for c in CATS:
            rmap = {r["qid"]: r for r in self.rows if r["category"] == c}
            order = question_order(sorted(rmap), int(E["order_seed"]), c)
            out += [(c, i, [rmap[q] for q in order[i:i + int(E["batch"])]]) for i in range(0, len(order), int(E["batch"]))]
        return out

    def _arrays(self, scored: dict, budgets: dict) -> dict:
        rows = self.rows
        n = len(rows)
        a = {"qids": np.array([r["qid"] for r in rows]), "category": np.array([r["category"] for r in rows]),
             "answer": np.array([int(r["answer"]) for r in rows], np.int8), "correct": np.zeros(n, bool),
             "pred": np.zeros(n, np.int8), "logp": np.zeros((n, 4)), "budget": np.zeros(n, np.int64)}
        for i, r in enumerate(rows):
            v = scored[r["qid"]]
            a["correct"][i], a["pred"][i], a["logp"][i], a["budget"][i] = bool(v["correct"]), int(v["pred"]), v["logp"], budgets[r["qid"]]
        return a

    def _score(self, budgets_from: dict | None) -> tuple[dict, float]:
        """Every batch at the dense model's budget (``budgets_from``: the dense arrays); a smaller budget stops."""
        scored, budgets = {}, {}
        t0 = time.perf_counter()
        for c, i, br in self.batches():
            if budgets_from is None:
                res, b = self.scorer.score(br, self.mbt)
            else:
                b = int(budgets_from["budget"][np.flatnonzero(budgets_from["qids"] == br[0]["qid"])[0]])
                res, bc = self.scorer.score(br, b)
                if int(bc) != b:
                    raise SystemExit(f"batch {c}/{i} shrank from {b} to {bc} tokens (out of memory): stop and report")
            scored.update(res)
            budgets.update({r["qid"]: int(b) for r in br})
        self.torch.cuda.synchronize()
        return self._arrays(scored, budgets), time.perf_counter() - t0

    def _ppl(self) -> tuple[float, float]:
        from .eval.perplexity import perplexity

        t0 = time.perf_counter()
        v = perplexity(self.model, self.ppl_windows, {}, "ppl", initial_bs=4)
        return float(v), time.perf_counter() - t0

    def dense(self) -> dict:
        d = out_dir(self.cfg) / "dense"
        p = d / f"card-{self.card['uuid'][:12]}.json"
        f = d / f"card-{self.card['uuid'][:12]}.npz"
        if p.exists():
            rec = read_json(p)
            if sha256_file(f) != rec["items_sha256"]:
                raise SystemExit(f"{f} changed after it was written")
            with np.load(f, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        self.restore()
        a, sec = self._score(None)
        ppl, ppl_s = self._ppl()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"card-{self.card['uuid'][:12]}.tmp.npz"
        np.savez_compressed(tmp, **a)
        tmp.replace(f)
        acc = {c: float(a["correct"][a["category"] == c].mean()) for c in CATS}
        atomic_write_json(p, {"label": LABEL, "card": self.card, "n": len(self.rows), "set_sha256": set_sha([r["qid"] for r in self.rows]),
                              "shrunk_batches": int(sum(1 for b in a["budget"] if int(b) != self.mbt)),
                              "accuracy": acc, "ppl": ppl, "seconds": {"score": sec, "ppl": ppl_s},
                              "items_file": f.name, "items_sha256": sha256_file(f), "load_seconds": self.load_seconds,
                              "total_parameters": self.total, "prunable": sum(self.numel.values()),
                              "units": [{"name": u.name, "layer": u.layer, "kind": u.kind, "shape": list(u.weight.shape),
                                         "numel": int(u.numel)} for u in self.units], "meta": _meta()})
        return a

    # ---- 2:4 on a selection
    def prune(self, seed: int, selected: list[str]):
        from .pruning.masks import PruneState
        from .pruning.wanda import sequential_wanda

        rest = self.restore()
        st = PruneState(self.units, "nm", nm=self.nm, mask_device="cpu")
        gc.collect()
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        # the selection is given as the order itself with the whole-pattern target, so exactly these units are raised
        sequential_wanda(self.model, st, self.live, self.pool[self.seed_win[int(seed)]], 0.5, self.rc,
                         batch_size=self.bs, order=list(selected), cache_inputs=True, offload_masks=True)
        self.torch.cuda.synchronize()
        self.dirty = True
        return st, rest, time.perf_counter() - t0, int(self.torch.cuda.max_memory_allocated(self.dev))

    def mask_check(self, st, selected: list[str]) -> dict:
        sel = set(selected)
        per, zeroed, nonzero, ok = {}, 0, 0, True
        for u in self.units:
            m = st.masks[u.name]
            r = nm_check(m, u.name in sel, *self.nm)
            ok &= r["ok"]
            zeroed += r["zeros"]
            if r["zeros"]:
                nonzero += int((u.weight.detach()[~m.to(u.weight.device)] != 0).sum().item())
            per[u.name] = r["ok"]
        bad = [k for k, v in per.items() if not v]
        return {"pattern_exact": ok, "units_failing": bad[:20], "zeroed": zeroed, "masked_weights_not_zero": nonzero,
                "selected_units_with_zeros": sorted(n for n in sel if not bool(self.torch.all(st.masks[n]).item()))
                == sorted(sel)}

    # ---- A2 tasks
    def empty(self, dense: dict) -> dict:
        """No unit selected: the pruning path leaves every weight bit-identical, and the answers equal the dense ones."""
        from .pruning.reload import fingerprint

        p = self.cdir / "empty.json"
        if p.exists():
            return read_json(p)
        st, rest, prune_s, peak = self.prune(0, [])
        unchanged = fingerprint(self.units) == self.fp0
        mh = uf.mask_hash(st.masks)
        zeros = int(sum(int((~m).sum().item()) for m in st.masks.values()))
        del st
        a, sec = self._score(dense)
        r = {"label": LABEL, "card": self.card, "selected_units": 0, "zeroed": zeros, "mask_hash": mh,
             "weights_bit_identical_to_dense": unchanged,
             "identical_correct": bool(np.array_equal(a["correct"], dense["correct"])),
             "identical_pred": bool(np.array_equal(a["pred"], dense["pred"])),
             "identical_logp": bool(np.array_equal(a["logp"], dense["logp"])),
             "max_logp_difference": float(np.abs(a["logp"] - dense["logp"]).max()),
             "items_with_different_correct": int((a["correct"] != dense["correct"]).sum()),
             "seconds": {"prune": prune_s, "score": sec}, "prune_peak_bytes": peak, "meta": _meta()}
        self.cdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, r)
        return r

    def order_s(self, seed: int) -> dict:
        """Order S for one calibration seed: the existing N:M mode's rule on the dense model."""
        from .pruning.masks import PruneState
        from .pruning.profile import collect_act_sqnorm, sensitivity, zscores

        p = self.cdir / f"orderS-s{seed}.json"
        if p.exists():
            return read_json(p)
        self.restore()
        st = PruneState(self.units, "nm", nm=self.nm)
        t0 = time.perf_counter()
        act = collect_act_sqnorm(self.model, st, self.pool[self.seed_win[int(seed)]], {}, None, self.bs)
        sens = sensitivity(st, act, float(self.N["sensitivity_percentile"]))
        z = zscores(sens)
        order = order_S(z)
        del act, st
        gc.collect()
        self.torch.cuda.empty_cache()
        r = {"label": LABEL, "card": self.card, "seed": int(seed), "percentile": float(self.N["sensitivity_percentile"]),
             "order": order, "sensitivity": sens, "z": z, "seconds": time.perf_counter() - t0, "meta": _meta()}
        self.cdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, r)
        return r

    def mask(self) -> dict:
        """One 2:4 mask regenerated on each card (Order D, seed 0, the 5 % level); not scored."""
        p = self.cdir / "mask.json"
        if p.exists():
            return read_json(p)
        C = self.N["check_mask"]
        units = [(u.name, u.layer, u.kind) for u in self.units]
        sel = select(order_D(units), self.numel, float(C["level"]))
        st, rest, prune_s, peak = self.prune(int(C["seed"]), sel)
        chk = self.mask_check(st, sel)
        mh = uf.mask_hash(st.masks)
        del st
        gc.collect()
        r = {"label": LABEL, "card": self.card, "order": "D", "seed": int(C["seed"]), "level": float(C["level"]),
             "selected": sel, "mask_hash": mh, **chk, "expected_zeroed": achieved(sel, self.numel, self.total)["zeroed"],
             "prune_seconds": prune_s, "prune_peak_bytes": peak, "meta": _meta()}
        self.cdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(p, r)
        return r

    # ---- one ladder evaluation
    def evaluate(self, sp: dict, dense: dict, dense_ppl: float, plan: dict) -> dict:
        ed = out_dir(self.cfg) / "evals" / sp["id"]
        if (ed / "result.json").exists():
            return read_json(ed / "result.json")
        ed.mkdir(parents=True, exist_ok=True)
        st, rest, prune_s, peak = self.prune(int(sp["seed"]), sp["selected"])
        t1 = time.perf_counter()
        chk = self.mask_check(st, sp["selected"])
        mh = uf.mask_hash(st.masks)
        hash_s = time.perf_counter() - t1
        del st
        gc.collect()
        if not chk["pattern_exact"] or chk["masked_weights_not_zero"] or not chk["selected_units_with_zeros"] \
                or chk["zeroed"] != int(sp["achieved"]["zeroed"]):
            raise SystemExit(f"{sp['id']}: the 2:4 mask is not exact or not applied ({chk}): stop")
        mp = ed / "mask.json"
        if mp.exists():
            prior = read_json(mp)
            if prior["mask_hash"] != mh or prior["spec"] != sp:
                raise SystemExit(f"{sp['id']}: the regenerated mask {mh[:16]} differs from the persisted "
                                 f"{prior['mask_hash'][:16]}: stop")
            regenerated = True
        else:
            atomic_write_json(mp, {"label": LABEL, "spec": sp, "mask_hash": mh, **chk, "card": self.card,
                                   "prune_seconds": prune_s, "meta": _meta()})
            regenerated = False
        a, score_s = self._score(dense)
        ppl, ppl_s = self._ppl()
        if not np.array_equal(a["qids"], dense["qids"]) or not np.array_equal(a["budget"], dense["budget"]):
            raise SystemExit(f"{sp['id']}: items or batch budgets differ from the dense side")
        cats = a["category"]
        cn = counts(dense["correct"].astype(bool), a["correct"].astype(bool), cats)
        w, wc = worst_loss(cn)
        f = ed / "items.npz"
        tmp = ed / "items.tmp.npz"
        np.savez_compressed(tmp, qids=a["qids"], category=cats, answer=a["answer"], correct=a["correct"], pred=a["pred"],
                            logp=a["logp"])
        tmp.replace(f)
        r = {"label": LABEL, "id": sp["id"], "spec": sp, "card": self.card, "mask_hash": mh, **chk,
             "counts": cn, "loss_points": {c: 100 * (cn[c][1] - cn[c][2]) / cn[c][0] for c in CATS},
             "worst": w, "worst_category": wc, "cp_bounds_points": {c: [100 * x for x in v] for c, v in cp_bounds(cn, float(self.N["alpha"])).items()},
             "accuracy": {c: float(a["correct"][cats == c].mean()) for c in CATS},
             "dense_accuracy": {c: float(dense["correct"][cats == c].mean()) for c in CATS},
             "ppl": ppl, "dense_ppl": dense_ppl, "ppl_ratio": ppl / dense_ppl,
             "seconds": {"prune": prune_s, "hash_and_check": hash_s, "score": score_s, "ppl": ppl_s,
                         "restore": (rest or {}).get("seconds")},
             "prune_peak_bytes": peak, "regenerated_after_restart": regenerated, "plan": plan,
             "items_sha256": sha256_file(f), "meta": _meta()}
        atomic_write_json(ed / "result.json", r)
        return r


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
        plan = plan_record(cfg) if phase == "ladder" else None
        card = Card(cfg)
        dense = card.dense()
        dense_ppl = read_json(out_dir(cfg) / "dense" / f"card-{card.card['uuid'][:12]}.json")["ppl"]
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
            sp = msg["task"]
            t0 = time.perf_counter()
            if sp["phase"] == "check":
                k = sp["id"]
                if k == "empty":
                    r = card.empty(dense)
                    info = {"identical_correct": r["identical_correct"], "bit_identical": r["weights_bit_identical_to_dense"]}
                elif k.startswith("orderS-s"):
                    r = card.order_s(int(k.split("-s")[1]))
                    info = {"first": r["order"][:3]}
                elif k == "mask":
                    r = card.mask()
                    info = {"hash": r["mask_hash"][:16], "exact": r["pattern_exact"]}
                else:
                    raise SystemExit(f"unknown check task {k}")
                _emit({"done": k, "seconds": time.perf_counter() - t0, **info})
            else:
                r = card.evaluate(sp, dense, dense_ppl, plan)
                _emit({"done": sp["id"], "seconds": time.perf_counter() - t0, "worst": r["worst"],
                       "worst_category": r["worst_category"]})
    except SystemExit as e:
        _emit({"error": str(e)})
        return 1
    except BaseException as e:  # noqa: BLE001
        import traceback

        _emit({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 1
    return 0


# ============================================================================ the ladder's work (fixed by the orders file)
def ladder_specs(cfg: dict, orders: dict) -> dict[str, list[dict]]:
    """Per run (order, seed): its levels in ladder order, each a spec with the selected units and achieved shares."""
    N = _N(cfg)
    runs = {}
    for o in N["orders"]:
        for s in N["seeds"]:
            rec = orders["orders"][o][str(int(s))]
            seq, lv = rec["order"], rec["levels"]
            if seq_sha(seq) != rec["order_sha256"]:
                raise SystemExit(f"order {o}, seed {s}: the order does not match its hash")
            runs[f"{o}-s{int(s)}"] = [{"id": eval_id(o, s, x["level"]), "phase": "ladder", "order": o, "seed": int(s),
                                       "level": float(x["level"]), "index": i + 1, "selected": seq[: int(x["units"])],
                                       "achieved": {k: v for k, v in x.items() if k != "level"}}
                                      for i, x in enumerate(lv)]
    return runs


def eval_result(cfg: dict, eid: str) -> dict | None:
    p = out_dir(cfg) / "evals" / eid / "result.json"
    return read_json(p) if p.exists() else None


def run_status(cfg: dict, specs: list[dict]) -> dict:
    """The run's evaluated levels (a leading, contiguous part of the ladder), its worst losses, and how many levels the
    stop rule asks for."""
    N = _N(cfg)
    worst = []
    for sp in specs:
        r = eval_result(cfg, sp["id"])
        if r is None:
            break
        worst.append(float(r["worst"]))
    need = levels_needed(worst, float(N["reach_limit"]), int(N["past_reach"]), len(specs))
    return {"done": len(worst), "need": need, "worst": worst, "reach": reach_index(worst, float(N["reach_limit"]))}


class _Source:
    def __init__(self, cfg: dict, phase: str, cards: list[int]):
        self.cfg, self.phase = cfg, phase
        self.done_ids: set[str] = set()
        if phase == "check":
            self.per_card = {c: [{"id": k, "phase": "check"} for k in CHECK_TASKS] for c in cards}
            self.specs = None
        else:
            orders = orders_record(cfg)
            self.specs = ladder_specs(cfg, orders)
            self.describe = []
            for d in _N(cfg)["describe"]:
                run = self.specs[f"{_N(cfg)['orders'][0]}-s{int(d['seed'])}"]
                self.describe += [sp for sp in run if abs(sp["level"] - float(d["level"])) < 1e-12]

    def _done(self, eid: str) -> bool:
        return eid in self.done_ids or (out_dir(self.cfg) / "evals" / eid / "result.json").exists()

    def done_ids_card(self, card: int) -> set[str]:
        return {i.split(":", 1)[1] for i in self.done_ids if i.startswith(f"{card}:")}

    def next(self, card: int, in_flight: dict[int, dict | None]) -> dict | None:
        keys = {v["_key"] for v in in_flight.values() if v}
        if self.phase == "check":
            for sp in self.per_card[card]:
                if sp["id"] not in self.done_ids_card(card) and f"{card}:{sp['id']}" not in keys:
                    return {**sp, "_key": f"{card}:{sp['id']}"}
            return None
        flying_ids = {v["id"] for v in in_flight.values() if v}
        cands = []
        for ri, specs in enumerate(self.specs.values()):
            st = run_status(self.cfg, specs)
            for j in range(st["done"], certain_bound(st, int(_N(self.cfg)["past_reach"]), len(specs))):
                sp = specs[j]
                if sp["id"] not in flying_ids and not self._done(sp["id"]):
                    cands.append((j - st["done"], ri, sp))
        if cands:  # each run's next level first (fixed run order), then the level after it
            sp = min(cands, key=lambda t: (t[0], t[1]))[2]
            return {**sp, "_key": sp["id"]}
        for sp in self.describe:
            if not self._done(sp["id"]) and sp["id"] not in flying_ids:
                return {**sp, "_key": sp["id"]}
        return None

    def mark(self, key: str) -> None:
        self.done_ids.add(key)

    def complete(self, cards: list[int]) -> bool:
        if self.phase == "check":
            return all(len(self.done_ids_card(c)) == len(self.per_card[c]) for c in cards)
        for specs in self.specs.values():
            st = run_status(self.cfg, specs)
            if st["done"] < st["need"]:
                return False
        return all(self._done(sp["id"]) for sp in self.describe)


def _reader(proc, q: queue.Queue, card: int) -> None:
    for line in proc.stdout:
        if line.startswith(PROTO):
            q.put((card, json.loads(line[len(PROTO):])))
    q.put((card, {"eof": True}))


def gpu_hours(cfg: dict) -> dict:
    """Per card: the sum over launches of each worker's wall time (the last record of each launch), by phase."""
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


def run(cfg: dict, phase: str, cards: list[int], config_path: str) -> Path:
    if phase not in PHASES:
        raise SystemExit(f"--phase must be one of {PHASES}")
    od = out_dir(cfg)
    process_git()
    if phase == "ladder":
        plan_record(cfg)
        ok = set(orders_record(cfg)["check"]["cards_passed"])
        bad = [c for c in cards if card_uuids().get(c) not in ok]
        if bad:
            raise SystemExit(f"cards {bad} did not pass the A2 check")
    budget = float(_N(cfg)["budget_hours"])
    past = gpu_hours(cfg).get("total_hours", 0.0)
    if past >= budget:
        raise SystemExit(f"the GPU budget is spent: {past:.2f} of {budget:.1f} hours recorded")
    g = guard_cards(cards)
    launch = time.strftime("%Y%m%d-%H%M%S")
    (od / "logs").mkdir(parents=True, exist_ok=True)
    src = _Source(cfg, phase, cards)
    q: queue.Queue = queue.Queue()
    procs, logs, started, tasks_done = {}, {}, {}, {c: 0 for c in cards}
    for c in cards:
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(c), "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": str(REPO)}
        logs[c] = open(od / "logs" / f"{launch}_{phase}_card{c}.log", "a", encoding="utf-8")
        procs[c] = subprocess.Popen([sys.executable, "-m", "capprune", "nm-ladder", "worker", "--config", config_path,
                                     "--phase", phase], cwd=str(REPO), env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=logs[c], text=True, encoding="utf-8")
        started[c] = time.time()
        threading.Thread(target=_reader, args=(procs[c], q, c), daemon=True).start()
    acct = od / "gpu_time.jsonl"

    def account(final: bool = False):
        with open(acct, "a", encoding="utf-8") as fh:
            for c in cards:
                fh.write(json.dumps({"launch": launch, "phase": phase, "card": c, "uuid": g["cards"][c],
                                     "seconds": time.time() - started[c], "tasks_done": tasks_done[c], "final": final}) + "\n")

    in_flight: dict[int, dict | None] = {c: None for c in cards}
    ready: set[int] = set()
    error = stopped = None
    stop_file = od / "STOP"
    last_account = time.time()
    log.info("launch %s phase %s on cards %s", launch, phase, cards)
    try:
        while True:
            if stop_file.exists() and not stopped:
                stopped = True
                log.info("STOP file found: no new tasks; waiting for %s", [v["id"] for v in in_flight.values() if v] or "nothing")
            spent = past + sum(time.time() - started[c] for c in cards) / 3600
            if spent >= budget and not stopped:
                stopped = "budget"
                log.warning("the GPU budget is reached (%.2f of %.1f hours): no new tasks; waiting for %s", spent, budget,
                            [v["id"] for v in in_flight.values() if v] or "nothing")
            if stopped and len(ready) == len(cards) and all(v is None for v in in_flight.values()):
                break
            for c in sorted(ready):
                if in_flight[c] is None and not stopped:
                    sp = src.next(c, in_flight)
                    if sp is not None:
                        in_flight[c] = sp
                        procs[c].stdin.write(json.dumps({"task": {k: v for k, v in sp.items() if k != "_key"}}) + "\n")
                        procs[c].stdin.flush()
                        log.info("card %d <- %s", c, sp["id"])
            if len(ready) == len(cards) and all(v is None for v in in_flight.values()):
                if src.complete(cards):
                    break
                if not any(v for v in in_flight.values()):
                    # a run waits for nothing in flight: nothing runnable means complete; else an error
                    error = "nothing is runnable and the phase is not complete"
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
                src.mark(in_flight[c]["_key"])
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
            elif "eof" in msg:
                error = f"card {c}: the worker exited unexpectedly (see its log)"
                break
    finally:
        for c, p in procs.items():
            try:
                if p.poll() is None:
                    p.stdin.write(json.dumps({"exit": True}) + "\n")
                    p.stdin.flush()
                    p.stdin.close()
            except OSError:
                pass
        for c, p in procs.items():
            try:
                p.wait(timeout=600)
            except subprocess.TimeoutExpired:
                p.kill()
            logs[c].close()
        account(final=True)
    if error:
        raise SystemExit(error)
    if stopped == "budget":
        raise SystemExit(f"the GPU budget of {budget:.1f} hours is reached: stop and report")
    if stopped:
        log.info("stopped on request (%s): remove it and launch again to continue", stop_file)
    return od


# ============================================================================ A2 summary and the fixed orders (CPU)
def orders(cfg: dict) -> Path:
    """A2 summary across the cards, Order S per seed and Order D, each level's selection and achieved shares (A3-A5).
    Writes ``orders/orders.json`` and the repository copy ``docs/nm_ladder_orders.json`` (identical content)."""
    N = _N(cfg)
    od = out_dir(cfg)
    dense_recs = {p.stem: read_json(p) for p in sorted((od / "dense").glob("card-*.json"))}
    if not dense_recs:
        raise SystemExit("run the check phase first")
    cards = sorted(dense_recs)
    dens = {}
    for k in cards:
        with np.load(od / "dense" / f"{k}.npz", allow_pickle=False) as z:
            dens[k] = {x: z[x] for x in z.files}
    # the feasibility experiment's dense answers (read only)
    with np.load(resolve_path(cfg, N["eval"]["dir"]) / "dense.npz", allow_pickle=False) as z:
        fq, fd = [str(x) for x in z["qids"]], z["dense"].astype(bool)
    fmap = dict(zip(fq, fd))
    res = {"label": LABEL, "check": {"cards": {}, "comparison": None}}
    passed = []
    units = dense_recs[cards[0]]["units"]
    numel = {u["name"]: int(u["numel"]) for u in units}
    total = int(dense_recs[cards[0]]["total_parameters"])
    s_orders: dict[str, dict] = {}
    for k in cards:
        rec, a = dense_recs[k], dens[k]
        cd = od / "check" / k
        emp, msk = read_json(cd / "empty.json"), read_json(cd / "mask.json")
        os_ = {int(s): read_json(cd / f"orderS-s{int(s)}.json") for s in N["seeds"]}
        feas_same = sorted(fq) == sorted(str(x) for x in a["qids"])
        feas_diff = int(sum(1 for q, v in zip(a["qids"], a["correct"]) if bool(fmap.get(str(q), not v)) != bool(v)))
        c = {"uuid": rec["card"]["uuid"], "index": rec["card"]["index"], "dense_accuracy": rec["accuracy"],
             "dense_ppl": rec["ppl"], "shrunk_batches": rec["shrunk_batches"],
             "dense_equals_feasibility": feas_same and feas_diff == 0, "items_differing_from_feasibility": feas_diff,
             "empty_selection": {x: emp[x] for x in ("weights_bit_identical_to_dense", "identical_correct", "identical_pred",
                                                     "identical_logp", "items_with_different_correct", "zeroed")},
             "mask": {"hash": msk["mask_hash"], "pattern_exact": msk["pattern_exact"], "zeroed": msk["zeroed"],
                      "expected_zeroed": msk["expected_zeroed"], "masked_weights_not_zero": msk["masked_weights_not_zero"]},
             "orderS_sha256": {str(s): seq_sha(v["order"]) for s, v in os_.items()}}
        c["passed"] = bool(c["dense_equals_feasibility"] and all(emp[x] for x in ("weights_bit_identical_to_dense", "identical_correct", "identical_pred", "identical_logp"))
                           and emp["zeroed"] == 0 and msk["pattern_exact"] and msk["zeroed"] == msk["expected_zeroed"]
                           and msk["masked_weights_not_zero"] == 0 and rec["shrunk_batches"] == 0)
        res["check"]["cards"][k] = c
        for s, v in os_.items():
            s_orders.setdefault(str(s), {})[k] = v["order"]
        if c["passed"]:
            passed.append(rec["card"]["uuid"])
    if len(cards) == 2:
        a, b = (dens[k] for k in cards)
        cmp = {"identical_correct": bool(np.array_equal(a["correct"], b["correct"])),
               "identical_pred": bool(np.array_equal(a["pred"], b["pred"])),
               "identical_logp": bool(np.array_equal(a["logp"], b["logp"])),
               "max_logp_difference": float(np.abs(a["logp"] - b["logp"]).max()),
               "same_mask_hash": res["check"]["cards"][cards[0]]["mask"]["hash"] == res["check"]["cards"][cards[1]]["mask"]["hash"],
               "same_orderS": all(len(set(json.dumps(v) for v in s_orders[str(s)].values())) == 1 for s in N["seeds"])}
        res["check"]["comparison"] = cmp
        if not (cmp["identical_correct"] and cmp["identical_pred"] and cmp["same_mask_hash"] and cmp["same_orderS"]):
            passed = []
            res["check"]["note"] = "the cards disagree: stop"
    res["check"]["cards_passed"] = passed
    if not passed:
        atomic_write_json(od / "orders" / "check_failed.json", res)
        raise SystemExit("no card passed the A2 check: stop")
    # the orders and each level's selection
    names = [(u["name"], u["layer"], u["kind"]) for u in units]
    od_order = order_D(names)
    res["model"] = {"key": model_key(cfg), "total_parameters": total, "prunable": sum(numel.values()),
                    "prunable_share_of_all": sum(numel.values()) / total, "units": len(units),
                    "unit_sizes": {k: int(next(u["numel"] for u in units if u["kind"] == k)) for k in KINDS}}
    res["levels"] = [float(x) for x in N["levels"]]
    res["orders"] = {}
    for o in N["orders"]:
        res["orders"][o] = {}
        for s in N["seeds"]:
            seq = od_order if o == "D" else next(iter(s_orders[str(int(s))].values()))
            lv = []
            for x in N["levels"]:
                sel = select(seq, numel, float(x))
                if sel != seq[: len(sel)]:
                    raise SystemExit("a selection is not a prefix of its order")
                lv.append({"level": float(x), **achieved(sel, numel, total)})
            res["orders"][o][str(int(s))] = {"order": seq, "order_sha256": seq_sha(seq), "levels": lv}
    # the reading in ladder levels (A5)
    R = N["reading"]
    res["reading_rule"] = {"go_level": float(R["go_level"]), "nogo_below_level": float(R["nogo_below_level"]),
                           "seeds_needed": int(R["seeds_needed"]), "reach_limit": float(N["reach_limit"]),
                           "past_reach": int(N["past_reach"])}
    atomic_write_json(od / "orders" / "orders.json", res)
    rp = resolve_path(cfg, N["orders_file"])
    rp.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    atomic_write_json(od / "orders" / "orders.json", json.loads(rp.read_text(encoding="utf-8")))
    return rp


# ============================================================================ the analysis (CPU)
def analyze(cfg: dict) -> Path:
    from .utils.io import atomic_write_text

    N = _N(cfg)
    od = out_dir(cfg)
    O = orders_record(cfg)
    specs = ladder_specs(cfg, O)
    limit = float(N["reach_limit"])
    out = {"label": LABEL, "runs": {}, "orders": {}, "references": N["references"], "reading_rule": O["reading_rule"],
           "model": O["model"]}
    for run_key, sps in specs.items():
        st = run_status(cfg, sps)
        rows = []
        for sp in sps[: st["done"]]:
            r = eval_result(cfg, sp["id"])
            rows.append({"id": sp["id"], "level": sp["level"], "index": sp["index"], **sp["achieved"],
                         "loss_points": r["loss_points"], "counts": r["counts"], "cp_bounds_points": r["cp_bounds_points"],
                         "worst_points": 100 * r["worst"], "worst_category": r["worst_category"], "ppl": r["ppl"],
                         "ppl_ratio": r["ppl_ratio"], "card": r["card"]["index"], "card_uuid": r["card"]["uuid"],
                         "mask_hash": r["mask_hash"], "seconds": r["seconds"]})
        R = st["reach"]
        reach_sp = sps[R - 1] if R else None
        out["runs"][run_key] = {"order": sps[0]["order"], "seed": sps[0]["seed"], "levels_scored": st["done"],
                                "levels_needed": st["need"], "complete": st["done"] >= st["need"],
                                "reach_index": R, "reach_level": reach_sp["level"] if reach_sp else 0.0,
                                "reach_achieved": reach_sp["achieved"] if reach_sp else None,
                                "reach_units": reach_sp["selected"] if reach_sp else [],
                                "first_over": sps[R]["level"] if R < st["done"] else None, "levels": rows}
    describe = []
    for d in N["describe"]:
        eid = eval_id(N["orders"][0], int(d["seed"]), float(d["level"]))
        r = eval_result(cfg, eid)
        if r:
            describe.append({"id": eid, "seed": int(d["seed"]), "level": float(d["level"]), "loss_points": r["loss_points"],
                             "worst_points": 100 * r["worst"], "worst_category": r["worst_category"],
                             "cp_bounds_points": r["cp_bounds_points"], "ppl_ratio": r["ppl_ratio"],
                             "achieved": r["spec"]["achieved"], "card": r["card"]["index"]})
    out["describe"] = describe
    RR = O["reading_rule"]
    for o in N["orders"]:
        lv = [out["runs"][f"{o}-s{int(s)}"]["reach_level"] for s in N["seeds"]]
        out["orders"][o] = {"reach_levels": lv, "median_reach_level": statistics.median(lv),
                            "reading": reading(lv, RR["go_level"], RR["nogo_below_level"], RR["seeds_needed"]),
                            "complete": all(out["runs"][f"{o}-s{int(s)}"]["complete"] for s in N["seeds"])}
    med = {o: out["orders"][o]["median_reach_level"] for o in N["orders"]}
    best = max(med.values())
    better = [o for o in N["orders"] if med[o] == best]
    out["better_order"] = better
    out["reading"] = out["orders"][better[0]]["reading"]
    out["readings_agree_on_tie"] = len({out["orders"][o]["reading"] for o in better}) == 1
    out["gpu_hours"] = gpu_hours(cfg)
    out["meta"] = _meta()
    atomic_write_json(od / "analysis" / "analysis.json", out)
    atomic_write_text(od / "analysis" / "analysis.md", render(out))
    return od / "analysis" / "analysis.md"


def render(A: dict) -> str:
    L = ["# Partial 2:4 ladder on Qwen3-8B: analysis", "", f"**{A['label']}**", "",
         f"Reading: **{A['reading']}** (better order by median reach: {', '.join(A['better_order'])}).", "",
         "| order | seed | reach level | under 2:4 (prunable) | zeroed, share of all | first over 2 points |", "|---|---|---|---|---|---|"]
    for k, r in A["runs"].items():
        a = r["reach_achieved"] or {}
        L.append(f"| {r['order']} | {r['seed']} | {100 * r['reach_level']:g} % | "
                 f"{100 * a.get('share_of_prunable_under_pattern', 0):.2f} % | {100 * a.get('zeroed_share_of_all', 0):.2f} % | "
                 f"{'' if r['first_over'] is None else f'{100 * r['first_over']:g} %'} |")
    for k, r in A["runs"].items():
        L += ["", f"## {k}", "", "| level | under 2:4 | zeroed (all) | worst | STEM | Humanities | Social Sciences | Other | ppl ratio | card |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for x in r["levels"]:
            L.append(f"| {100 * x['level']:g} % | {100 * x['share_of_prunable_under_pattern']:.2f} % | {100 * x['zeroed_share_of_all']:.2f} % | "
                     f"{x['worst_points']:+.2f} ({x['worst_category']}) | " + " | ".join(
                         f"{x['loss_points'][c]:+.2f} [{x['cp_bounds_points'][c][0]:+.2f}, {x['cp_bounds_points'][c][1]:+.2f}]" for c in CATS)
                     + f" | {x['ppl_ratio']:.3f} | {x['card']} |")
    return "\n".join(L) + "\n"
