"""Allocation headroom search (Stage 0): EXPLORATORY (docs/allocation_headroom_plan.md). Nothing here is certified.

Question: with the same number of weights zeroed, can a non-uniform spread of unstructured Wanda across layers and
matrix types lose less per-category accuracy than the uniform spread of Study 2? Qwen3-4B, pinned as in Study 2. Only
items outside its sealed set are used: the registered screening pool. It is checked by file hash and by its gate,
probe and hold-out ID sets against ``registration.json``. No file in ``sealed/`` is opened (the user's decision,
2026-12-06). The pool is split into a SEARCH half and a GATE half.

``capprune allocation <phase>``:

* ``split``          (CPU) A1: the two halves, stratified by category, source and subject; their ID hashes.
* ``run --phase P``  (GPU driver) one worker process per card, each pinned with ``CUDA_VISIBLE_DEVICES``, each holding
                     one copy of the model. Phases: check (A2 and the two-card check), reference (A3), fixed (B2),
                     search (B3), rescore (B4) and gate (C). Every evaluation is persisted when it finishes, keyed by
                     its id; a restart continues the same fixed sequence.
* ``attainability``  (CPU) A4: the paired-bootstrap standard error of D on the SEARCH half.
* ``select``         (CPU) B4: the selected allocation and its hash.
* ``analyze``        (CPU) C: the verdict and the descriptive tables.
* ``worker``         (internal) one card's worker, driven over stdin and stdout by ``run``.

The pruning path is Study 2's (cached Wanda, the published per-row floor count, every linear of every block). The only
change is a ratio per matrix in place of one ratio (``pruning/wanda.py``). With every ratio at the uniform level it must
give the frozen Study 2 mask hashes (A2).
"""
from __future__ import annotations

import copy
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
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import study2 as s2
from . import unstructured_feasibility as uf
from .config import data_dir, resolve_path
from .confirmatory import CATS, _git, _read_jsonl, _write_jsonl, set_sha
from .utils.io import atomic_write_json, atomic_write_text, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("allocation")
LABEL = "EXPLORATORY"
REPO = Path(__file__).resolve().parents[1]
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_KINDS = KINDS[:4]
N_KNOTS = 6
DIM = N_KNOTS + len(KINDS)
PROTO = "@@ALLOC@@ "
HALVES = ("search", "gate")
FIXED_NAMES = ("owl", "ramp_up_5", "ramp_down_5", "ramp_up_10", "ramp_down_10", "attn_up_5", "attn_down_5")
PHASES = ("check", "reference", "fixed", "search", "rescore", "gate")


def _A(cfg: dict) -> dict:
    return cfg["allocation"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _A(cfg)["out_dir"])


def model_key(cfg: dict) -> str:
    return str(_A(cfg)["model"])


def rc_of(cfg: dict) -> dict:
    return s2.model_rc(cfg, model_key(cfg))


_CODE_FILES = ("capprune/allocation_headroom.py", "capprune/allocation_analysis.py", "capprune/allocation_partd.py",
               "capprune/pruning/wanda.py", "capprune/pool_signals.py", "capprune/study2.py")
_PROCESS_GIT: dict = {}


def process_git() -> dict:
    """The commit, tree state and code-file hashes when this process first asked: the code it loaded (a later edit of the
    working tree, e.g. a document written while a launch runs, does not change what a running process executes)."""
    if not _PROCESS_GIT:
        _PROCESS_GIT.update({"commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
                             "code_sha256": {f: sha256_file(REPO / f)[:16] for f in _CODE_FILES if (REPO / f).exists()},
                             "at": time.time()})
    return dict(_PROCESS_GIT)


def _meta() -> dict:
    """``unstructured_feasibility._meta``, safe in the driver and the CPU phases (no card visible there). ``commit`` and
    ``clean_tree`` are this process's at its start (``process_git``); ``tree_now`` is the state at writing."""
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


def lname(x: float) -> str:
    return f"{100 * float(x):.1f}"


# ============================================================================ the plan and the selection (refusals)
def plan_record(cfg: dict) -> dict:
    """The plan must be committed and unchanged before any search trial, any rescoring, the gate and Part D."""
    pf = resolve_path(cfg, _A(cfg)["plan_file"])
    rel = pf.resolve().relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"commit {rel} (unchanged) first: no search trial and no Part D step before the plan")
    return {"plan": rel, "plan_commit": commit, "plan_sha256": sha256_file(pf)}


def selection_repo_path(cfg: dict) -> Path:
    return resolve_path(cfg, _A(cfg)["selection_file"])


def selection_record(cfg: dict) -> dict:
    """The selection must be committed unchanged and equal to the run's ``selection.json`` before the GATE half."""
    p = selection_repo_path(cfg)
    rel = p.resolve().relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    if not p.exists() or not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"commit {rel} (unchanged) first: the GATE half is read only after the selection is frozen")
    run_p = out_dir(cfg) / "selection" / "selection.json"
    if not run_p.exists() or read_json(run_p) != read_json(p):
        raise SystemExit(f"{rel} differs from {run_p}")
    sel = read_json(p)
    if sel["selected"]["name"] == "uniform":
        raise SystemExit("the selected allocation is uniform: the verdict is NO-GO and the GATE half stays unread (B5)")
    return {"selection": rel, "selection_commit": commit, "selection_sha256": sha256_file(p), "selection_body": sel}


# ============================================================================ A1: the items outside the sealed set
def screening_pool(cfg: dict) -> tuple[list[dict], dict]:
    """Qwen3-4B's items outside its sealed set, by ID, without opening ``sealed/``. The registration (outside
    ``sealed/``, hash-pinned) gives the screening pool's file hash and the ID-set hashes of its three registered parts
    (gate, probe, hold-out), which were checked disjoint from the sealed IDs when the set was sealed. Here the pool file
    must match its hash, the existing split (``gradient_live.screening_split``, without its sealed-ID overlap step) must
    reproduce the three ID-set hashes, and the three parts must make up the whole pool."""
    from .data.prepare import PreparedData
    from .gradient_live import qid_set_sha, screening_split
    from .model import tokenizer_id

    A = _A(cfg)
    rc = rc_of(cfg)
    reg_p = s2.registration_path(rc)
    reg_sha = sha256_file(reg_p)
    if reg_sha != A["registration_sha256"]:
        raise SystemExit(f"{reg_p} hashes to {reg_sha[:16]}, not the pinned {A['registration_sha256'][:16]}")
    reg = read_json(reg_p)
    pool_p = Path(reg["files"]["screening_pool"]["path"])
    if pool_p.resolve() != (data_dir(rc) / "mmlu_probe.jsonl").resolve():
        raise SystemExit(f"the registered screening pool {pool_p} is not the prepared data folder's")
    if sha256_file(pool_p) != reg["files"]["screening_pool"]["sha256"]:
        raise SystemExit(f"{pool_p} changed after the registration")
    rc2 = copy.deepcopy(rc)
    rs = rc2.setdefault("ranked_search", {})
    rs.pop("sealed_confirmation", None)  # the overlap step reads sealed/confirmation_qids.json: not here
    rs.pop("split_registration", None)   # its comparison includes the sealed set's hash: done below without it
    if "sealed" in json.dumps(rs):
        raise SystemExit("a sealed/ path is still in the split settings")
    data = PreparedData(data_dir(rc), tokenizer_id(rc))
    sp = screening_split(rc2, data)
    got = {k: qid_set_sha(sp[k]) for k in ("gate", "probe", "holdout")}
    bad = {k: (got[k][:12], reg["sets"][k]["sha256"][:12]) for k in got if got[k] != reg["sets"][k]["sha256"]}
    if bad:
        raise SystemExit(f"the screening pool's parts differ from the registration: {bad}")
    rows = list(data.mmlu_probe)
    ids = [r["qid"] for r in rows]
    parts = set().union(*({r["qid"] for r in sp[k]} for k in ("gate", "probe", "holdout")))
    if len(set(ids)) != len(ids) or set(ids) != parts:
        raise SystemExit("the screening pool is not exactly gate + probe + hold-out")
    want = {c: sum(int(reg["sets"][s]["per_category"][c]) for s in ("gate", "probe", "holdout")) for c in CATS}
    have = {c: sum(1 for r in rows if r["category"] == c) for c in CATS}
    if want != have:
        raise SystemExit(f"per-category counts {have} differ from the registration's {want}")
    info = {"registration": str(reg_p), "registration_sha256": reg_sha, "pool_file": str(pool_p),
            "pool_sha256": reg["files"]["screening_pool"]["sha256"], "parts_sha256": got, "parts_verified": True,
            "items": len(rows), "per_category": have, "sealed_folder_opened": False,
            "sealed_items_excluded_by": "registration ID-set hashes of gate, probe and hold-out (checked disjoint from "
                                        "the sealed IDs at sealing); sealed/ not opened"}
    return rows, info


def stratified_halves(rows: list[dict], seed: int) -> tuple[list[dict], list[dict], dict]:
    """Per (category, source, subject) cell: the items sorted by qid and permuted with
    ``default_rng([seed, crc32("category|source|subject")])``; the first half to SEARCH, the next to GATE. An odd cell's
    last item goes alternately to SEARCH and GATE, cell by cell in sorted order within each category (SEARCH first).
    Independent of the input order."""
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault((r["category"], r["source"], r["subject"]), []).append(r)
    search, gate = [], []
    turn = {c: 0 for c in CATS}
    for key in sorted(cells):
        items = sorted(cells[key], key=lambda r: r["qid"])
        rng = np.random.default_rng([int(seed), zlib.crc32("|".join(key).encode("utf-8"))])
        perm = [items[i] for i in rng.permutation(len(items))]
        h = len(perm) // 2
        s_part, g_part = perm[:h], perm[h:2 * h]
        if len(perm) % 2:
            (s_part if turn[key[0]] % 2 == 0 else g_part).append(perm[-1])
            turn[key[0]] += 1
        search += s_part
        gate += g_part

    def order(r):
        return (CATS.index(r["category"]), r["qid"])

    search, gate = sorted(search, key=order), sorted(gate, key=order)
    info = {"cells": len(cells), "odd_cells": int(sum(turn.values()))}
    return search, gate, info


def _counts(rows: list[dict], field: str) -> dict:
    out: dict = {}
    for r in rows:
        out[r[field]] = out.get(r[field], 0) + 1
    return dict(sorted(out.items()))


def split(cfg: dict) -> Path:
    A = _A(cfg)
    od = out_dir(cfg) / "split"
    if (od / "split.json").exists():
        raise SystemExit(f"{od / 'split.json'} exists: the halves are fixed")
    rows, info = screening_pool(cfg)
    search, gate, sinfo = stratified_halves(rows, int(A["split"]["seed"]))
    if {r["qid"] for r in search} & {r["qid"] for r in gate} or len(search) + len(gate) != len(rows):
        raise SystemExit("the halves overlap or do not cover the pool")
    res = {"label": LABEL, "model": model_key(cfg), "pool": info, "seed": int(A["split"]["seed"]), **sinfo,
           "rule": stratified_halves.__doc__.strip(), "halves": {}}
    for name, part in (("search", search), ("gate", gate)):
        _write_jsonl(od / f"{name}_items.jsonl", part)
        res["halves"][name] = {"n": len(part), "qid_sha256": set_sha(r["qid"] for r in part),
                               "items_file_sha256": sha256_file(od / f"{name}_items.jsonl"),
                               "per_category": {c: sum(1 for r in part if r["category"] == c) for c in CATS},
                               "per_source": _counts(part, "source"),
                               "per_category_source": {c: _counts([r for r in part if r["category"] == c], "source") for c in CATS},
                               "subjects": len({(r["category"], r["subject"]) for r in part})}
    res["meta"] = _meta()
    atomic_write_json(od / "split.json", res)
    return od / "split.json"


def load_half(cfg: dict, half: str, gate_allowed: bool = False) -> list[dict]:
    if half not in HALVES:
        raise ValueError(half)
    if half == "gate" and not gate_allowed:
        raise SystemExit("the GATE half is read only by the gate phase, after the selection is committed")
    od = out_dir(cfg) / "split"
    sp = read_json(od / "split.json")
    p = od / f"{half}_items.jsonl"
    if sha256_file(p) != sp["halves"][half]["items_file_sha256"]:
        raise SystemExit(f"{p} changed after the split")
    rows = _read_jsonl(p)
    if set_sha(r["qid"] for r in rows) != sp["halves"][half]["qid_sha256"]:
        raise SystemExit(f"{p}: the ID hash differs from the split record")
    return rows


# ============================================================================ the allocation family (pure, CPU-tested)
@dataclass(frozen=True)
class Shape:
    name: str
    layer: int
    kind: str
    rows: int
    cols: int


def knot_positions(n_layers: int) -> np.ndarray:
    return np.linspace(0.0, n_layers - 1.0, N_KNOTS)


def depth_offsets(knots, n_layers: int) -> np.ndarray:
    """The depth profile: the six knot values at evenly spaced layers (first to last), linearly interpolated."""
    return np.interp(np.arange(n_layers, dtype=float), knot_positions(n_layers), np.asarray(knots, float))


def canonical(theta) -> np.ndarray:
    """The 13 settings with the knots centred and the type offsets centred (unweighted means). A constant added to
    every knot, or to every type offset, is removed by the shift to the uniform count, so the canonical form drops it."""
    t = np.asarray(theta, float).copy()
    if t.shape != (DIM,):
        raise ValueError(f"expected {DIM} settings, got {t.shape}")
    t[:N_KNOTS] -= t[:N_KNOTS].mean()
    t[N_KNOTS:] -= t[N_KNOTS:].mean()
    return t


def family_offsets(theta, shapes: list[Shape], n_layers: int) -> dict[str, float]:
    t = np.asarray(theta, float)
    d = depth_offsets(t[:N_KNOTS], n_layers)
    tk = dict(zip(KINDS, t[N_KNOTS:]))
    return {s.name: float(d[s.layer] + tk[s.kind]) for s in shapes}


def fixed_theta(name: str) -> np.ndarray:
    """B2's candidates in the family (the user's reading, 2026-12-06: offsets at the ends). ramp_up_A: the depth offset
    runs linearly from -A at the first layer to +A at the last (more pruning deeper); ramp_down_A the reverse.
    attn_up_5: the attention matrices (q, k, v, o) at +5 points, the MLP matrices at 0; attn_down_5: -5."""
    t = np.zeros(DIM)
    if name == "uniform":
        return t
    m = re.fullmatch(r"ramp_(up|down)_(\d+)", name)
    if m:
        a = int(m.group(2)) / 100
        t[:N_KNOTS] = (1 if m.group(1) == "up" else -1) * np.linspace(-a, a, N_KNOTS)
        return canonical(t)
    m = re.fullmatch(r"attn_(up|down)_5", name)
    if m:
        t[N_KNOTS:N_KNOTS + len(ATTN_KINDS)] = 0.05 if m.group(1) == "up" else -0.05
        return canonical(t)
    raise ValueError(f"{name} is not a family candidate")


def uniform_count(shapes: list[Shape], level: float) -> int:
    """Study 2's count: rows x int(cols x level) per matrix (the published floor)."""
    return int(sum(s.rows * int(s.cols * float(level)) for s in shapes))


def exact_allocation(offsets: dict[str, float], shapes: list[Shape], base: float, bounds=(0.05, 0.65),
                     tol_frac: float = 1e-4) -> dict:
    """Per matrix: ratio = base + offset + c, kept within ``bounds``; per row int(cols x ratio) weights (floor). The
    shift c makes the total zeroed count equal uniform ``base``'s: c = 0 if that is already exact; otherwise the largest
    c whose total does not exceed it (bisection), then the matrices that rise at the next step of c get one more weight
    per row, in layer-then-type order, while that brings the total closer. The result must be within ``tol_frac`` of the
    prunable weights. Returns per-matrix counts ``k`` and the ratios handed to Wanda, (k + 0.5) / cols, which give
    exactly k per row."""
    lo, hi = float(bounds[0]), float(bounds[1])
    order = sorted(range(len(shapes)), key=lambda i: (shapes[i].layer, KINDS.index(shapes[i].kind)))
    off = np.array([float(offsets[s.name]) for s in shapes])
    rows = np.array([s.rows for s in shapes], dtype=np.int64)
    cols = np.array([s.cols for s in shapes], dtype=np.int64)
    prunable = int((rows * cols).sum())
    target = uniform_count(shapes, base)
    tol = float(tol_frac) * prunable

    def ks(c: float) -> np.ndarray:
        r = np.clip(float(base) + off + float(c), lo, hi)
        return np.floor(cols * r).astype(np.int64)

    def total(k: np.ndarray) -> int:
        return int((rows * k).sum())

    k0 = ks(0.0)
    adjusted = 0
    if total(k0) == target:
        c, k = 0.0, k0
    else:
        a, b = -1.0, 1.0
        if not total(ks(a)) <= target <= total(ks(b)):
            raise ValueError("the target count cannot be reached within the bounds")
        for _ in range(200):
            m = (a + b) / 2
            if total(ks(m)) <= target:
                a = m
            else:
                b = m
        c, k = a, ks(a).copy()
        kb = ks(b)
        deficit = target - total(k)
        for i in order:
            if deficit == 0:
                break
            if kb[i] > k[i] and (k[i] + 1) <= math.floor(cols[i] * hi) and abs(deficit - rows[i]) < abs(deficit):
                k[i] += 1
                deficit -= int(rows[i])
                adjusted += 1
    achieved = total(k)
    if abs(achieved - target) > tol:
        raise ValueError(f"achieved {achieved} zeroed weights, target {target} +- {tol:.0f}")
    ratio = k / cols
    by_kind = {kd: float(sum(rows[i] * k[i] for i in range(len(shapes)) if shapes[i].kind == kd)
                         / sum(rows[i] * cols[i] for i in range(len(shapes)) if shapes[i].kind == kd)) for kd in KINDS}
    layers = sorted({s.layer for s in shapes})
    by_layer = [float(sum(rows[i] * k[i] for i in range(len(shapes)) if shapes[i].layer == L)
                      / sum(rows[i] * cols[i] for i in range(len(shapes)) if shapes[i].layer == L)) for L in layers]
    raw = float(base) + off + c
    return {"base": float(base), "target": target, "achieved": achieved, "deviation": achieved - target,
            "tolerance": tol, "prunable": prunable, "shift": float(c), "adjusted_matrices": adjusted,
            "clipped_low": int((raw < lo).sum()), "clipped_high": int((raw > hi).sum()),
            "k": {s.name: int(k[i]) for i, s in enumerate(shapes)},
            "wanda_ratio": {s.name: (int(k[i]) + 0.5) / int(cols[i]) for i, s in enumerate(shapes)},
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()), "by_kind": by_kind, "by_layer": by_layer}


# ============================================================================ OWL (Yin et al., ICML 2024; official code)
def owl_layer_sparsity(outlier_ratios, target: float, lamda: float) -> np.ndarray:
    """``lib/prune_all.py::prune_wanda_outlier`` (luuyin/OWL), verbatim in numpy:
    all_layer_ratio = (r - min) * (1 / (max - min) * Lamda * 2); all_layer_ratio = all_layer_ratio - mean + (1 - S);
    layer sparsity = 1 - all_layer_ratio, set to 0.01 if <= 0. More outliers -> less pruning."""
    a = np.asarray(outlier_ratios, float)
    a = (a - a.min()) * (1 / (a.max() - a.min()) * float(lamda) * 2)
    a = a - np.mean(a) + (1 - float(target))
    s = 1 - a
    return np.where(s <= 0, 0.01, s)


def outlier_ratio(metric, hyper_m: float) -> float:
    """``check_outlier_mean``: the percentage of entries above hyper_m x the mean of the block's concatenated metric."""
    thr = metric.mean() * float(hyper_m)
    return float((metric > thr).sum().item()) / metric.numel() * 100


def owl_outlier_ratios(model, units, calib, batch_size: int, hyper_m: float) -> list[float]:
    """Per block: |W| x sqrt(sum of squared inputs) over every linear of the block, concatenated, on the DENSE model
    (the calibration activations pass through dense blocks, as in the official code's first loop)."""
    import torch

    from .model import decoder_layers
    from .pruning.wanda import _stat_hooks, capture_layer_inputs

    with torch.no_grad():
        layers = decoder_layers(model)
        dev = next(model.parameters()).device
        by_layer: dict[int, list] = {}
        for u in units:
            by_layer.setdefault(u.layer, []).append(u)
        cached = capture_layer_inputs(model, calib, batch_size)
        xs = [x for x, _ in cached]
        kws = [kw for _, kw in cached]
        del cached
        out = []
        for li, layer in enumerate(layers):
            us = by_layer.get(li, [])
            sq, hooks = _stat_hooks(us, "unstructured", dev)
            try:
                for b in range(len(xs)):
                    o = layer(xs[b], **kws[b])
                    xs[b] = o[0] if isinstance(o, tuple) else o
            finally:
                for h in hooks:
                    h.remove()
            metric = torch.cat([(u.weight.detach().abs().float() * sq[u.name].clamp_min(0).sqrt()[None, :]).flatten()
                                for u in us])
            out.append(outlier_ratio(metric, hyper_m))
            del metric, sq
        return out


# ============================================================================ the search (pure, CPU-tested)
def lhs(n: int, dim: int, rng) -> np.ndarray:
    """Latin hypercube in [0, 1]^dim: per dimension a random permutation of the n strata plus a uniform jitter."""
    strata = np.stack([rng.permutation(n) for _ in range(dim)], axis=1)
    return (strata + rng.random((n, dim))) / n


def plan_batches(S: dict, fixed: list[dict], done: dict[int, float]) -> list[dict]:
    """The proposals of every batch up to the first incomplete one (two trials per batch). A batch's proposals depend
    only on the family's fixed candidates and the results of earlier, complete batches, never on a half-finished one,
    so the sequence does not depend on which card finishes first.

    * Trials 1..init (batches 1..init/2): a Latin hypercube in [-init_box, init_box]^13, drawn once with
      ``default_rng([seed, 0])``, canonical.
    * Then a (1+2) evolution strategy with mirrored sampling: the parent is the best setting so far (lowest objective
      over the fixed family candidates and every completed trial; ties to the earlier); z ~ N(0, I) from
      ``default_rng([seed, batch])``, canonical; the two trials are canonical(clip(parent +- sigma z, -box, box)).
      After each such batch sigma is multiplied by ``up`` if a trial beat the parent, else by up^(-1/4) (the 1/5 rule),
      kept within [sigma_min, sigma_max].

    ``fixed``: [{"name", "theta", "objective"}] in listing order; ``done``: trial number -> objective."""
    n_trials, n_init = int(S["trials"]), int(S["init_trials"])
    if n_trials % 2 or n_init % 2 or n_init > n_trials:
        raise ValueError("trials and init_trials must be even, init_trials <= trials")
    seed, box, ibox = int(S["seed"]), float(S["box"]), float(S["init_box"])
    init = [canonical(-ibox + 2 * ibox * u) for u in lhs(n_init, DIM, np.random.default_rng([seed, 0]))]
    sigma = float(S["sigma0"])
    up, smin, smax = float(S["sigma_up"]), float(S["sigma_min"]), float(S["sigma_max"])
    hist = [(float(f["objective"]), i, f["name"], canonical(f["theta"])) for i, f in enumerate(fixed)]
    out = []
    for k in range(1, n_trials // 2 + 1):
        trials = (2 * k - 1, 2 * k)
        if trials[1] <= n_init:
            thetas = [init[trials[0] - 1], init[trials[1] - 1]]
            stage, parent, pobj = "lhs", None, None
        else:
            if not hist:
                raise ValueError("the evolution strategy needs at least one evaluated setting")
            pobj, _, parent, ptheta = min(hist, key=lambda h: (h[0], h[1]))
            z = canonical(np.random.default_rng([seed, k]).standard_normal(DIM))
            thetas = [canonical(np.clip(ptheta + sgn * sigma * z, -box, box)) for sgn in (1.0, -1.0)]
            stage = "es"
        for t, th in zip(trials, thetas):
            out.append({"trial": t, "batch": k, "stage": stage, "theta": [float(x) for x in th], "parent": parent,
                        "parent_objective": pobj, "sigma": sigma if stage == "es" else None})
        if not all(t in done for t in trials):
            break
        objs = [float(done[t]) for t in trials]
        if stage == "es":
            sigma = float(np.clip(sigma * (up if min(objs) < pobj else up ** -0.25), smin, smax))
        hist += [(objs[j], 1000 + trials[j], f"T{trials[j]:03d}", np.asarray(thetas[j])) for j in range(2)]
    return out


# ============================================================================ losses and the bootstrap (pure)
def soft_correct(logp: np.ndarray, answer: np.ndarray) -> np.ndarray:
    """The probability on the correct letter, renormalised over the four letters."""
    lp = np.asarray(logp, float)
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return p[np.arange(len(answer)), np.asarray(answer, int)]


def category_losses(dense_vals: np.ndarray, cand_vals: np.ndarray, cats: np.ndarray) -> dict[str, float]:
    return {c: float(dense_vals[cats == c].mean() - cand_vals[cats == c].mean()) for c in CATS}


def worst(losses: dict[str, float]) -> tuple[float, str]:
    c = max(CATS, key=lambda x: (losses[x], -CATS.index(x)))
    return float(losses[c]), c


def seed_mean_worst(per_seed: list[dict[str, float]]) -> tuple[float, str, dict]:
    """Worst-category loss after averaging each category's loss over the seeds."""
    m = {c: float(np.mean([d[c] for d in per_seed])) for c in CATS}
    w, c = worst(m)
    return w, c, m


def bootstrap_D(cats: np.ndarray, ref_loss: list[np.ndarray], sel_loss: list[np.ndarray], resamples: int, seed: int,
                stat: str = "worst") -> dict:
    """D = worst-category loss of ``ref`` minus that of ``sel`` (each: category losses averaged over the seeds, then the
    largest category; ``stat="avg4"``: the mean of the four categories instead); positive = ``sel`` better. Paired
    bootstrap: items resampled with replacement within each category, the same items for every model and seed.
    ``ref_loss``/``sel_loss``: per seed, the per-item loss (dense value minus pruned value: correctness or soft
    probability), aligned with ``cats``."""
    rng = np.random.default_rng(int(seed))
    S = len(ref_loss)
    lref = np.zeros((resamples, len(CATS), S))
    lsel = np.zeros((resamples, len(CATS), S))
    for j, c in enumerate(CATS):
        idx = np.flatnonzero(cats == c)
        for lo_ in range(0, resamples, 1000):  # chunks keep the index matrix small
            n = min(1000, resamples - lo_)
            draw = idx[rng.integers(0, len(idx), size=(n, len(idx)))]
            for s in range(S):
                lref[lo_:lo_ + n, j, s] = ref_loss[s][draw].mean(axis=1)
                lsel[lo_:lo_ + n, j, s] = sel_loss[s][draw].mean(axis=1)
    red = (lambda x: x.max(axis=1)) if stat == "worst" else (lambda x: x.mean(axis=1))
    Db = red(lref.mean(axis=2)) - red(lsel.mean(axis=2))

    def obs(v):
        return [{c: float(v[s][cats == c].mean()) for c in CATS} for s in range(S)]

    def stat_of(d):
        return worst(d)[0] if stat == "worst" else float(np.mean(list(d.values())))

    wr, cr, mr = seed_mean_worst(obs(ref_loss))
    ws, cs, ms = seed_mean_worst(obs(sel_loss))
    if stat != "worst":
        wr, ws = stat_of(mr), stat_of(ms)
    per_seed = [stat_of(obs(ref_loss)[s]) - stat_of(obs(sel_loss)[s]) for s in range(S)]
    lo, hi = np.quantile(Db, [0.025, 0.975])
    return {"stat": stat, "D": wr - ws, "ref": wr, "ref_worst_category": cr if stat == "worst" else None, "sel": ws,
            "sel_worst_category": cs if stat == "worst" else None, "ref_category_losses": mr, "sel_category_losses": ms,
            "D_per_seed": per_seed, "se": float(Db.std(ddof=1)), "ci95": [float(lo), float(hi)],
            "resamples": int(resamples), "seed": int(seed)}


def verdict(b: dict, go_min: float = 0.01, nogo_upper: float = 0.01) -> str:
    """Checked in this order. GO: D >= 1 point, D > 0 in each seed, the interval's lower end above 0. NO-GO: the
    interval's upper end below 1 point. INCONCLUSIVE: anything else."""
    if b["D"] >= go_min - 1e-12 and all(d > 0 for d in b["D_per_seed"]) and b["ci95"][0] > 0:
        return "GO"
    if b["ci95"][1] < nogo_upper:
        return "NO-GO"
    return "INCONCLUSIVE"


# ============================================================================ evaluation specs and records
def spec(eid: str, half: str, seed: int, kind: str, base: float, theta=None, phase: str = "", **extra) -> dict:
    if kind not in ("uniform", "family", "owl"):
        raise ValueError(kind)
    return {"id": eid, "half": half, "seed": int(seed), "kind": kind, "base": float(base),
            "theta": None if theta is None else [float(x) for x in theta], "phase": phase, **extra}


def eval_dir(cfg: dict, half: str, eid: str) -> Path:
    return out_dir(cfg) / "evals" / half / eid


def is_done(cfg: dict, half: str, eid: str) -> bool:
    return (eval_dir(cfg, half, eid) / "result.json").exists()


def load_result(cfg: dict, half: str, eid: str, arrays: bool = False):
    d = eval_dir(cfg, half, eid)
    r = read_json(d / "result.json")
    if sha256_file(d / "items.npz") != r["items_sha256"]:
        raise SystemExit(f"{d / 'items.npz'} changed after it was written")
    if not arrays:
        return r
    with np.load(d / "items.npz", allow_pickle=False) as z:
        return r, {k: z[k] for k in z.files}


def load_dense(cfg: dict, half: str, uuid: str):
    d = out_dir(cfg) / "dense" / half
    p = d / f"card-{uuid[:12]}.json"
    r = read_json(p)
    if sha256_file(d / r["items_file"]) != r["items_sha256"]:
        raise SystemExit(f"{d / r['items_file']} changed after it was written")
    with np.load(d / r["items_file"], allow_pickle=False) as z:
        return r, {k: z[k] for k in z.files}


def ref_specs(cfg: dict) -> list[dict]:
    A = _A(cfg)
    return [spec(f"ref-u{lname(x)}-s{s}", "search", s, "uniform", x, phase="reference")
            for x in A["reference_levels"] for s in A["seeds"]]


def uniform_id(seed: int, base: float = 0.35) -> str:
    return f"ref-u{lname(base)}-s{int(seed)}"


def fixed_specs(cfg: dict) -> list[dict]:
    b = float(_A(cfg)["base_level"])
    out = []
    for n in FIXED_NAMES:
        if n == "owl":
            out.append(spec("fix-owl-s0", "search", 0, "owl", b, phase="fixed", name="owl"))
        else:
            out.append(spec(f"fix-{n}-s0", "search", 0, "family", b, fixed_theta(n), phase="fixed", name=n))
    return out


def objective(r: dict) -> float:
    """B3's objective: worst-category soft loss."""
    return float(r["worst_soft"])


def fixed_family(cfg: dict) -> list[dict]:
    """The fixed candidates that lie in the family (uniform first, then B2's order without OWL), with their seed-0
    SEARCH objective: the evolution strategy's first parents."""
    out = [{"name": "uniform", "theta": list(fixed_theta("uniform")), "objective": objective(load_result(cfg, "search", uniform_id(0)))}]
    for n in FIXED_NAMES:
        if n != "owl":
            out.append({"name": n, "theta": list(fixed_theta(n)), "objective": objective(load_result(cfg, "search", f"fix-{n}-s0"))})
    return out


def search_results(cfg: dict) -> dict[int, float]:
    d = out_dir(cfg) / "evals" / "search"
    out = {}
    for p in sorted(d.glob("T*/result.json")) if d.exists() else []:
        r = read_json(p)
        out[int(r["spec"]["trial"])] = objective(r)
    return out


def search_specs(cfg: dict) -> tuple[list[dict], bool]:
    """(the runnable proposals of the frontier batch, whether the search is complete). Every proposal is persisted the
    first time it is made; a later recomputation must equal it exactly."""
    S = _A(cfg)["search"]
    done = search_results(cfg)
    props = plan_batches(S, fixed_family(cfg), done)
    pd = out_dir(cfg) / "search" / "proposals"
    pd.mkdir(parents=True, exist_ok=True)
    for p in props:
        f = pd / f"T{p['trial']:03d}.json"
        if f.exists():
            if read_json(f) != p:
                raise SystemExit(f"trial {p['trial']}: the recomputed proposal differs from the persisted one: stop")
        else:
            atomic_write_json(f, p)
    complete = len(done) >= int(S["trials"]) and all(t in done for t in range(1, int(S["trials"]) + 1))
    b = float(_A(cfg)["base_level"])
    frontier = [p for p in props if p["trial"] not in done]
    return [spec(f"T{p['trial']:03d}", "search", 0, "family", b, p["theta"], phase="search", trial=p["trial"],
                 batch=p["batch"]) for p in frontier], complete


def rescore_candidates(cfg: dict) -> dict:
    """B4: the five best trials (seed-0 objective; ties to the lower trial), uniform, and the best fixed candidate other
    than uniform (seed-0 objective; ties in B2's order)."""
    S = _A(cfg)["search"]
    done = search_results(cfg)
    if not all(t in done for t in range(1, int(S["trials"]) + 1)):
        raise SystemExit("the search is not complete")
    best = sorted(done, key=lambda t: (done[t], t))[: int(_A(cfg)["rescore_top"])]
    fx = {n: objective(load_result(cfg, "search", f"fix-{n}-s0")) for n in FIXED_NAMES}
    bf = min(FIXED_NAMES, key=lambda n: (fx[n], FIXED_NAMES.index(n)))
    return {"trials": best, "best_fixed": bf, "fixed_objectives": fx}


def rescore_specs(cfg: dict) -> list[dict]:
    rc_ = rescore_candidates(cfg)
    b = float(_A(cfg)["base_level"])
    out = []
    for s in (1, 2):
        for t in rc_["trials"]:
            th = read_json(out_dir(cfg) / "search" / "proposals" / f"T{t:03d}.json")["theta"]
            out.append(spec(f"re-T{t:03d}-s{s}", "search", s, "family", b, th, phase="rescore", trial=t))
        n = rc_["best_fixed"]
        out.append(spec(f"re-{n}-s{s}", "search", s, "owl", b, phase="rescore", name=n) if n == "owl"
                   else spec(f"re-{n}-s{s}", "search", s, "family", b, fixed_theta(n), phase="rescore", name=n))
    return out


def gate_specs(cfg: dict, sel: dict) -> list[dict]:
    A = _A(cfg)
    s_ = sel["selected"]
    bf = sel["best_fixed"]
    out = []
    for s in A["seeds"]:
        for x in A["gate_uniform_levels"]:
            out.append(spec(f"gate-u{lname(x)}-s{s}", "gate", s, "uniform", x, phase="gate"))
        for x, tag in ((A["base_level"], "sel35"), (A["transfer_level"], "sel37.5")):
            out.append(spec(f"gate-{tag}-s{s}", "gate", s, s_["kind"], x, s_.get("theta"), phase="gate", name=s_["name"]))
        out.append(spec(f"gate-fix-{bf['name']}-s{s}", "gate", s, bf["kind"], A["base_level"], bf.get("theta"), phase="gate",
                        name=bf["name"]))
    return out


# ============================================================================ GPU guard (no foreign process on a card)
def _nvsmi(query: str, kind: str = "gpu") -> list[list[str]]:
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    try:
        out = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:  # noqa: BLE001
        return []
    return [[x.strip() for x in ln.split(",")] for ln in out.splitlines() if ln.strip()]


def card_uuids() -> dict[int, str]:
    return {int(r[0]): r[1] for r in _nvsmi("index,uuid")}


def _cmdline(pid: int) -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                             capture_output=True, text=True, timeout=60).stdout
        return out.strip()
    except Exception:  # noqa: BLE001
        return ""


def gpu_python_processes() -> list[dict]:
    out = []
    for r in _nvsmi("pid,process_name,gpu_uuid", "apps"):
        if len(r) >= 3 and "python" in r[1].lower():
            out.append({"pid": int(r[0]), "name": r[1], "gpu_uuid": r[2], "cmdline": _cmdline(int(r[0]))})
    return out


def guard_cards(cards: list[int]) -> dict:
    """Refuse a card that holds any Python process (one model per card; a Study 2 process is left alone and its card is
    not used)."""
    uu = card_uuids()
    procs = gpu_python_processes()
    s2p = [p for p in procs if "study2" in p["cmdline"]]
    for c in cards:
        if c not in uu:
            raise SystemExit(f"card {c} is not present ({uu})")
        busy = [p for p in procs if p["gpu_uuid"] == uu[c]]
        if busy:
            raise SystemExit(f"card {c} is in use: {[(p['pid'], p['cmdline'][:120]) for p in busy]}")
    return {"cards": {c: uu[c] for c in cards}, "study2_processes": s2p, "python_gpu_processes": procs}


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

        self.cfg, self.A = cfg, _A(cfg)
        self.key = model_key(cfg)
        self.rc = rc_of(cfg)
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
        self.tok = load_tokenizer(self.rc)
        self.units = build_units(self.model, "unstructured", self.rc["pruning"]["eligible"])
        self.shapes = [Shape(u.name, u.layer, u.kind, int(u.weight.shape[0]), int(u.weight.shape[1])) for u in self.units]
        self.n_layers = 1 + max(s.layer for s in self.shapes)
        self.total = int(sum(p.numel() for p in self.model.parameters()))
        self.load_seconds = time.perf_counter() - t0
        self.live = LiveDenseStore(self.units)
        self.fp0 = fingerprint(self.units)
        self.dirty = False
        t = self.rc["testing"]
        self.mbt, self.max_len = int(t.get("max_batch_tokens", 32768)), int(self.rc["model"].get("max_seq_len", 2048))
        self.scorer = LogprobScorer(self.model, self.tok, data.mmlu_fewshot, int(t.get("shots", 0)), self.max_len, self.mbt)
        self.bs = int(cfg["study2"]["calibration"]["batch_size"])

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

    def batches(self, rows: list[dict]):
        from .adaptive.evaluator import question_order

        out = []
        for c in CATS:
            rmap = {r["qid"]: r for r in rows if r["category"] == c}
            order = question_order(sorted(rmap), int(self.A["order_seed"]), c)
            out += [(c, i, [rmap[q] for q in order[i:i + int(self.A["batch"])]]) for i in range(0, len(order), int(self.A["batch"]))]
        return out

    def _arrays(self, rows: list[dict], scored: dict, budgets: dict) -> dict:
        n = len(rows)
        a = {"qids": np.array([r["qid"] for r in rows]), "category": np.array([r["category"] for r in rows]),
             "answer": np.array([int(r["answer"]) for r in rows], np.int8), "correct": np.zeros(n, bool),
             "pred": np.zeros(n, np.int8), "logp": np.zeros((n, 4)), "budget": np.zeros(n, np.int64)}
        for i, r in enumerate(rows):
            v = scored[r["qid"]]
            a["correct"][i], a["pred"][i], a["logp"][i], a["budget"][i] = bool(v["correct"]), int(v["pred"]), v["logp"], budgets[r["qid"]]
        a["soft"] = soft_correct(a["logp"], a["answer"])
        return a

    def dense(self, half: str, rows: list[dict]) -> dict:
        d = out_dir(self.cfg) / "dense" / half
        p = d / f"card-{self.card['uuid'][:12]}.json"
        if p.exists():
            return load_dense(self.cfg, half, self.card["uuid"])[1]
        self.restore()
        t0 = time.perf_counter()
        scored, budgets = {}, {}
        bl = self.batches(rows)
        for c, i, br in bl:
            res, b = self.scorer.score(br, self.mbt)
            scored.update(res)
            budgets.update({r["qid"]: int(b) for r in br})
        self.torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        a = self._arrays(rows, scored, budgets)
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"card-{self.card['uuid'][:12]}.npz"
        tmp = d / f"card-{self.card['uuid'][:12]}.tmp.npz"
        np.savez_compressed(tmp, **a)
        tmp.replace(f)
        acc = {c: float(a["correct"][a["category"] == c].mean()) for c in CATS}
        soft = {c: float(a["soft"][a["category"] == c].mean()) for c in CATS}
        atomic_write_json(p, {"label": LABEL, "half": half, "card": self.card, "n": len(rows), "batches": len(bl),
                              "shrunk_batches": int(sum(1 for q in budgets if budgets[q] != self.mbt)),
                              "accuracy": acc, "soft": soft, "seconds": sec, "items_file": f.name,
                              "items_sha256": sha256_file(f), "load_seconds": self.load_seconds, "meta": _meta()})
        return a

    # ---- one allocation
    def offsets(self, sp: dict) -> tuple[dict[str, float], dict]:
        if sp["kind"] == "uniform":
            return {s.name: 0.0 for s in self.shapes}, {}
        if sp["kind"] == "family":
            return family_offsets(sp["theta"], self.shapes, self.n_layers), {}
        o = self.owl_ratios(int(sp["seed"]))
        S = owl_layer_sparsity(o["outlier_ratios"], float(sp["base"]), float(self.A["owl"]["lamda"]))
        return {s.name: float(S[s.layer]) - float(sp["base"]) for s in self.shapes}, {"owl": o, "owl_layer_sparsity": [float(x) for x in S]}

    def owl_ratios(self, seed: int) -> dict:
        p = out_dir(self.cfg) / "owl" / f"seed{seed}.json"
        O = self.A["owl"]
        if p.exists():
            r = read_json(p)
            if float(r["hyper_m"]) != float(O["hyper_m"]):
                raise SystemExit(f"{p}: computed with another M")
            return r
        self.restore()
        t0 = time.perf_counter()
        ratios = owl_outlier_ratios(self.model, self.units, self.pool[self.seed_win[int(seed)]], self.bs, float(O["hyper_m"]))
        r = {"seed": int(seed), "hyper_m": float(O["hyper_m"]), "lamda": float(O["lamda"]), "outlier_ratios": ratios,
             "seconds": time.perf_counter() - t0, "card": self.card, "meta": _meta()}
        atomic_write_json(p, r)
        return r

    def prune(self, sp: dict) -> tuple[object, dict, dict, float]:
        from .pruning.masks import PruneState
        from .pruning.wanda import sequential_wanda

        off, extra = self.offsets(sp)
        alloc = exact_allocation(off, self.shapes, float(sp["base"]), tuple(self.A["bounds"]), float(self.A["count_tolerance"]))
        rest = self.restore()
        st = PruneState(self.units, "unstructured", mask_device="cpu")
        gc.collect()
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        sequential_wanda(self.model, st, self.live, self.pool[self.seed_win[int(sp["seed"])]], alloc["wanda_ratio"], self.rc,
                         batch_size=self.bs, cache_inputs=True, offload_masks=True)
        self.torch.cuda.synchronize()
        self.dirty = True
        sec = time.perf_counter() - t0
        extra["restore"] = rest
        extra["prune_peak_bytes"] = int(self.torch.cuda.max_memory_allocated(self.dev))
        return st, alloc, extra, sec

    def mask_check(self, st, alloc: dict) -> dict:
        import torch

        zeroed, exact, nonzero = 0, True, 0
        for u in self.units:
            m = st.masks[u.name]
            k = alloc["k"][u.name]
            exact &= bool(torch.all((~m).sum(dim=1) == k).item())
            zeroed += int((~m).sum().item())
            nonzero += int((u.weight.detach()[~m.to(u.weight.device)] != 0).sum().item())
        return {"per_row_exact": exact, "masked_weights_not_zero": nonzero, "zeroed": zeroed,
                "share_of_all": zeroed / self.total, "layer_sparsity": zeroed / alloc["prunable"]}

    def evaluate(self, sp: dict, rows: list[dict], dense: dict, plan: dict | None) -> dict:
        from .eval.perplexity import perplexity

        ed = eval_dir(self.cfg, sp["half"], sp["id"])
        if (ed / "result.json").exists():
            return read_json(ed / "result.json")
        ed.mkdir(parents=True, exist_ok=True)
        st, alloc, extra, prune_s = self.prune(sp)
        t1 = time.perf_counter()
        mh = uf.mask_hash(st.masks)
        chk = self.mask_check(st, alloc)
        hash_s = time.perf_counter() - t1
        if not chk["per_row_exact"] or chk["masked_weights_not_zero"]:
            raise SystemExit(f"{sp['id']}: the mask is not the requested per-row count or is not applied")
        del st
        gc.collect()
        mp = ed / "mask.json"
        if mp.exists():
            prior = read_json(mp)
            if prior["mask_hash"] != mh or prior["spec"] != sp:
                raise SystemExit(f"{sp['id']}: the regenerated mask {mh[:16]} differs from the persisted "
                                 f"{prior['mask_hash'][:16]}: stop")
            regenerated = True
        else:
            atomic_write_json(mp, {"label": LABEL, "spec": sp, "mask_hash": mh, **chk, "card": self.card,
                                   "allocation": {k: v for k, v in alloc.items() if k != "wanda_ratio"},
                                   "prune_seconds": prune_s, "meta": _meta()})
            regenerated = False
        t2 = time.perf_counter()
        scored, budgets = {}, {}
        for c, i, br in self.batches(rows):
            b = int(dense["budget"][np.flatnonzero(dense["qids"] == br[0]["qid"])[0]])
            res, bc = self.scorer.score(br, b)
            if int(bc) != b:
                raise SystemExit(f"{sp['id']}: batch {c}/{i} shrank from {b} to {bc} tokens (out of memory): stop and report")
            scored.update(res)
            budgets.update({r["qid"]: b for r in br})
        self.torch.cuda.synchronize()
        score_s = time.perf_counter() - t2
        t3 = time.perf_counter()
        ppl = perplexity(self.model, self.ppl_windows, {}, "ppl", initial_bs=4)
        ppl_s = time.perf_counter() - t3
        a = self._arrays(rows, scored, budgets)
        if not np.array_equal(a["qids"], dense["qids"]) or not np.array_equal(a["budget"], dense["budget"]):
            raise SystemExit(f"{sp['id']}: items or batch budgets differ from the dense side")
        cats = a["category"]
        hard = category_losses(dense["correct"].astype(float), a["correct"].astype(float), cats)
        soft = category_losses(dense["soft"], a["soft"], cats)
        w, wc = worst(hard)
        ws, wsc = worst(soft)
        f = ed / "items.npz"
        tmp = ed / "items.tmp.npz"
        np.savez_compressed(tmp, qids=a["qids"], category=cats, answer=a["answer"], correct=a["correct"], pred=a["pred"],
                            logp=a["logp"], soft=a["soft"])
        tmp.replace(f)
        r = {"label": LABEL, "id": sp["id"], "spec": sp, "card": self.card, "mask_hash": mh, **chk,
             "allocation": {k: v for k, v in alloc.items() if k not in ("k", "wanda_ratio")},
             "loss": hard, "soft_loss": soft, "worst": w, "worst_category": wc, "worst_soft": ws, "worst_soft_category": wsc,
             "avg4": float(np.mean(list(hard.values()))), "avg4_soft": float(np.mean(list(soft.values()))),
             "accuracy": {c: float(a["correct"][cats == c].mean()) for c in CATS},
             "dense_accuracy": {c: float(dense["correct"][cats == c].mean()) for c in CATS},
             "ppl": ppl, "seconds": {"prune": prune_s, "hash_and_check": hash_s, "score": score_s, "ppl": ppl_s,
                                     "restore": (extra.get("restore") or {}).get("seconds")},
             "prune_peak_bytes": extra.get("prune_peak_bytes"), "regenerated_after_restart": regenerated,
             "owl": {k: v for k, v in extra.items() if k.startswith("owl")} or None, "plan": plan,
             "items_sha256": sha256_file(f), "meta": _meta()}
        atomic_write_json(ed / "result.json", r)
        return r

    def check(self, seed: int, frozen_hash: str) -> dict:
        """A2 and the two-card check: uniform 35 % through the allocation path; the hash must equal Study 2's."""
        od = out_dir(self.cfg) / "check" / f"card-{self.card['uuid'][:12]}"
        p = od / f"s{seed}.json"
        if p.exists():
            return read_json(p)
        sp = spec(f"check-s{seed}", "search", seed, "uniform", float(self.A["base_level"]), phase="check")
        st, alloc, extra, sec = self.prune(sp)
        mh = uf.mask_hash(st.masks)
        chk = self.mask_check(st, alloc)
        del st
        gc.collect()
        r = {"label": LABEL, "seed": seed, "card": self.card, "mask_hash": mh, "frozen_hash": frozen_hash,
             "match": mh == frozen_hash, **chk, "shift": alloc["shift"], "adjusted_matrices": alloc["adjusted_matrices"],
             "prune_seconds": sec, "meta": _meta()}
        atomic_write_json(p, r)
        return r


def freeze_list(cfg: dict) -> dict:
    p = resolve_path(cfg, cfg["study2"]["out_dir"]) / "freeze_list.json"
    h = sha256_file(p)
    if h != _A(cfg)["freeze_list_sha256"]:
        raise SystemExit(f"the Study 2 freeze list hashes to {h[:16]}, not {_A(cfg)['freeze_list_sha256'][:16]}")
    return read_json(p)


def frozen_hash(cfg: dict, seed: int, level: float) -> str:
    fl = freeze_list(cfg)
    for e in fl["models"][model_key(cfg)]["seeds"][str(int(seed))]:
        if abs(float(e["level"]) - float(level)) < 1e-12:
            return e["mask_hash"]
    raise SystemExit(f"no frozen mask at seed {seed}, level {level}")


def _emit(obj: dict) -> None:
    sys.stdout.write(PROTO + json.dumps(obj) + "\n")
    sys.stdout.flush()


def worker(cfg: dict, phase: str) -> int:
    """One card. Reads tasks from stdin (one JSON line each), writes protocol lines to stdout; logs go to stderr."""
    import logging

    process_git()  # the code this worker runs: recorded at its start

    root = logging.getLogger("capprune")
    root.handlers.clear()
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S"))
    root.addHandler(h)
    root.setLevel(logging.INFO)
    root.propagate = False
    try:
        plan = plan_record(cfg) if phase not in ("check", "reference") else None
        gate_allowed = False
        if phase == "gate":
            selection_record(cfg)
            gate_allowed = True
        half = "gate" if phase == "gate" else "search"
        card = Card(cfg)
        rows = load_half(cfg, half, gate_allowed=gate_allowed)
        if phase == "gate":
            with open(out_dir(cfg) / "gate" / "reads.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "gate_items_read", "card": card.card, "pid": os.getpid(), "time": time.time()}) + "\n")
        dense = card.dense(half, rows)
        _emit({"ready": card.card, "load_seconds": card.load_seconds})
        while True:
            line = sys.stdin.readline()
            if not line:  # the driver is gone
                break
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("exit"):
                break
            sp = msg["task"]
            t0 = time.perf_counter()
            if sp["phase"] == "check":
                r = card.check(int(sp["seed"]), frozen_hash(cfg, int(sp["seed"]), float(_A(cfg)["base_level"])))
                _emit({"done": sp["id"], "seconds": time.perf_counter() - t0, "match": r["match"]})
            else:
                r = card.evaluate(sp, rows, dense, plan)
                _emit({"done": sp["id"], "seconds": time.perf_counter() - t0, "worst_soft": r["worst_soft"],
                       "worst": r["worst"]})
    except SystemExit as e:
        _emit({"error": str(e)})
        return 1
    except BaseException as e:  # noqa: BLE001
        import traceback

        _emit({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 1
    return 0


# ============================================================================ the driver (CPU; spawns the workers)
class _Source:
    """The phase's work: ``next(busy)`` -> a runnable spec not done and not in flight, or None; ``complete()``."""

    def __init__(self, cfg: dict, phase: str, cards: list[int]):
        self.cfg, self.phase = cfg, phase
        self.static: list[dict] | None = None
        if phase == "check":
            self.per_card = {c: [spec(f"check-s{s}", "search", s, "uniform", float(_A(cfg)["base_level"]), phase="check")
                                 for s in _A(cfg)["seeds"]] for c in cards}
        elif phase == "reference":
            self.static = ref_specs(cfg)
        elif phase == "fixed":
            self.static = fixed_specs(cfg)
        elif phase == "rescore":
            self.static = rescore_specs(cfg)
        elif phase == "gate":
            sel = selection_record(cfg)["selection_body"]
            self.static = gate_specs(cfg, sel)
        elif phase != "search":
            raise SystemExit(f"unknown phase {phase}")
        self.done_ids: set[str] = set()

    def _done(self, sp: dict) -> bool:
        return sp["id"] in self.done_ids or is_done(self.cfg, sp["half"], sp["id"])

    def next(self, card: int, in_flight: set[str]) -> dict | None:
        if self.phase == "check":
            for sp in self.per_card[card]:
                if sp["id"] not in self.done_ids_card(card) and f"{card}:{sp['id']}" not in in_flight:
                    return {**sp, "_key": f"{card}:{sp['id']}"}
            return None
        cands = self.static if self.static is not None else search_specs(self.cfg)[0]
        for sp in cands:
            if not self._done(sp) and sp["id"] not in in_flight:
                return {**sp, "_key": sp["id"]}
        return None

    def done_ids_card(self, card: int) -> set[str]:
        return {i.split(":", 1)[1] for i in self.done_ids if i.startswith(f"{card}:")}

    def mark(self, key: str) -> None:
        self.done_ids.add(key)

    def complete(self, cards: list[int]) -> bool:
        if self.phase == "check":
            return all(len(self.done_ids_card(c)) == len(self.per_card[c]) for c in cards)
        if self.static is not None:
            return all(self._done(sp) for sp in self.static)
        return search_specs(self.cfg)[1]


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
    if phase != "check":
        ck = od / "check" / "check.json"
        if not ck.exists():
            raise SystemExit("run the check phase first")
        ok = set(read_json(ck)["cards_passed"])
        bad = [c for c in cards if card_uuids().get(c) not in ok]
        if bad:
            raise SystemExit(f"cards {bad} did not pass the two-card check")
    if phase in ("fixed", "search", "rescore", "gate"):
        plan_record(cfg)
    if phase == "search":
        for sp in fixed_specs(cfg):
            if not is_done(cfg, "search", sp["id"]):
                raise SystemExit("run the fixed phase first")
    if phase == "gate":
        selection_record(cfg)
    g = guard_cards(cards)
    launch = time.strftime("%Y%m%d-%H%M%S")
    (od / "logs").mkdir(parents=True, exist_ok=True)
    (od / "gate").mkdir(parents=True, exist_ok=True)
    src = _Source(cfg, phase, cards)
    q: queue.Queue = queue.Queue()
    procs, logs, started, tasks_done = {}, {}, {}, {c: 0 for c in cards}
    for c in cards:
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(c), "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": str(REPO)}
        logs[c] = open(od / "logs" / f"{launch}_{phase}_card{c}.log", "a", encoding="utf-8")
        procs[c] = subprocess.Popen([sys.executable, "-m", "capprune", "allocation", "worker", "--config", config_path,
                                     "--phase", phase], cwd=str(REPO), env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=logs[c], text=True, encoding="utf-8")
        started[c] = time.time()
        threading.Thread(target=_reader, args=(procs[c], q, c), daemon=True).start()
    acct = od / "gpu_time.jsonl"
    budget = float(_A(cfg).get("budget_hours", float("inf")))
    past = gpu_hours(cfg).get("total_hours", 0.0)  # every earlier launch of Parts A-C, both cards
    if past >= budget:
        raise SystemExit(f"the GPU budget is spent: {past:.2f} of {budget:.1f} hours recorded")

    def account(final: bool = False):
        with open(acct, "a", encoding="utf-8") as fh:
            for c in cards:
                fh.write(json.dumps({"launch": launch, "phase": phase, "card": c, "uuid": g["cards"][c],
                                     "seconds": time.time() - started[c], "tasks_done": tasks_done[c], "final": final}) + "\n")

    in_flight: dict[int, dict | None] = {c: None for c in cards}
    ready: set[int] = set()
    error = stopped = None
    stop_file = od / "STOP"
    log.info("launch %s phase %s on cards %s", launch, phase, cards)
    try:
        while True:
            # a clean stop: while ``<out_dir>/STOP`` exists no new task is handed out; the launch ends when the tasks
            # in flight have finished and been written (a later launch continues the same fixed sequence)
            if stop_file.exists() and not stopped:
                stopped = True
                log.info("STOP file found: no new tasks; waiting for %s",
                         [v["id"] for v in in_flight.values() if v] or "nothing")
            spent = past + sum(time.time() - started[c] for c in cards) / 3600
            if spent >= budget and not stopped:
                stopped = "budget"
                log.warning("the GPU budget is reached (%.2f of %.1f hours): no new tasks; waiting for %s", spent, budget,
                            [v["id"] for v in in_flight.values() if v] or "nothing")
            if stopped and len(ready) == len(cards) and all(v is None for v in in_flight.values()):
                break
            for c in sorted(ready):
                if in_flight[c] is None and not stopped:
                    sp = src.next(c, {v["_key"] for v in in_flight.values() if v})
                    if sp is not None:
                        in_flight[c] = sp
                        task = {k: v for k, v in sp.items() if k != "_key"}
                        procs[c].stdin.write(json.dumps({"task": task}) + "\n")
                        procs[c].stdin.flush()
                        log.info("card %d <- %s", c, sp["id"])
            idle = all(v is None for v in in_flight.values())
            if len(ready) == len(cards) and idle:
                if src.complete(cards):
                    break
                error = "nothing is runnable and the phase is not complete"
                break
            c, msg = q.get()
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
    if phase == "check":
        return check_summary(cfg, cards)
    return od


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
    for (launch, phase, card), r in last.items():
        c = out.setdefault(str(card), {"uuid": r["uuid"], "hours": 0.0, "by_phase": {}})
        c["hours"] += r["seconds"] / 3600
        c["by_phase"][phase] = c["by_phase"].get(phase, 0.0) + r["seconds"] / 3600
    out["total_hours"] = sum(v["hours"] for k, v in out.items() if k != "total_hours")
    return out


def check_summary(cfg: dict, cards: list[int]) -> Path:
    """A2 and the two-card check (rule 8a): each card's regenerated masks against the frozen hashes, and the dense
    SEARCH-half answers of the cards against each other (identical per item; the largest soft-probability difference)."""
    od = out_dir(cfg)
    uu = card_uuids()
    res = {"label": LABEL, "cards": {}, "comparison": None}
    dens = {}
    for c in cards:
        u = uu[c]
        cd = od / "check" / f"card-{u[:12]}"
        seeds = {int(s): read_json(cd / f"s{int(s)}.json") for s in _A(cfg)["seeds"]}
        dr, da = load_dense(cfg, "search", u)
        dens[c] = da
        res["cards"][str(c)] = {"uuid": u, "masks": {str(s): {"hash": v["mask_hash"], "frozen": v["frozen_hash"],
                                                              "match": v["match"], "per_row_exact": v["per_row_exact"]}
                                                     for s, v in seeds.items()},
                                "masks_match": all(v["match"] for v in seeds.values()), "dense": {k: dr[k] for k in ("accuracy", "soft", "seconds", "n", "shrunk_batches")}}
    passed = [c for c in cards if res["cards"][str(c)]["masks_match"]]
    if len(cards) == 2:
        a, b = (dens[c] for c in cards)
        res["comparison"] = {"same_items": bool(np.array_equal(a["qids"], b["qids"])),
                             "identical_correct": bool(np.array_equal(a["correct"], b["correct"])),
                             "identical_pred": bool(np.array_equal(a["pred"], b["pred"])),
                             "identical_logp": bool(np.array_equal(a["logp"], b["logp"])),
                             "max_soft_difference": float(np.abs(a["soft"] - b["soft"]).max()),
                             "max_logp_difference": float(np.abs(a["logp"] - b["logp"]).max()),
                             "items_with_different_answer": int((a["pred"] != b["pred"]).sum())}
        if not (res["comparison"]["identical_correct"] and res["comparison"]["identical_pred"]) and len(passed) == 2:
            passed = []
            res["note"] = "the two cards' dense answers differ and both reproduce the masks: the card at fault cannot be told; stop"
    res["cards_passed"] = [uu[c] for c in passed]
    res["cards_passed_index"] = passed
    res["meta"] = _meta()
    atomic_write_json(od / "check" / "check.json", res)
    if not passed:
        raise SystemExit("no card passed the check: stop")
    return od / "check" / "check.json"
