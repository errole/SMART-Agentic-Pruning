"""Hardware follow-up for a teammate's A100 comparison: EXPLORATORY (docs/hw_followup_plan.md). Nothing here is
certified, and no recorded result changes.

``python -m capprune.hw_followup <phase> --config configs/hw_followup.yaml`` (outputs only under ``hw_followup.out_dir``):

* ``check``       (CPU) every recorded value the three tasks rely on; refuses on any mismatch (``checks.json``).
* ``masks``       (GPU, card 0) Task A. Study 2's seed-0 Qwen3-8B masks at 25-35 % regenerated through Study 2's code path
                  (``study2.freeze``'s calls: the verified pin, ``load_calibration``, cached ``sequential_wanda`` with the
                  masks on the CPU, ``unstructured_feasibility.mask_hash``); each must equal its recorded hash. Exported as
                  packed bits with Hugging Face names; ``verify_mask.py`` recomputes each hash from the file and applies
                  each mask to the restored dense model (the weights must equal Wanda's bit for bit). The seed-0
                  calibration windows of Qwen3-8B and Qwen3-4B are exported; the Qwen3-4B s05.0 mask is regenerated from
                  the exported file's windows and must equal its recorded hash. ``MANIFEST.json``.
* ``verify-cli``  (GPU, card 0) ``verify_mask.py`` in a fresh isolated interpreter: every file's hash, and the digest
                  level's mask applied to a freshly loaded model (its masked-weight digest must equal the in-process one).
* ``bench``       (GPU, card 0) Task B. Part D step 18 verified, materialized (``pruning/materialize.py``), its parameter
                  count and logits checked; dense against step 18 with ``live_bench``'s ``_once``, ``_ratio_ci`` and peak
                  memory definition; the plan's decision rules.
* ``fqa``         (GPU, card 0) Task C. FreebaseQA DEV (2,000 items) for dense (twice, and equal to the recorded answers)
                  and step 18, ``eval/freebaseqa.py`` with study2_generation's settings, paired.
* ``tables``      (CPU) the report's tables from the records (``tables.md``).

Never opens a ``sealed/`` folder and never reads ``fqa_dev.jsonl``. A GPU phase refuses unless CUDA_DEVICE_ORDER is
PCI_BUS_ID, CUDA_VISIBLE_DEVICES is the configured card, the visible device is that card, and nvidia-smi shows no other
process on it; it records the card's driver, clocks, power limit and temperature at its start and end.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import data_dir, load_config, resolve_path
from .utils.io import atomic_write_json, atomic_write_text, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("hw_followup")
LABEL = "EXPLORATORY (hardware follow-up; nothing here is certified; no recorded result changes)"
REPO = Path(__file__).resolve().parents[1]
_CODE_FILES = ("capprune/hw_followup.py", "scripts/hw_followup/verify_mask.py", "capprune/study2.py",
               "capprune/pruning/wanda.py", "capprune/pruning/masks.py", "capprune/pruning/materialize.py",
               "capprune/live_bench.py", "capprune/eval/freebaseqa.py", "configs/hw_followup.yaml")
_PROCESS_GIT: dict = {}
NVSMI_FIELDS = ("index,pci.bus_id,uuid,name,driver_version,pstate,clocks.sm,clocks.mem,clocks.gr,clocks.max.sm,"
                "clocks.max.mem,power.limit,power.default_limit,power.max_limit,power.draw,temperature.gpu,fan.speed,"
                "utilization.gpu,memory.used,memory.total,clocks_event_reasons.active")


def _H(cfg: dict) -> dict:
    return cfg["hw_followup"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _H(cfg)["out_dir"])


def _git(*args: str) -> str:
    from .confirmatory import _git as g

    return g(*args)


def process_git() -> dict:
    if not _PROCESS_GIT:
        _PROCESS_GIT.update({"commit": _git("rev-parse", "HEAD"), "clean_tree": _git("status", "--porcelain") == "",
                             "code_sha256": {f: sha256_file(REPO / f)[:16] for f in _CODE_FILES if (REPO / f).exists()},
                             "at": time.time()})
    return dict(_PROCESS_GIT)


def _meta() -> dict:
    import torch

    pg = process_git()
    import transformers

    return {"commit": pg["commit"], "clean_tree": pg["clean_tree"], "code_sha256": pg["code_sha256"],
            "tree_now": {"commit": _git("rev-parse", "HEAD"), "clean": _git("status", "--porcelain") == ""},
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "written_at": time.time()}


def _vm():
    """The standalone verify_mask.py, imported from the repository copy (the one copied into the run folder)."""
    import importlib.util

    p = REPO / "scripts" / "hw_followup" / "verify_mask.py"
    spec = importlib.util.spec_from_file_location("verify_mask", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================ pure rules (CPU-tested)
def decide(hi: float, faster_below: float = 1.0, target_at_most: float = 0.95) -> str:
    """The plan's rule on the upper end of the 95 % CI of the median pruned/dense ratio."""
    if hi <= target_at_most:
        return "meets the 5 % target"
    if hi < faster_below:
        return "faster"
    return "inconclusive"


def ceiling(removed: int, total: int, input_embedding: int) -> float:
    """The theoretical ceiling of the time saved: removed parameters / (all parameters minus the input embedding)."""
    return removed / (total - input_embedding)


def paired_bootstrap(dense: np.ndarray, cand: np.ndarray, resamples: int, seed: int, chunk: int = 1000) -> tuple[float, float]:
    """Percentile 95 % interval of the paired loss in points (dense accuracy minus pruned), items resampled with
    replacement (the same items on both sides), ``default_rng(seed).integers(0, n, n)`` per resample."""
    d = np.asarray(dense, dtype=float) - np.asarray(cand, dtype=float)
    n = d.size
    rng = np.random.default_rng(seed)
    out = []
    left = int(resamples)
    while left:
        k = min(chunk, left)
        out.append(d[rng.integers(0, n, size=(k, n))].mean(axis=1))
        left -= k
    b = 100.0 * np.concatenate(out)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def logit_metrics(ref, other) -> dict:
    """``ref`` and ``other``: [positions, vocab] float tensors. Relative L2 over all positions, top-1 agreement, max |d|."""
    import torch

    d = (other - ref).float()
    return {"positions": int(ref.shape[0]), "rel_l2": float(torch.linalg.vector_norm(d) / torch.linalg.vector_norm(ref.float())),
            "top1_agree": int((ref.argmax(-1) == other.argmax(-1)).sum().item()), "max_abs": float(d.abs().max().item()),
            "mean_abs": float(d.abs().mean().item())}


def export_mask(path: Path, masks: dict, hf_names: dict[str, str], meta: dict) -> None:
    """One uint8 tensor per unit, keyed by its Hugging Face name: ``np.packbits(keep.reshape(-1))`` (row-major)."""
    from safetensors.numpy import save_file

    arrays, shapes, units = {}, {}, {}
    for u, m in masks.items():
        a = m.detach().to("cpu").numpy() if hasattr(m, "detach") else np.asarray(m)
        k = hf_names[u]
        arrays[k] = np.packbits(a.reshape(-1))
        shapes[k] = list(a.shape)
        units[k] = u
    md = {k: str(v) for k, v in meta.items()}
    md.update({"format": "cap-prune keep-mask: np.packbits(keep.reshape(-1)), row-major, numpy bit order, 1 = keep",
               "shapes": json.dumps(shapes, sort_keys=True), "unit_names": json.dumps(units, sort_keys=True)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(arrays, str(tmp), metadata=md)
    os.replace(tmp, path)


# ============================================================================ the card
def _nvsmi_rows(query: str, kind: str = "gpu") -> list[list[str]]:
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    out = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader"], capture_output=True, text=True,
                         timeout=60)
    if out.returncode != 0:
        raise SystemExit(f"nvidia-smi failed: {out.stderr.strip()[:200]}")
    return [[c.strip() for c in ln.split(",")] for ln in out.stdout.splitlines() if ln.strip()]


def card_state(card: int) -> dict:
    """nvidia-smi's record of one card (driver, clocks, power limit, temperature, ...) and every process on it."""
    names = NVSMI_FIELDS.split(",")
    rows = {int(r[0]): dict(zip(names, r)) for r in _nvsmi_rows(NVSMI_FIELDS)}
    if card not in rows:
        raise SystemExit(f"card {card} is not present")
    s = rows[card]
    apps = [{"pid": int(r[1]), "name": r[2]} for r in _nvsmi_rows("gpu_uuid,pid,process_name", "apps")
            if len(r) >= 3 and r[0] == s["uuid"]]
    return {"at": time.time(), "local_time": time.strftime("%Y-%m-%d %H:%M:%S"), **s, "processes": apps}


def guard(cfg: dict, cuda: bool = True) -> dict:
    """Refuse unless pinned to the configured card, it is the visible device, and no other process is on it."""
    card = int(_H(cfg)["card"])
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != str(card):
        raise SystemExit(f"run with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES={card}")
    st = card_state(card)
    others = [p for p in st["processes"] if p["pid"] != os.getpid()]
    if others:
        raise SystemExit(f"card {card} is in use: {others}")
    if cuda:
        import torch

        u = str(torch.cuda.get_device_properties(0).uuid)
        u = u if u.startswith("GPU-") else f"GPU-{u}"
        if u != st["uuid"]:
            raise SystemExit(f"the visible CUDA device {u} is not card {card} ({st['uuid']})")
    return st


def _account(cfg: dict, phase: str, t0: float, ok: bool, **extra) -> None:
    p = out_dir(cfg) / "gpu_time.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"phase": phase, "card": int(_H(cfg)["card"]), "started": t0, "seconds": time.time() - t0,
                             "finished_ok": ok, "commit": process_git()["commit"], **extra}) + "\n")


def gpu_hours(cfg: dict) -> dict:
    p = out_dir(cfg) / "gpu_time.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []
    by: dict[str, float] = {}
    for r in rows:
        by[r["phase"]] = by.get(r["phase"], 0.0) + r["seconds"] / 3600
    return {"by_phase_hours": by, "total_hours": sum(by.values()), "launches": len(rows)}


def require_plan(cfg: dict) -> dict:
    """The plan must be committed and pushed, unchanged, before any GPU phase."""
    import re

    pf = resolve_path(cfg, _H(cfg)["plan_file"])
    rel = pf.resolve().relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"commit {rel} (unchanged) first")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    pushed = _git("branch", "-r", "--contains", commit)
    if f"origin/{branch}" not in pushed.split():
        raise SystemExit(f"push the plan commit {commit[:12]} to origin/{branch} first")
    return {"path": rel, "commit": commit, "sha256": sha256_file(pf)}


# ============================================================================ check (CPU): every pinned value
def _partd(cfg: dict) -> tuple[dict, dict]:
    from . import allocation_partd as pd

    P = load_config(str(REPO / _H(cfg)["partd"]["config"]))
    return P, pd._rc(P)


def step18(cfg: dict) -> dict:
    """Part D step 18's mask file: SHA-256 against reference_order.json, the sidecar and the pin; its CAP-Prune hash
    against the journal's trial_mask_hash; the journal against the frozen order's hash; the parameter counts."""
    from . import allocation_partd as pd
    from .confirmatory import _mask_file_hash

    Q = _H(cfg)["partd"]
    P, _ = _partd(cfg)
    od = pd.out_dir(P)
    pj = read_json(od / "partd.json")
    srec = [s for s in pj["steps"] if int(s["step"]) == int(Q["step"])]
    ref = read_json(od / "reference_order.json")
    o = ref["order"][int(Q["step"]) - 1]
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
    t = read_json(od / "eval" / "steps" / f"T{int(Q['step']):02d}.json")
    checks = {"partd_json_has_step": len(srec) == 1,
              "partd_json_params_removed": bool(srec) and int(srec[0]["params_removed"]) == int(Q["params_removed"]),
              "partd_json_total_parameters": int(pj["total_parameters"]) == int(Q["total_parameters"]),
              "reference_step": int(o["step"]) == int(Q["step"]),
              "journal_sha256_equals_reference": jsha == ref["journal_sha256"] == Q["journal_sha256"],
              "journal_outcome_accept": j["outcome"] == "accept",
              "journal_params_removed": int(j["params_removed"]) == int(Q["params_removed"]),
              "file_sha256_equals_reference": fsha == o["mask_sha256"] == Q["mask_sha256"],
              "file_sha256_equals_sidecar": side_sha == fsha,
              "mask_hash_equals_journal": mh == j["trial_mask_hash"] == o["mask_hash"] == Q["mask_hash"],
              "mask_hash_equals_scored_step": t["mask_hash"] == mh,
              "arithmetic": int(Q["total_parameters"]) - int(Q["params_removed"]) == int(Q["materialized_parameters"]),
              "scored_materialized_parameters": int(t["materialized_parameters"]) == int(Q["materialized_parameters"])}
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit(f"Part D step {Q['step']}: checks failed: {bad}")
    return {"step": int(Q["step"]), "iteration": int(o["iteration"]), "cand_id": o["cand_id"], "mask_file": str(mf),
            "mask_file_bytes": mf.stat().st_size, "mask_sha256": fsha, "mask_hash": mh, "journal": str(rd / "journal.jsonl"),
            "journal_sha256": jsha, "reference_order": str(od / "reference_order.json"),
            "reference_order_sha256": sha256_file(od / "reference_order.json"), "partd_json": str(od / "partd.json"),
            "partd_json_sha256": sha256_file(od / "partd.json"), "params_removed": int(Q["params_removed"]),
            "mlp_sparsity": o.get("mlp_sparsity"), "checks": checks,
            "mmlu_row": {"source": str(od / "eval" / "steps" / f"T{int(Q['step']):02d}.json"),
                         "accuracy_dense": t["accuracy_dense"], "accuracy_pruned": t["accuracy_pruned"],
                         "counts_n_lost_gained": t["counts"], "loss_points": t["loss_points"],
                         "worst_points": 100 * t["worst"], "ppl_trial": t["ppl_trial"], "ppl0": t["ppl0"],
                         "card": t["card"], "items": int(sum(v[0] for v in t["counts"].values()))}}


def check(cfg: dict) -> Path:
    from . import study2 as s2
    from . import study2_generation as s2g

    H = _H(cfg)
    S2 = resolve_path(cfg, cfg["study2"]["out_dir"])
    fl = s2g.freeze_list(cfg)
    A = H["masks"]
    res: dict = {"label": LABEL, "freeze_list_sha256": sha256_file(S2 / "freeze_list.json"), "levels": {}, "calibration": {}}
    bad = []
    for name, want in A["levels"].items():
        rp = S2 / "confirm" / A["model"] / "runs" / f"seed{int(A['seed'])}" / name / "result.json"
        rec = read_json(rp)["mask_hash"]
        fz = s2g.level_of(fl, A["model"], int(A["seed"]), name)["mask_hash"]
        res["levels"][name] = {"result_json": str(rp), "recorded": rec, "freeze_list": fz, "pinned": want,
                               "match": rec == fz == want}
        bad += [] if rec == fz == want else [f"{name} hash"]
    c4b = A["check_4b"]
    fz4 = s2g.level_of(fl, c4b["model"], int(A["seed"]), c4b["level"])["mask_hash"]
    res["check_4b"] = {"freeze_list": fz4, "pinned": c4b["mask_hash"], "match": fz4 == c4b["mask_hash"]}
    bad += [] if fz4 == c4b["mask_hash"] else ["4B s05.0 hash"]
    for key, want in A["calibration_sha256"].items():
        p = s2.out_dir(cfg) / key / "calibration" / "calibration.json"
        h = sha256_file(p)
        fh = read_json(S2 / key / "freeze" / "model.json")["calibration_sha256"]
        ok = h == want == fl["models"][key]["calibration_sha256"] == fh
        res["calibration"][key] = {"path": str(p), "sha256": h, "pinned": want, "match": ok}
        bad += [] if ok else [f"{key} calibration"]
    res["step18"] = step18(cfg)
    F = H["fqa"]
    dsha = sha256_file(resolve_path(cfg, F["dense_record"]))
    res["fqa_dense_record"] = {"path": str(resolve_path(cfg, F["dense_record"])), "sha256": dsha,
                               "match": dsha == F["dense_record_sha256"]}
    bad += [] if dsha == F["dense_record_sha256"] else ["recorded dense answers"]
    res["dev_ids"] = len(s2g.dev_split(cfg))
    res["all_match"] = not bad
    res["meta"] = _meta()
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "checks.json", res)
    if bad:
        raise SystemExit(f"checks failed: {bad}: stop and report")
    return od / "checks.json"


# ============================================================================ Task A (GPU): masks and windows
def _windows_file(path: Path, win, idx: list[int], meta: dict) -> None:
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file({"input_ids": win.numpy().astype(np.int64), "indices": np.asarray(idx, dtype=np.int64)}, str(tmp),
              metadata={k: str(v) for k, v in meta.items()})
    os.replace(tmp, path)


def _read_windows(path: Path):
    import torch
    from safetensors.numpy import load_file

    a = load_file(str(path))
    return torch.from_numpy(a["input_ids"]).long(), a["indices"].tolist()


FEED_NOTE = ("128 windows x 2,048 tokens of C4 train (allenai/c4 en/c4-train.00000-of-01024.json.gz), each a random "
             "document longer than 2,048 tokens at a random offset (data.prepare._calibration_pool, random.Random(1234)), "
             "tokenized without special tokens (no BOS/EOS added). Seed 0 = sorted(numpy default_rng([0, 7919]).choice(256, "
             "128, replace=False)) over the prepared pool's first 256 windows. Study 2 passes pool[indices] (rows in this "
             "file's order, ascending index) to pruning/wanda.py::sequential_wanda with batch_size 4: 32 batches of 4 "
             "consecutive rows, input_ids only (no attention mask, no padding, use_cache=False). The cached path captures "
             "each batch's input to layer 0 once and feeds every layer's pruned output to the next (as locuslab/wanda). Per "
             "linear: the per-input-column sum of squared activations over all 128 x 2,048 tokens (fp32); per output row "
             "the int(cols x s) weights with the lowest |W| x sqrt(sum x^2) are pruned (torch.sort, stable); all 7 linears "
             "of every layer; layers in order, each pruned before the next layer's statistics are gathered.")


def masks(cfg: dict) -> Path:
    import torch

    from . import study2 as s2
    from . import study2_confirm as s2c
    from . import study2_generation as s2g
    from . import unstructured_feasibility as uf
    from .model import build_units, load_model, tokenizer_id
    from .pruning.masks import LiveDenseStore, PruneState
    from .pruning.reload import fingerprint, weight_keys
    from .pruning.wanda import sequential_wanda

    H, A = _H(cfg), _H(cfg)["masks"]
    plan = require_plan(cfg)
    state0 = guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    vm = _vm()
    fl = s2g.freeze_list(cfg)
    seed = int(A["seed"])
    bs = int(cfg["study2"]["calibration"]["batch_size"])
    dev = torch.device("cuda")
    res: dict = {"label": LABEL, "plan": plan, "card_start": state0, "models": {}}
    ok = False
    try:
        jobs = [(A["check_4b"]["model"], [A["check_4b"]["level"]], {A["check_4b"]["level"]: A["check_4b"]["mask_hash"]}, False),
                (A["model"], list(A["levels"]), dict(A["levels"]), True)]
        for key, names, want, export in jobs:
            rc = s2.model_rc(cfg, key)
            M = s2._M(rc)
            files = uf.verify_model_files(M)
            if files["files"] != fl["models"][key]["weights"]:
                raise SystemExit(f"{key}: the weight files differ from the Study 2 freeze list")
            snap = uf.snapshot_dir(M)
            pool, seeds, cal_rec, cal_sha = s2.load_calibration(cfg, key)
            if cal_sha != A["calibration_sha256"][key] or cal_sha != fl["models"][key]["calibration_sha256"]:
                raise SystemExit(f"{key}: calibration record {cal_sha[:16]} is not the pinned one")
            idx = seeds[seed]
            win = pool[idx]
            wsha = hashlib.sha256(win.numpy().tobytes()).hexdigest()
            if wsha != cal_rec["seeds"][str(seed)]["windows_sha256"] or wsha != fl["models"][key]["calibration_seed_windows_sha256"][str(seed)]:
                raise SystemExit(f"{key}: the seed-{seed} windows hash to {wsha[:16]}, not the recorded value")
            wp = od / "calibration" / f"{key}_seed{seed}_windows.safetensors"
            _windows_file(wp, win, idx, {"model": rc["model"]["name_or_path"], "revision": rc["model"]["revision"],
                                         "tokenizer_id": tokenizer_id(rc), "seed": seed, "windows": len(idx),
                                         "seq_len": int(win.shape[1]), "windows_sha256": wsha,
                                         "calibration_record": str(s2.out_dir(cfg) / key / "calibration" / "calibration.json"),
                                         "calibration_sha256": cal_sha, "pool": cal_rec["extended_pool"]["path"],
                                         "pool_sha256": cal_rec["extended_pool"]["sha256"],
                                         "dtype_note": "input_ids stored as int64 (the pool stores int32; values equal); "
                                                       "SHA-256 of input_ids' raw int64 bytes = windows_sha256",
                                         "feed": FEED_NOTE, "label": LABEL})
            back, back_idx = _read_windows(wp)
            if not torch.equal(back, win) or back_idx != list(idx):
                raise SystemExit(f"{wp}: the exported windows differ from the calibration pool's")
            calib = win if export else back  # Qwen3-8B: Study 2's own tensor; Qwen3-4B: the exported file's windows
            torch.cuda.reset_peak_memory_stats(dev)
            tl = time.perf_counter()
            model = load_model(rc)
            torch.cuda.synchronize(dev)
            units = build_units(model, "unstructured", cfg["pruning"]["eligible"])
            total = int(sum(p.numel() for p in model.parameters()))
            if total != int(fl["models"][key]["parameters"]):
                raise SystemExit(f"{key}: {total} parameters, the freeze list says {fl['models'][key]['parameters']}")
            hf = {u: n for (u, _), n in weight_keys(model, units).items()}
            if any(vm.unit_name(n) != u for u, n in hf.items()):
                raise SystemExit("the Hugging Face names do not map back to the unit names")
            live = LiveDenseStore(units)
            restore = s2c.make_restore(model, units, snap, live)
            mrec: dict = {"pin": rc["model"], "weights": files, "parameters": total, "load_seconds": time.perf_counter() - tl,
                          "calibration": {"record_sha256": cal_sha, "windows_sha256": wsha, "indices": list(idx),
                                          "file": str(wp), "file_sha256": sha256_file(wp), "fed_from": "Study 2's pool tensor"
                                          if export else "the exported file (read back)"},
                          "levels": {}}
            dirty = False
            fps = {}
            for name in names:
                e = s2g.level_of(fl, key, seed, name)
                level = float(e["level"])
                rr = restore() if dirty else None
                st = PruneState(units, "unstructured", mask_device="cpu")
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
                tq = time.perf_counter()
                sequential_wanda(model, st, live, calib, level, cfg, batch_size=bs, cache_inputs=True, offload_masks=True)
                torch.cuda.synchronize(dev)
                dirty = True
                lr = {"level": level, "prune_seconds": time.perf_counter() - tq,
                      "prune_peak_bytes": int(torch.cuda.max_memory_allocated(dev)),
                      "restore_seconds": (rr or {}).get("seconds")}
                mh = uf.mask_hash(st.masks)
                stats = uf.mask_stats(st, units, level, total)
                lr.update({"mask_hash": mh, "recorded": e["mask_hash"], "pinned": want[name],
                           "match": mh == e["mask_hash"] == want[name], "zeroed": stats["zeroed"],
                           "layer_sparsity": stats["layer_sparsity"], "share_of_all": stats["share_of_all"],
                           "per_row_exact": stats["per_row_exact"], "masked_weights_not_zero": stats["masked_weights_not_zero"]})
                if not stats["per_row_exact"] or stats["masked_weights_not_zero"]:
                    raise SystemExit(f"{key} {name}: the mask is not the per-row sparsity or is not applied: stop")
                if not lr["match"]:
                    atomic_write_json(od / "masks_failed.json", {**res, "failed": {key: {name: lr}}, "meta": _meta()})
                    raise SystemExit(f"{key} {name}: regenerated hash {mh[:16]} != recorded {e['mask_hash'][:16]}: stop")
                if export:
                    mp = od / "masks" / f"{key}_seed{seed}_{name}.safetensors"
                    export_mask(mp, st.masks, hf, {"model": rc["model"]["name_or_path"], "revision": rc["model"]["revision"],
                                                   "level": level, "level_name": name, "seed": seed, "mask_hash": mh,
                                                   "zeroed": stats["zeroed"], "label": LABEL,
                                                   "source": f"Study 2 seed {seed}, regenerated with study2.freeze's "
                                                             f"procedure; equals study2/confirm/{key}/runs/seed{seed}/{name}/"
                                                             "result.json mask_hash"})
                    fh = vm.file_hash(str(mp))
                    vc = vm.check(str(mp), mh)
                    lr["file"] = {"path": str(mp), "sha256": sha256_file(mp), "bytes": mp.stat().st_size,
                                  "hash_from_file": fh, "verify_check": vc}
                    if fh != mh or not vc["ok"]:
                        raise SystemExit(f"{mp}: verify_mask.py recomputes {fh[:16]}, not {mh[:16]}: stop")
                    fps[name] = fingerprint(units)
                    if name == A["digest_level"]:
                        td = time.perf_counter()
                        lr["weights_digest"] = vm.weights_digest(model, list(hf.values()))
                        lr["digest_seconds"] = time.perf_counter() - td
                del st
                gc.collect()
                mrec["levels"][name] = lr
                log.info("%s %s: hash %s matches, %.0f s", key, name, mh[:16], lr["prune_seconds"])
            if export:  # verify_mask.apply_mask on the restored dense weights gives Wanda's weights bit for bit
                for name in names:
                    restore()
                    ap = vm.apply_mask(model, mrec["levels"][name]["file"]["path"])
                    same = fingerprint(units) == fps[name]
                    mrec["levels"][name]["apply_check"] = {**ap, "fingerprint_equals_wanda": same}
                    if not same:
                        raise SystemExit(f"{name}: verify_mask.apply_mask does not reproduce Wanda's weights: stop")
            res["models"][key] = mrec
            del model, live, units, restore
            gc.collect()
            torch.cuda.empty_cache()
        w8 = res["models"][A["model"]]["calibration"]["windows_sha256"]
        w4 = res["models"][A["check_4b"]["model"]]["calibration"]["windows_sha256"]
        res["windows_identical_across_models"] = w8 == w4
        res["feed_note"] = FEED_NOTE
        shutil.copyfile(resolve_path(cfg, H["verify_mask_script"]), od / "masks" / "verify_mask.py")
        if sha256_file(od / "masks" / "verify_mask.py") != sha256_file(resolve_path(cfg, H["verify_mask_script"])):
            raise SystemExit("the copied verify_mask.py differs from the repository's")
        res["card_end"] = card_state(int(H["card"]))
        res["meta"] = _meta()
        atomic_write_json(od / "masks.json", res)
        write_manifest(cfg)
        ok = True
    finally:
        _account(cfg, "masks", t_start, ok)
    return od / "masks.json"


def write_manifest(cfg: dict) -> Path:
    od = out_dir(cfg)
    files = sorted([p for p in (od / "masks").glob("*") if p.is_file() and p.name != "MANIFEST.json"] +
                   [p for p in (od / "calibration").glob("*.safetensors")])
    man = {"label": LABEL, "root": str(od),
           "files": {p.relative_to(od).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files},
           "commit": process_git()["commit"], "written_at": time.time()}
    atomic_write_json(od / "masks" / "MANIFEST.json", man)
    return od / "masks" / "MANIFEST.json"


def verify_cli(cfg: dict) -> Path:
    """verify_mask.py run alone (``python -I``, from the run folder's copy, working directory = the masks folder)."""
    H, A = _H(cfg), _H(cfg)["masks"]
    require_plan(cfg)
    st0 = guard(cfg, cuda=False)
    t0 = time.time()
    od = out_dir(cfg)
    mrec = read_json(od / "masks.json")["models"][A["model"]]
    script = od / "masks" / "verify_mask.py"
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(H["card"])}
    env.pop("PYTHONPATH", None)
    files = [mrec["levels"][n]["file"]["path"] for n in A["levels"]]
    ok = False
    out: dict = {"label": LABEL, "card_start": st0, "script": str(script), "script_sha256": sha256_file(script)}
    try:
        r1 = subprocess.run([sys.executable, "-I", str(script), *files], capture_output=True, text=True, cwd=str(od / "masks"),
                            env=env, timeout=3600)
        rows = [json.loads(x) for x in r1.stdout.splitlines() if x.strip().startswith("{")]
        out["hash_only"] = {"returncode": r1.returncode, "results": rows, "stderr_tail": r1.stderr[-2000:]}
        hashes_ok = r1.returncode == 0 and [r["mask_hash"] for r in rows] == [A["levels"][n] for n in A["levels"]]
        dl = A["digest_level"]
        r2 = subprocess.run([sys.executable, "-I", str(script), mrec["levels"][dl]["file"]["path"], "--expect", A["levels"][dl],
                             "--apply", "--device", "cuda", "--digest"], capture_output=True, text=True, cwd=str(od / "masks"),
                            env=env, timeout=3600)
        ap = [json.loads(x) for x in r2.stdout.splitlines() if x.strip().startswith("{")]
        applied = next((x["applied"] for x in ap if "applied" in x), None)
        out["apply"] = {"level": dl, "returncode": r2.returncode, "results": ap, "stderr_tail": r2.stderr[-2000:],
                        "in_process_digest": mrec["levels"][dl]["weights_digest"]}
        digest_ok = r2.returncode == 0 and applied is not None and applied.get("weights_digest") == mrec["levels"][dl]["weights_digest"]
        out["hashes_ok"], out["digest_ok"] = hashes_ok, digest_ok
        out["card_end"] = card_state(int(H["card"]))
        out["meta"] = _meta()
        atomic_write_json(od / "verify_cli.json", out)
        if not (hashes_ok and digest_ok):
            raise SystemExit(f"verify_mask.py alone: hashes {hashes_ok}, digest {digest_ok}: stop and report")
        ok = True
    finally:
        _account(cfg, "verify-cli", t0, ok)
    return od / "verify_cli.json"


# ============================================================================ Tasks B and C: the step-18 model
def _load_pair(cfg: dict):
    """The verified dense Qwen3-8B (Part D's run config: the Study 2 pin) and step 18 materialized; parameter counts."""
    import torch

    from . import allocation_partd as pd
    from . import study2 as s2
    from .model import build_units, load_model, load_tokenizer
    from .pruning.masks import PruneState
    from .pruning.materialize import materialize

    Q = _H(cfg)["partd"]
    P, rc = _partd(cfg)
    pin8 = s2.model_rc(cfg, _H(cfg)["masks"]["model"])["model"]
    for k in ("name_or_path", "revision", "dtype", "attn_implementation"):
        if str(rc["model"].get(k)) != str(pin8.get(k)):
            raise SystemExit(f"Part D's run config differs from the Study 2 pin in {k}: {rc['model'].get(k)} != {pin8.get(k)}")
    files = pd.model_record(P)
    s18 = step18(cfg)
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    model = load_model(rc)
    torch.cuda.synchronize(dev)
    tok = load_tokenizer(rc)
    units = build_units(model, "structured", rc["pruning"].get("eligible", []))
    total = int(sum(p.numel() for p in model.parameters()))
    st = PruneState(units, "structured")
    st.load(s18["mask_file"])
    if sha256_file(s18["mask_file"]) != Q["mask_sha256"]:
        raise SystemExit("the step-18 mask file changed")
    tm = time.perf_counter()
    mat, info = materialize(model, st, rc)
    torch.cuda.synchronize(dev)
    n_mat = int(sum(p.numel() for p in mat.parameters()))
    counts = {"dense_parameters": total, "materialized_parameters": n_mat, "removed": total - n_mat,
              "dense_ok": total == int(Q["total_parameters"]), "materialized_ok": n_mat == int(Q["materialized_parameters"]),
              "removed_ok": total - n_mat == int(Q["params_removed"]), "materialize_info": info,
              "materialize_seconds": time.perf_counter() - tm, "load_seconds": tm - t0,
              "channels_kept_per_layer": [int(st.masks[u.name].sum().item()) for u in units]}
    if not (counts["dense_ok"] and counts["materialized_ok"] and counts["removed_ok"]):
        raise SystemExit(f"parameter counts do not match: {counts}: stop and report")
    return {"model": model, "mat": mat, "tok": tok, "units": units, "state": st, "rc": rc, "pin": rc["model"],
            "weights": files, "step18": s18, "counts": counts}


def logits_check(cfg: dict, pair: dict) -> dict:
    """Step 18 materialized against the masked full-width model (dense weights x the channel mask), on the plan's three
    prompts; the dense model's logits for scale. The dense weights are restored and fingerprinted afterwards."""
    import torch

    from .pruning.masks import DenseStore, PruneState
    from .pruning.reload import fingerprint

    L = _H(cfg)["logits_check"]
    model, mat, tok, units, st = pair["model"], pair["mat"], pair["tok"], pair["units"], pair["state"]
    dev = next(model.parameters()).device
    ids = [tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for p in L["prompts"]]

    def logits(m):
        with torch.no_grad():
            return [m(input_ids=x, use_cache=False).logits[0].float() for x in ids]

    fp0 = fingerprint(units)
    store = DenseStore(units)
    ld = logits(model)
    st.apply(store)
    lm = logits(model)
    lt = logits(mat)
    PruneState(units, "structured").apply(store)  # every channel kept: the dense weights back
    restored = fingerprint(units) == fp0
    del store
    gc.collect()
    torch.cuda.empty_cache()
    if not restored:
        raise SystemExit("the dense weights did not restore after the masked logits: stop")
    rows = []
    for i, p in enumerate(L["prompts"]):
        rows.append({"prompt": p, "tokens": int(ids[i].shape[1]), "materialized_vs_masked": logit_metrics(lm[i], lt[i]),
                     "masked_vs_dense": logit_metrics(ld[i], lm[i])})
    pos = sum(r["tokens"] for r in rows)
    agree = sum(r["materialized_vs_masked"]["top1_agree"] for r in rows) / pos
    ok = all(r["materialized_vs_masked"]["rel_l2"] <= float(L["rel_l2_max"]) for r in rows) and agree >= float(L["top1_agreement_min"])
    res = {"prompts": rows, "positions": pos, "top1_agreement": agree, "rel_l2_max": float(L["rel_l2_max"]),
           "top1_agreement_min": float(L["top1_agreement_min"]), "pass": ok, "dense_restored": restored}
    if not ok:
        raise SystemExit(f"the materialized model's logits are outside the plan's bf16 tolerance: {res}: stop and report")
    return res


def bench(cfg: dict) -> Path:
    import statistics

    import torch

    from .live_bench import _once, _ratio_ci
    from .pruning.materialize import param_bytes

    H, B = _H(cfg), _H(cfg)["bench"]
    plan = require_plan(cfg)
    st0 = guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    ok = False
    try:
        pair = _load_pair(cfg)
        model, mat = pair["model"], pair["mat"]
        dev = next(model.parameters()).device
        lc = logits_check(cfg, pair)
        emb = int(model.get_input_embeddings().weight.numel())
        out_emb = model.get_output_embeddings()
        tied = bool(getattr(model.config, "tie_word_embeddings", False))
        total, removed = pair["counts"]["dense_parameters"], pair["counts"]["removed"]
        cei = ceiling(removed, total, emb)
        models = {"dense": model, "step18": mat}
        names = list(models)
        wbytes = {n: int(param_bytes(m)) for n, m in models.items()}
        bs, L, G = int(B["batch_size"]), int(B["prompt_len"]), int(B["gen_tokens"])
        warm, reps = int(B["warmup"]), int(B["rounds"])
        g = torch.Generator().manual_seed(0)  # = live_bench: the same random prompt token ids for both models
        ids = torch.randint(100, max(101, model.config.vocab_size - 1), (bs, L), generator=g).to(dev)
        gc.collect()
        torch.cuda.empty_cache()
        st_pre = guard(cfg)  # nothing else on the card right before measuring
        tw = time.perf_counter()
        for n in names:
            for _ in range(warm):
                _once(models[n], ids, G, dev)
        warm_s = time.perf_counter() - tw
        st_warm = card_state(int(H["card"]))
        pre = {n: [] for n in names}
        dec = {n: [] for n in names}
        order = []
        tr = time.perf_counter()
        for r in range(reps):  # = live_bench: the starting model rotates every round
            ro = []
            for k in range(len(names)):
                n = names[(r + k) % len(names)]
                p, d = _once(models[n], ids, G, dev)
                pre[n].append(p)
                dec[n].append(d)
                ro.append(n)
            order.append(ro)
        rounds_s = time.perf_counter() - tr
        st_rounds = card_state(int(H["card"]))
        peak = {}
        for n in names:  # = live_bench's peak memory: weight bytes + the peak extra allocation of one run
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
            _once(models[n], ids, G, dev)
            peak[n] = int(wbytes[n] + (torch.cuda.max_memory_allocated(dev) - base))
        F4 = int(B["first_rounds"])
        series = {"prefill": pre, "decode": dec}
        ratios = {}
        for key, s in series.items():
            med, lo, hi = _ratio_ci(s["step18"], s["dense"], int(B["bootstrap"]), int(B["bootstrap_seed"]))
            r4 = np.asarray(s["step18"][:F4]) / np.asarray(s["dense"][:F4])
            ratios[key] = {"median": med, "ci95": [lo, hi], "decision": decide(hi, float(B["faster_below"]), float(B["target_at_most"])),
                           "faster": hi < float(B["faster_below"]), "meets_5pct_target": hi <= float(B["target_at_most"]),
                           "whole_interval_above_1": lo > 1.0,
                           "per_round_ratio": (np.asarray(s["step18"]) / np.asarray(s["dense"])).tolist(),
                           "first_rounds": {"rounds": F4, "median_ratio": float(np.median(r4)),
                                            "median_dense_ms": float(statistics.median(s["dense"][:F4])),
                                            "median_step18_ms": float(statistics.median(s["step18"][:F4]))}}
        per_model = {n: {"parameters": int(sum(p.numel() for p in models[n].parameters())), "weights_bytes": wbytes[n],
                         "peak_memory_bytes": peak[n], "prefill_ms": pre[n], "decode_ms_per_token": dec[n],
                         "prefill_ms_median": statistics.median(pre[n]), "decode_ms_per_token_median": statistics.median(dec[n]),
                         "prefill_iqr": float(np.subtract(*np.percentile(pre[n], [75, 25]))),
                         "decode_iqr": float(np.subtract(*np.percentile(dec[n], [75, 25])))} for n in names}
        mem = {"weights_ratio": wbytes["step18"] / wbytes["dense"], "weights_saved_bytes": wbytes["dense"] - wbytes["step18"],
               "peak_ratio": peak["step18"] / peak["dense"], "peak_saved_bytes": peak["dense"] - peak["step18"]}
        res = {"label": LABEL, "plan": plan, "pin": pair["pin"], "weights": pair["weights"], "step18": pair["step18"],
               "counts": pair["counts"], "logits_check": lc,
               "ceiling": {"removed": removed, "total": total, "input_embedding": emb, "tied_embeddings": tied,
                           "output_embedding": int(out_emb.weight.numel()) if out_emb is not None else None,
                           "value": cei, "formula": "removed / (all parameters - input embedding)"},
               "settings": {"batch_size": bs, "prompt_len": L, "gen_tokens": G, "warmup": warm, "rounds": reps,
                            "prompt": "torch.randint(100, vocab_size - 1, (1, 512), generator=torch.Generator().manual_seed(0))",
                            "prompt_ids_sha256": hashlib.sha256(ids.cpu().numpy().astype(np.int64).tobytes()).hexdigest(),
                            "dtype": pair["rc"]["model"].get("dtype"), "attn_implementation": pair["rc"]["model"].get("attn_implementation"),
                            "device": torch.cuda.get_device_name(dev), "bootstrap": int(B["bootstrap"]),
                            "bootstrap_seed": int(B["bootstrap_seed"]), "order": order,
                            "functions": "capprune.live_bench._once, _ratio_ci (unchanged); peak memory as live_bench"},
               "models": per_model, "ratios": ratios, "memory": mem,
               "timing": {"warmup_seconds": warm_s, "rounds_seconds": rounds_s},
               "card": {"start": st0, "before_rounds": st_pre, "after_warmup": st_warm, "after_rounds": st_rounds,
                        "end": card_state(int(H["card"]))},
               "meta": _meta()}
        atomic_write_json(od / "bench.json", res)
        ok = True
    finally:
        _account(cfg, "bench", t_start, ok)
    return od / "bench.json"


def fqa(cfg: dict) -> Path:
    import torch

    from . import study2 as s2
    from . import study2_generation as s2g
    from .confirmatory import _read_jsonl
    from .eval.freebaseqa import evaluate
    from .nm_generation import dev_rows, paired
    from .population_regate import population_bounds

    H, F = _H(cfg), _H(cfg)["fqa"]
    G = cfg["study2_generation"]
    GF = G["fqa"]
    plan = require_plan(cfg)
    st0 = guard(cfg)
    t_start = time.time()
    od = out_dir(cfg)
    ok = False
    try:
        dd = data_dir(s2.model_rc(cfg, H["masks"]["model"]))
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
        dev_ids = s2g.dev_split(cfg)
        rows = dev_rows(_read_jsonl(fp), dev_ids)
        fewshot = _read_jsonl(fsp)
        rec_p = resolve_path(cfg, F["dense_record"])
        if sha256_file(rec_p) != F["dense_record_sha256"]:
            raise SystemExit(f"{rec_p} differs from its pinned hash")
        recorded = read_json(rec_p)
        pair = _load_pair(cfg)
        model, mat, tok = pair["model"], pair["mat"], pair["tok"]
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

        a, ta = run(model)
        b, tb = run(model)
        diff_ab = [q for q in a if a[q] != b[q]]
        diff_rec = [q for q in a if a[q] != recorded.get(q)]
        c, tc = run(mat)
        (od / "fqa").mkdir(parents=True, exist_ok=True)
        atomic_write_json(od / "fqa" / "dense_fqa.json", a)
        atomic_write_json(od / "fqa" / "step18_fqa.json", c)
        if diff_ab or diff_rec or set(recorded) != set(a):
            raise SystemExit(f"dense FreebaseQA: {len(diff_ab)} items differ between two runs, {len(diff_rec)} from the "
                             "recorded answers: stop and report")
        qids = sorted(a)
        dv = np.array([a[q]["correct"] for q in qids])
        cv = np.array([c[q]["correct"] for q in qids])
        pr = paired({q: a[q]["correct"] for q in qids}, {q: c[q]["correct"] for q in qids})
        lo, hi = paired_bootstrap(dv, cv, int(F["bootstrap"]), int(F["bootstrap_seed"]))
        al = float(G["alpha"])
        lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], al, al)
        changed = [{"qid": q, "answers": next(x["answers"] for x in rows if x["qid"] == q), "dense": a[q]["pred"],
                    "step18": c[q]["pred"]} for q in qids if a[q]["correct"] and not c[q]["correct"]][:15]
        res = {"label": LABEL, "plan": plan, "pin": pair["pin"], "weights": pair["weights"], "step18": pair["step18"],
               "counts": pair["counts"],
               "items": {"file": str(fp), "file_sha256": sha256_file(fp), "fewshot_file": str(fsp),
                         "fewshot_sha256": sha256_file(fsp), "fewshot_n": len(fewshot), "dev_n": len(rows),
                         "dev_sha256": G["dev_sha256"], "split_file": str(resolve_path(cfg, G["split_file"])),
                         "max_new_tokens": mnt, "initial_bs": ibs},
               "dense": {"accuracy": float(dv.mean()), "correct": int(dv.sum()), "identical_runs": not diff_ab,
                         "equals_recorded": not diff_rec, "recorded_file": str(rec_p), "answers_file": str(od / "fqa" / "dense_fqa.json"),
                         "answers_sha256": sha256_file(od / "fqa" / "dense_fqa.json"), "seconds": [ta, tb]},
               "step18_fqa": {"accuracy": float(cv.mean()), "correct": int(cv.sum()), "answers_file": str(od / "fqa" / "step18_fqa.json"),
                              "answers_sha256": sha256_file(od / "fqa" / "step18_fqa.json"), "seconds": tc},
               "paired": {**pr, "bootstrap_ci95_points": [lo, hi], "bootstrap": int(F["bootstrap"]),
                          "bootstrap_seed": int(F["bootstrap_seed"]), "cp_bounds_points": [100 * lb, 100 * ub],
                          "alpha_each_side": al},
               "examples_lost": changed, "partd_mmlu_row": pair["step18"]["mmlu_row"],
               "card": {"start": st0, "end": card_state(int(H["card"]))}, "meta": _meta()}
        atomic_write_json(od / "fqa.json", res)
        ok = True
    finally:
        _account(cfg, "fqa", t_start, ok)
    return od / "fqa.json"


# ============================================================================ tables (CPU)
def _mb(b: float) -> str:
    return f"{b / 2**20:,.0f} MiB"


def tables(cfg: dict) -> Path:
    od = out_dir(cfg)
    lines = []
    if (od / "masks.json").exists():
        M = read_json(od / "masks.json")
        lines += ["## Task A", "", "| model | level | mask hash (= recorded) | zeroed | share of all | file | bytes | file SHA-256 |",
                  "|---|---|---|---|---|---|---|---|"]
        for key, m in M["models"].items():
            for name, lr in m["levels"].items():
                f = lr.get("file") or {}
                lines.append(f"| {key} | {name} | `{lr['mask_hash']}` ({lr['match']}) | {lr['zeroed']:,} | {100 * lr['share_of_all']:.2f} % | "
                             f"{Path(f['path']).name if f else '(check only)'} | {f.get('bytes', '')} | `{f.get('sha256', '')}` |")
        lines.append("")
    if (od / "bench.json").exists():
        R = read_json(od / "bench.json")
        lines += ["## Task B", "", "| measure | dense | step 18 | median ratio | 95 % CI | decision | first 4 rounds (ratio) |",
                  "|---|---|---|---|---|---|---|"]
        for key, lab, col in (("prefill", "prefill, ms", "prefill_ms_median"), ("decode", "decode, ms per token", "decode_ms_per_token_median")):
            r = R["ratios"][key]
            lines.append(f"| {lab} | {R['models']['dense'][col]:.3f} | {R['models']['step18'][col]:.3f} | {r['median']:.4f} | "
                         f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['decision']} | {r['first_rounds']['median_ratio']:.4f} |")
        lines += ["", "| memory | dense | step 18 | step 18 / dense |", "|---|---|---|---|",
                  f"| weights | {R['models']['dense']['weights_bytes']:,} B ({_mb(R['models']['dense']['weights_bytes'])}) | "
                  f"{R['models']['step18']['weights_bytes']:,} B ({_mb(R['models']['step18']['weights_bytes'])}) | {100 * R['memory']['weights_ratio']:.2f} % |",
                  f"| peak | {R['models']['dense']['peak_memory_bytes']:,} B ({_mb(R['models']['dense']['peak_memory_bytes'])}) | "
                  f"{R['models']['step18']['peak_memory_bytes']:,} B ({_mb(R['models']['step18']['peak_memory_bytes'])}) | {100 * R['memory']['peak_ratio']:.2f} % |", ""]
        lines += ["Per round (ms; prefill, decode per token):", "", "| round | first | dense prefill | step 18 prefill | ratio | dense decode | step 18 decode | ratio |",
                  "|---|---|---|---|---|---|---|---|"]
        for i in range(len(R["models"]["dense"]["prefill_ms"])):
            d, s = R["models"]["dense"], R["models"]["step18"]
            lines.append(f"| {i + 1} | {R['settings']['order'][i][0]} | {d['prefill_ms'][i]:.3f} | {s['prefill_ms'][i]:.3f} | "
                         f"{s['prefill_ms'][i] / d['prefill_ms'][i]:.4f} | {d['decode_ms_per_token'][i]:.4f} | "
                         f"{s['decode_ms_per_token'][i]:.4f} | {s['decode_ms_per_token'][i] / d['decode_ms_per_token'][i]:.4f} |")
        lines.append("")
    if (od / "fqa.json").exists():
        Q = read_json(od / "fqa.json")
        p = Q["paired"]
        lines += ["## Task C", "", "| model | FreebaseQA EM | loss (points) | lost / gained | bootstrap 95 % CI | SE | CP bound |", "|---|---|---|---|---|---|---|",
                  f"| dense | {100 * Q['dense']['accuracy']:.2f} % | | | | | |",
                  f"| step 18 | {100 * Q['step18_fqa']['accuracy']:.2f} % | {p['loss_points']:+.2f} | {p['lost']} / {p['gained']} | "
                  f"[{p['bootstrap_ci95_points'][0]:+.2f}, {p['bootstrap_ci95_points'][1]:+.2f}] | {p['se_points']:.2f} | "
                  f"[{p['cp_bounds_points'][0]:+.2f}, {p['cp_bounds_points'][1]:+.2f}] |", ""]
    if (od / "gpu_time.jsonl").exists():
        lines += [f"GPU time: {json.dumps(gpu_hours(cfg))}", ""]
    p = od / "tables.md"
    atomic_write_text(p, "\n".join(lines) + "\n")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capprune.hw_followup", description=__doc__.split("\n")[0])
    ap.add_argument("phase", choices=["check", "masks", "verify-cli", "bench", "fqa", "tables"])
    ap.add_argument("--config", default=str(REPO / "configs" / "hw_followup.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    fn = {"check": check, "masks": masks, "verify-cli": verify_cli, "bench": bench, "fqa": fqa, "tables": tables}[a.phase]
    print(fn(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
