"""Factual-QA check of Study 2's certified levels: EXPLORATORY, post hoc, descriptive (docs/study2_generation_plan.md).
It changes nothing in docs/study2_report.md, and nothing here is certified.

Question: Study 2 certified MMLU accuracy only. Do the certified models also keep their factual-QA accuracy?

* Items: the nm-generation run's FreebaseQA DEV split (2,000 items, hash 68bdc903...; docs/nm_generation_split.json).
  HELD and ``fqa_dev.jsonl`` are never scored.
* Scorer: ``eval/freebaseqa.py`` unchanged, as in the nm-generation run (5 exemplars, greedy, at most 24 new tokens,
  exact match; batches of 32, a batch-size change after an out-of-memory error stops the run).
* Models: Study 2's four (Qwen3-4B, Qwen3-8B, Qwen3-14B, Granite-3.3-8B-Instruct), each loaded on one card: dense (two
  runs, identical answers required), then for each calibration seed the run's certified level and its first failing
  level (docs/study2_report.md section 1, checked against each run's ``claim.json``). Every mask is regenerated with
  the freeze's procedure and must equal its frozen hash before it is scored.
* Recorded: FreebaseQA accuracy, the paired loss against dense, items lost and gained, the loss's standard error, the
  one-sided 95 % Clopper-Pearson union bound (description only); WikiText-2 test perplexity relative to dense; C4
  perplexity against the freeze's record.

``capprune study2-generation <phase>``:
* ``run --cards 0,1``  (GPU) refuses unless the plan is committed unchanged; per card, one worker per model in turn.
* ``analyze``          (CPU) the table and the reading ("kept" count out of 12).
* ``worker``           (internal) one model on one card, driven over stdin and stdout by ``run``.

Every evaluation is written when it finishes, keyed by its id; a restart continues (a restarted worker scores dense
FreebaseQA once more and requires the recorded answers). While ``<out_dir>/STOP`` exists no new task is handed out.
"""
from __future__ import annotations

import gc
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import nm_ladder as nl
from . import study2 as s2
from . import unstructured_feasibility as uf
from .config import data_dir, resolve_path
from .confirmatory import _git, _read_jsonl, set_sha
from .nm_generation import dev_rows, paired
from .utils.io import atomic_write_json, read_json, sha256_file
from .utils.log import get_logger

log = get_logger("study2_generation")
LABEL = ("EXPLORATORY, post hoc, descriptive (Study 2's frozen masks; FreebaseQA DEV, 2,000 items; nothing here is "
         "certified; docs/study2_report.md is unchanged)")
REPO = Path(__file__).resolve().parents[1]
PROTO = "@@S2G@@ "
ROLES = ("certified", "first_failure")


def _G(cfg: dict) -> dict:
    return cfg["study2_generation"]


def out_dir(cfg: dict) -> Path:
    return resolve_path(cfg, _G(cfg)["out_dir"])


_CODE_FILES = ("capprune/study2_generation.py", "capprune/nm_generation.py", "capprune/eval/freebaseqa.py",
               "capprune/eval/perplexity.py", "capprune/pruning/wanda.py", "capprune/pruning/masks.py",
               "capprune/study2.py")
_PROCESS_GIT: dict = {}


def process_git() -> dict:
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
def eval_id(key: str, seed: int, name: str) -> str:
    return f"{key}_seed{int(seed)}_{name}"


def specs(cfg: dict) -> dict[str, list[dict]]:
    """Per model, its pruned evaluations in order: the three certified levels (seeds 0, 1, 2), then the three first
    failing levels."""
    out = {}
    for key, runs in _G(cfg)["runs"].items():
        out[key] = [{"id": eval_id(key, int(s), runs[s][i]), "model": key, "seed": int(s), "name": runs[s][i], "role": role}
                    for i, role in enumerate(ROLES) for s in sorted(runs, key=int)]
    return out


def level_of(fl: dict, key: str, seed: int, name: str) -> dict:
    hit = [e for e in fl["models"][key]["seeds"][str(int(seed))] if e["name"] == name]
    if len(hit) != 1:
        raise SystemExit(f"{key} seed {seed}: {name} is not a frozen level")
    return hit[0]


def kept(loss_points: float | None, limit_points: float) -> str | None:
    """The reading for one run: "kept" if the FreebaseQA loss at the certified level is at most the limit."""
    if loss_points is None:
        return None
    return "kept" if float(loss_points) <= float(limit_points) + 1e-9 else "not kept"


def check_runs_against_claims(runs: dict[str, dict[str, list[str]]], claims: dict[str, dict[str, dict]]) -> list[str]:
    """Every configured (certified, first failing) pair must equal the run's recorded claim and first failure."""
    bad = []
    for key, by_seed in runs.items():
        for s, (c, f) in by_seed.items():
            rec = claims[key][s]
            if rec["claim"] != c or rec["first_failure"] != f:
                bad.append(f"{key} seed {s}: configured {c}/{f}, recorded {rec['claim']}/{rec['first_failure']}")
    return bad


# ============================================================================ records and refusals
def freeze_list(cfg: dict) -> dict:
    p = resolve_path(cfg, cfg["study2"]["out_dir"]) / "freeze_list.json"
    h = sha256_file(p)
    if h != _G(cfg)["freeze_list_sha256"]:
        raise SystemExit(f"the Study 2 freeze list hashes to {h[:16]}, not {_G(cfg)['freeze_list_sha256'][:16]}")
    return read_json(p)


def recorded_claims(cfg: dict) -> dict[str, dict[str, dict]]:
    root = resolve_path(cfg, cfg["study2"]["out_dir"]) / "confirm"
    return {key: {s: read_json(root / key / "runs" / f"seed{s}" / "claim.json") for s in by_seed}
            for key, by_seed in _G(cfg)["runs"].items()}


def dev_split(cfg: dict) -> list[str]:
    G = _G(cfg)
    sp = json.loads(resolve_path(cfg, G["split_file"]).read_text(encoding="utf-8"))
    ids = sp["dev"]["ids"]
    if set_sha(ids) != G["dev_sha256"] or sp["dev"]["sha256"] != G["dev_sha256"] or len(ids) != int(G["fqa"]["dev_size"]):
        raise SystemExit("the DEV split does not match its hash")
    return ids


def plan_record(cfg: dict) -> dict:
    pf = resolve_path(cfg, _G(cfg)["plan_file"])
    rel = pf.resolve().relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"commit {rel} (unchanged) first: no pruned model is scored before the plan")
    bad = check_runs_against_claims(_G(cfg)["runs"], recorded_claims(cfg))
    if bad:
        raise SystemExit("the configured levels differ from the recorded claims: " + "; ".join(bad))
    return {"path": rel, "commit": commit, "sha256": sha256_file(pf)}


# ============================================================================ the worker (one model, one card)
class ModelCard:
    def __init__(self, cfg: dict, key: str):
        import torch
        from safetensors.torch import load_file

        from .eval.perplexity import stream_to_windows
        from .model import build_units, load_model, load_tokenizer
        from .pruning.masks import LiveDenseStore
        from .pruning.reload import fingerprint
        from .study2_groundwork import c4_tokens_rc

        self.cfg, self.G, self.key = cfg, _G(cfg), key
        self.rc = s2.model_rc(cfg, key)
        self.fl = freeze_list(cfg)
        M = s2._M(self.rc)
        files = uf.verify_model_files(M)
        if files["files"] != self.fl["models"][key]["weights"]:
            raise SystemExit(f"{key}: the weight files differ from the Study 2 freeze list")
        self.snap = uf.snapshot_dir(M)
        self.pool, self.seed_win, _, cal_sha = s2.load_calibration(cfg, key)
        if cal_sha != self.fl["models"][key]["calibration_sha256"]:
            raise SystemExit(f"{key}: the calibration record differs from the Study 2 freeze list")
        _, self.ppl_windows, _ = c4_tokens_rc(self.rc)
        dd = data_dir(self.rc)
        man = read_json(dd / "manifest.json")

        def verified(name: str, pinned: str | None = None) -> Path:
            p = dd / name
            h = sha256_file(p)
            if h != man["files"][name]["sha256"] or (pinned and h != pinned):
                raise SystemExit(f"{p} differs from its manifest or its pinned hash")
            return p

        F = self.G["fqa"]
        self.fqa_rows = dev_rows(_read_jsonl(verified(F["file"], F["file_sha256"])), dev_split(cfg))
        self.fqa_fewshot = _read_jsonl(verified(F["fewshot_file"], F["fewshot_sha256"]))
        W = self.G["wikitext"]
        self.wiki = stream_to_windows(load_file(str(verified(W["file"])))["tokens"].long(),
                                      int(self.rc["data"]["wikitext"].get("seq_len", 2048)))
        self.torch = torch
        self.dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        uuid = str(getattr(props, "uuid", ""))
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        self.card = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "device_order": os.environ.get("CUDA_DEVICE_ORDER"), "name": torch.cuda.get_device_name(0),
                     "uuid": uuid, "index": None}
        for i, u in nl.card_uuids().items():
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
        self.units = build_units(self.model, "unstructured", cfg["pruning"]["eligible"])
        self.total = int(sum(p.numel() for p in self.model.parameters()))
        if self.total != int(self.fl["models"][key]["parameters"]):
            raise SystemExit(f"{key}: {self.total} parameters, the freeze list says {self.fl['models'][key]['parameters']}")
        self.load_seconds = time.perf_counter() - t0
        self.live = LiveDenseStore(self.units)
        self.fp0 = fingerprint(self.units)
        self.dirty = False
        self.bs = int(cfg["study2"]["calibration"]["batch_size"])
        self.freeze_dir = resolve_path(cfg, cfg["study2"]["out_dir"]) / key / "freeze"
        self.od = out_dir(cfg) / key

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

    def fqa(self) -> tuple[dict, float]:
        from .eval.freebaseqa import evaluate

        F = self.G["fqa"]
        store: dict = {}
        t0 = time.perf_counter()
        res = evaluate(self.model, self.tok, self.fqa_rows, self.fqa_fewshot, store, int(F["max_new_tokens"]), int(F["initial_bs"]))
        self.torch.cuda.synchronize()
        if store:
            raise SystemExit(f"FreebaseQA's batch size changed after an out-of-memory error ({store}): stop and report")
        if set(res) != {r["qid"] for r in self.fqa_rows}:
            raise SystemExit("FreebaseQA returned a different item set")
        return {q: {"pred": str(v["pred"]), "correct": bool(v["correct"])} for q, v in sorted(res.items())}, time.perf_counter() - t0

    def wikitext(self) -> tuple[float, float, int | None]:
        from .eval.perplexity import perplexity

        store: dict = {}
        t0 = time.perf_counter()
        v = perplexity(self.model, self.wiki, store, "wikitext_bs", int(self.G["wikitext"]["initial_bs"]))
        return float(v), time.perf_counter() - t0, store.get("wikitext_bs")

    def c4(self) -> tuple[float, float]:
        from .eval.perplexity import perplexity

        t0 = time.perf_counter()
        v = perplexity(self.model, self.ppl_windows, {}, "ppl", initial_bs=4)  # = the freeze's call
        return float(v), time.perf_counter() - t0

    # ---- dense
    def dense(self) -> dict:
        """Dense FreebaseQA twice (identical answers required), WikiText-2 and C4 perplexity; on a restart, once more
        (it must equal the recorded answers)."""
        p = self.od / "dense.json"
        ap = self.od / "dense_fqa.json"
        if p.exists():
            r = read_json(p)
            if sha256_file(ap) != r["answers_sha256"] or not r["identical"]:
                raise SystemExit(f"{key_of(p)}: the dense record does not verify")
            r["answers"] = read_json(ap)
            self.restore()
            a, t = self.fqa()
            diff = [q for q in a if a[q] != r["answers"][q]]
            with open(self.od / "dense_recheck.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": time.time(), "card": self.card["index"], "identical": not diff,
                                     "items_differing": len(diff), "seconds": t, "commit": process_git()["commit"]}) + "\n")
            if diff:
                raise SystemExit(f"{self.key}: dense FreebaseQA in this process differs from the record on {len(diff)} items")
            return r
        self.restore()
        a, ta = self.fqa()
        b, tb = self.fqa()
        diff = [q for q in a if a[q] != b[q]]
        wiki, ws, wbs = self.wikitext()
        c4, cs = self.c4()
        frozen = read_json(self.freeze_dir / "model.json")["dense_ppl"]["value"]
        self.od.mkdir(parents=True, exist_ok=True)
        atomic_write_json(ap, a)
        r = {"label": LABEL, "model": self.key, "card": self.card, "n": len(a),
             "exact_match": sum(v["correct"] for v in a.values()) / len(a), "identical": not diff, "items_differing": len(diff),
             "differing_examples": [{"qid": q, "first": a[q], "second": b[q]} for q in diff[:10]],
             "answers_file": ap.name, "answers_sha256": sha256_file(ap),
             "wikitext2_ppl": wiki, "wikitext2_windows": int(self.wiki.shape[0]), "wikitext2_batch_after_oom": wbs,
             "c4_ppl": c4, "c4_ppl_freeze": frozen, "c4_equals_freeze": c4 == frozen,
             "seconds": {"fqa_first": ta, "fqa_second": tb, "wikitext2": ws, "c4": cs}, "load_seconds": self.load_seconds,
             "parameters": self.total, "meta": _meta()}
        atomic_write_json(p, r)
        if diff:
            raise SystemExit(f"{self.key}: two dense FreebaseQA runs gave different answers on {len(diff)} items: stop and report")
        r["answers"] = a
        return r

    # ---- one pruned model
    def evaluate(self, sp: dict, dense: dict, plan: dict) -> dict:
        from .population_regate import population_bounds
        from .pruning.masks import PruneState
        from .pruning.wanda import sequential_wanda

        ed = self.od / sp["id"]
        if (ed / "result.json").exists():
            return read_json(ed / "result.json")
        ed.mkdir(parents=True, exist_ok=True)
        e = level_of(self.fl, self.key, sp["seed"], sp["name"])
        level = float(e["level"])
        rest = self.restore()
        st = PruneState(self.units, "unstructured", mask_device="cpu")
        gc.collect()
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        sequential_wanda(self.model, st, self.live, self.pool[self.seed_win[int(sp["seed"])]], level, self.cfg,
                         batch_size=self.bs, cache_inputs=True, offload_masks=True)  # = study2.freeze
        self.torch.cuda.synchronize()
        self.dirty = True
        prune_s, peak = time.perf_counter() - t0, int(self.torch.cuda.max_memory_allocated(self.dev))
        mh = uf.mask_hash(st.masks)
        stats = uf.mask_stats(st, self.units, level, self.total)
        del st
        gc.collect()
        if not stats["per_row_exact"] or stats["masked_weights_not_zero"]:
            raise SystemExit(f"{sp['id']}: the mask is not the per-row sparsity or is not applied: stop")
        if mh != e["mask_hash"]:
            raise SystemExit(f"{sp['id']}: the regenerated mask {mh[:16]} differs from the frozen {e['mask_hash'][:16]}: stop")
        mp = ed / "mask.json"
        if mp.exists():
            if read_json(mp)["mask_hash"] != mh:
                raise SystemExit(f"{sp['id']}: the regenerated mask differs from the persisted one: stop")
            regenerated = True
        else:
            atomic_write_json(mp, {"label": LABEL, "spec": sp, "mask_hash": mh, "frozen_hash": e["mask_hash"],
                                   "zeroed": stats["zeroed"], "share_of_all": stats["share_of_all"], "card": self.card,
                                   "prune_seconds": prune_s, "meta": _meta()})
            regenerated = False
        res, fqa_s = self.fqa()
        wiki, wiki_s, wbs = self.wikitext()
        c4, c4_s = self.c4()
        frozen_c4 = read_json(self.freeze_dir / "levels" / f"seed{int(sp['seed'])}_{sp['name']}.json")["ppl"]["value"]
        pr = paired({q: v["correct"] for q, v in dense["answers"].items()}, {q: v["correct"] for q, v in res.items()})
        a = float(self.G["alpha"])
        lb, ub = population_bounds(pr["n"], pr["lost"], pr["gained"], a, a)
        atomic_write_json(ed / "fqa.json", res)
        r = {"label": LABEL, "id": sp["id"], "spec": sp, "level": level, "card": self.card, "mask_hash": mh,
             "frozen_hash": e["mask_hash"], "matches_frozen": True, "zeroed": stats["zeroed"],
             "share_of_all": stats["share_of_all"], "layer_sparsity": stats["layer_sparsity"],
             "fqa": {**pr, "accuracy": pr["correct"] / pr["n"], "dense_accuracy": pr["dense_correct"] / pr["n"],
                     "cp_bounds_points": [100 * lb, 100 * ub], "answers_file": "fqa.json",
                     "answers_sha256": sha256_file(ed / "fqa.json")},
             "wikitext2": {"ppl": wiki, "dense_ppl": dense["wikitext2_ppl"], "ratio": wiki / dense["wikitext2_ppl"],
                           "batch_after_oom": wbs},
             "c4": {"ppl": c4, "dense_ppl": dense["c4_ppl"], "ratio": c4 / dense["c4_ppl"], "freeze_ppl": frozen_c4,
                    "equals_freeze": c4 == frozen_c4},
             "seconds": {"prune": prune_s, "fqa": fqa_s, "wikitext2": wiki_s, "c4": c4_s,
                         "restore": (rest or {}).get("seconds")},
             "prune_peak_bytes": peak, "regenerated_after_restart": regenerated, "plan": plan, "meta": _meta()}
        atomic_write_json(ed / "result.json", r)
        return r


def key_of(p: Path) -> str:
    return p.parent.name


def _emit(obj: dict) -> None:
    sys.stdout.write(PROTO + json.dumps(obj) + "\n")
    sys.stdout.flush()


def worker(cfg: dict, key: str) -> int:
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
        plan = plan_record(cfg)
        mc = ModelCard(cfg, key)
        t0 = time.perf_counter()
        dense = mc.dense()
        _emit({"ready": mc.card, "model": key, "load_seconds": mc.load_seconds, "dense_seconds": time.perf_counter() - t0,
               "exact_match": dense["exact_match"], "identical": dense["identical"]})
        by_id = {sp["id"]: sp for sp in specs(cfg)[key]}
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("exit"):
                break
            t0 = time.perf_counter()
            r = mc.evaluate(by_id[msg["task"]], dense, plan)
            _emit({"done": msg["task"], "seconds": time.perf_counter() - t0, "fqa_loss": round(r["fqa"]["loss_points"], 2),
                   "lost": r["fqa"]["lost"], "gained": r["fqa"]["gained"], "wiki": round(r["wikitext2"]["ratio"], 3),
                   "c4_equals_freeze": r["c4"]["equals_freeze"]})
    except SystemExit as e:
        _emit({"error": str(e)})
        return 1
    except BaseException as e:  # noqa: BLE001
        import traceback

        _emit({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 1
    return 0


# ============================================================================ the driver
def task_done(cfg: dict, eid: str, key: str) -> bool:
    return (out_dir(cfg) / key / eid / "result.json").exists()


def gpu_hours(cfg: dict) -> dict:
    p = out_dir(cfg) / "gpu_time.jsonl"
    if not p.exists():
        return {}
    last: dict = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r["launch"], r["card"], r["model"])] = r
    out: dict = {}
    for (_, card, model), r in last.items():
        c = out.setdefault(str(card), {"uuid": r["uuid"], "hours": 0.0, "by_model": {}})
        c["hours"] += r["seconds"] / 3600
        c["by_model"][model] = c["by_model"].get(model, 0.0) + r["seconds"] / 3600
    out["total_hours"] = sum(v["hours"] for k, v in out.items() if k != "total_hours")
    return out


def _reader(proc, q: queue.Queue, card: int, model: str) -> None:
    for line in proc.stdout:
        if line.startswith(PROTO):
            q.put((card, model, json.loads(line[len(PROTO):])))
    q.put((card, model, {"eof": True}))


def run(cfg: dict, cards: list[int], config_path: str) -> Path:
    od = out_dir(cfg)
    process_git()
    plan_record(cfg)
    dev_split(cfg)
    budget = float(_G(cfg)["budget_hours"])
    past = gpu_hours(cfg).get("total_hours", 0.0)
    if past >= budget:
        raise SystemExit(f"the GPU budget is spent: {past:.2f} of {budget:.1f} hours recorded")
    g = nl.guard_cards(cards)
    S = specs(cfg)
    todo = {c: [(k, [sp["id"] for sp in S[k] if not task_done(cfg, sp["id"], k)]) for k in _G(cfg)["cards"][str(c)]] for c in cards}
    todo = {c: [(k, ids) for k, ids in v if ids] for c, v in todo.items()}
    cards = [c for c in cards if todo[c]]
    if not cards:
        log.info("nothing left to do")
        return od
    launch = time.strftime("%Y%m%d-%H%M%S")
    (od / "logs").mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue()
    acct = od / "gpu_time.jsonl"
    cur: dict[int, dict | None] = {c: None for c in cards}   # the card's live worker: model, proc, started, ids, in_flight
    closed: list[dict] = []                                   # finished workers (for the budget)
    error = stopped = None
    stop_file = od / "STOP"

    def account(w: dict, c: int, final: bool) -> None:
        with open(acct, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"launch": launch, "card": c, "model": w["model"], "uuid": g["cards"][c],
                                 "seconds": (w.get("ended") or time.time()) - w["started"], "tasks_done": w["n_done"],
                                 "final": final}) + "\n")

    def start(c: int) -> None:
        key, ids = todo[c].pop(0)
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(c), "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": str(REPO)}
        lf = open(od / "logs" / f"{launch}_card{c}_{key}.log", "a", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "-m", "capprune", "study2-generation", "worker", "--config", config_path,
                              "--model", key], cwd=str(REPO), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=lf, text=True, encoding="utf-8")
        cur[c] = {"model": key, "proc": p, "log": lf, "started": time.time(), "ids": list(ids), "done": set(),
                  "in_flight": None, "ready": False, "n_done": 0}
        threading.Thread(target=_reader, args=(p, q, c, key), daemon=True).start()
        log.info("card %d: %s started (%d evaluations)", c, key, len(ids))

    def finish(c: int) -> None:
        w = cur[c]
        try:
            w["proc"].stdin.write(json.dumps({"exit": True}) + "\n")
            w["proc"].stdin.flush()
            w["proc"].stdin.close()
        except OSError:
            pass
        try:
            w["proc"].wait(timeout=600)
        except subprocess.TimeoutExpired:
            w["proc"].kill()
        w["ended"] = time.time()
        w["log"].close()
        account(w, c, True)
        closed.append(w)
        log.info("card %d: %s finished (%.2f h)", c, w["model"], (w["ended"] - w["started"]) / 3600)
        cur[c] = None

    def spent() -> float:
        live = sum(time.time() - w["started"] for w in cur.values() if w)
        return past + (sum(w["ended"] - w["started"] for w in closed) + live) / 3600

    for c in cards:
        start(c)
    last_account = time.time()
    try:
        while True:
            if stop_file.exists() and not stopped:
                stopped = True
                log.info("STOP file found: no new tasks")
            if spent() >= budget and not stopped:
                stopped = "budget"
                log.warning("the GPU budget is reached (%.2f of %.1f hours): no new tasks", spent(), budget)
            for c in cards:
                w = cur[c]
                if w is None or not w["ready"] or w["in_flight"]:
                    continue
                nxt = None if stopped else next((i for i in w["ids"] if i not in w["done"]), None)
                if nxt is None:
                    finish(c)
                    if todo[c] and not stopped:
                        start(c)
                    continue
                w["in_flight"] = nxt
                w["proc"].stdin.write(json.dumps({"task": nxt}) + "\n")
                w["proc"].stdin.flush()
                log.info("card %d <- %s", c, nxt)
            if all(cur[c] is None for c in cards):
                break
            try:
                c, model, msg = q.get(timeout=300)
            except queue.Empty:
                if time.time() - last_account > 290:
                    for c2 in cards:
                        if cur[c2]:
                            account(cur[c2], c2, False)
                    last_account = time.time()
                continue
            w = cur.get(c)
            if w is None or w["model"] != model:
                continue  # a finished worker's end of stream
            if "ready" in msg:
                w["ready"] = True
                log.info("card %d %s ready (%.0f s load, %.0f s dense): exact match %.4f, identical %s", c, model,
                         msg["load_seconds"], msg["dense_seconds"], msg["exact_match"], msg["identical"])
            elif "done" in msg:
                w["done"].add(w["in_flight"])
                w["n_done"] += 1
                w["in_flight"] = None
                log.info("card %d done %s (%.0f s) %s", c, msg["done"], msg["seconds"],
                         {k: v for k, v in msg.items() if k not in ("done", "seconds")})
                account(w, c, False)
                last_account = time.time()
            elif "error" in msg:
                error = f"card {c} {model}: {msg['error']}"
                log.error("%s\n%s", error, msg.get("traceback", ""))
                break
            elif "eof" in msg:
                error = f"card {c} {model}: the worker exited unexpectedly (see its log)"
                break
    finally:
        for c in cards:
            if cur[c] is not None:
                finish(c)
    if error:
        raise SystemExit(error)
    if stopped == "budget":
        raise SystemExit(f"the GPU budget of {budget:.1f} hours is reached: stop and report")
    return od


# ============================================================================ analysis (CPU)
def analyze(cfg: dict) -> Path:
    od = out_dir(cfg)
    fl = freeze_list(cfg)
    lim = float(_G(cfg)["reading"]["limit_points"])
    models, runs = {}, []
    for key, sps in specs(cfg).items():
        dp = od / key / "dense.json"
        d = read_json(dp) if dp.exists() else None
        rec = [json.loads(x) for x in (od / key / "dense_recheck.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] \
            if (od / key / "dense_recheck.jsonl").exists() else []
        models[key] = None if d is None else {x: d[x] for x in ("card", "n", "exact_match", "identical", "items_differing",
                                                                 "wikitext2_ppl", "c4_ppl", "c4_ppl_freeze", "c4_equals_freeze",
                                                                 "seconds", "load_seconds")}
        if models[key] is not None:
            models[key]["rechecks"] = rec
        by_seed: dict[int, dict] = {}
        for sp in sps:
            p = od / key / sp["id"] / "result.json"
            r = read_json(p) if p.exists() else None
            e = level_of(fl, key, sp["seed"], sp["name"])
            cell = {"id": sp["id"], "name": sp["name"], "level": float(e["level"]), "share_of_all": e["share_of_all"],
                    "scored": r is not None}
            if r:
                cell.update({"card": r["card"]["index"], "matches_frozen": r["matches_frozen"], "fqa": {
                    k: r["fqa"][k] for k in ("n", "dense_correct", "correct", "lost", "gained", "loss_points", "se_points",
                                             "discordance", "accuracy", "dense_accuracy", "cp_bounds_points")},
                    "wikitext2_ratio": r["wikitext2"]["ratio"], "wikitext2_ppl": r["wikitext2"]["ppl"],
                    "c4_ratio": r["c4"]["ratio"], "c4_equals_freeze": r["c4"]["equals_freeze"],
                    "regenerated_after_restart": r["regenerated_after_restart"], "seconds": r["seconds"]})
            by_seed.setdefault(sp["seed"], {"model": key, "seed": sp["seed"]})[sp["role"]] = cell
        for s in sorted(by_seed):
            run = by_seed[s]
            c = run.get("certified", {})
            run["reading"] = kept((c.get("fqa") or {}).get("loss_points"), lim)
            runs.append(run)
    count = sum(1 for r in runs if r["reading"] == "kept")
    A = {"label": LABEL, "dev_sha256": _G(cfg)["dev_sha256"], "models": models, "runs": runs,
         "reading_rule": f"kept: FreebaseQA loss at the certified level at most {lim:g} points (point estimate)",
         "kept": count, "of": len(runs), "complete": all(r.get("reading") for r in runs),
         "gpu_hours": gpu_hours(cfg), "meta": _meta()}
    (od / "analysis").mkdir(parents=True, exist_ok=True)
    atomic_write_json(od / "analysis" / "analysis.json", A)
    (od / "analysis" / "analysis.md").write_text(render(A), encoding="utf-8")
    return od / "analysis" / "analysis.md"


def render(A: dict) -> str:
    L = [f"# Study 2's certified levels on FreebaseQA: analysis\n\n**{A['label']}**\n",
         f"Kept: **{A['kept']} of {A['of']}** runs ({A['reading_rule']}).\n",
         "| model | seed | level | zeroed (all) | FreebaseQA | loss (pts) | lost / gained | SE | bound | WikiText-2 ratio | reading |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in A["runs"]:
        for role in ("certified", "first_failure"):
            c = r.get(role) or {}
            if not c.get("scored"):
                L.append(f"| {r['model']} | {r['seed']} | {c.get('name', '-')} ({role}) | - | - | - | - | - | - | - | - |")
                continue
            f = c["fqa"]
            L.append(f"| {r['model']} | {r['seed']} | {100 * c['level']:g} % ({role.replace('_', ' ')}) | {100 * c['share_of_all']:.2f} % | "
                     f"{100 * f['dense_accuracy']:.2f} → {100 * f['accuracy']:.2f} % | {f['loss_points']:+.2f} | {f['lost']} / {f['gained']} | "
                     f"{f['se_points']:.2f} | [{f['cp_bounds_points'][0]:+.2f}, {f['cp_bounds_points'][1]:+.2f}] | "
                     f"{c['wikitext2_ratio']:.3f} | {r['reading'] if role == 'certified' else ''} |")
    L.append(f"\nGPU hours: {json.dumps(A['gpu_hours'])}")
    return "\n".join(L) + "\n"
