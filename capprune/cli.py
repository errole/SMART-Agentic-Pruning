"""Command-line interface: ``python -m capprune <command> ...``

  prepare    download/tokenize data into disjoint splits (+ pre-download the model)
  run        run or resume ONE run (method x target x seed)
  supervise  run/resume the whole matrix with crash/hang recovery (recommended)
  status     show progress of every run
  verify     integrity-check prepared data and all checkpoints
  report     aggregate finished runs into tables (CSV + Markdown)
  make-tiny  build a tiny random Qwen3 for offline smoke tests

  adaptive-fixture  write the deterministic CPU replay fixture
  adaptive-build    score dense + pruned candidates with the pipeline into a replay cache
  adaptive-replay   run the allocation policies on a replay cache and score them

  gate-design       choose the live capability gate's settings on development data
  live-bench        interleaved dense-vs-pruned latency/memory benchmark of each arm's selected checkpoint
  live-report       compare the arms of the live gate experiment
  gap-diagnostic    2x2 (pruning-time pool vs held-out) x (0-shot vs 5-shot) paired-loss diagnostic of one arm
  controller-check  send one real CAP-Prune prompt to the configured controller and validate the proposal
  fixed-state       compare controllers on frozen checkpoint states: prepare | record-models | query | score | report
  ranker            learned ranking of pruning actions: collect (GPU trajectories) | evaluate (selectors, CPU)
  gradient-live     gradient-only live run analysis: audit-data | register | freeze | diagnose | audit |
                    audit-materialized | report
  gradient-boundary compression boundary, gate-margin calibration, policy comparison: recover | margin-plan | audit |
                    calibrate | compare
  archive-checkpoints  rebuild + verify every accepted checkpoint of finished runs into an archive (runs are only read)
  population-regate retrospective population-level re-gating of finished runs (CPU): register | run
  pool-signals      4-letter log-probabilities on the gate pool and continuous paired signals: score | analyze
  screen-confirm    screen-then-confirm protocol: confirmation sample sizes per category: sizes
  confirmatory      the pre-registered confirmatory study: build-data (seal) | admissibility | freeze | confirm |
                    report | study (both models: primary, C1, C4, C6, S1-S4)
  matched-signals   equal-size actions of stall / ranker parents: KL vs. net flip as choice signals: register | score | analyze |
                    compare | after-rejection, tv-posthoc (post hoc)
  unstructured      EXPLORATORY uniform unstructured Wanda on Qwen3-1.7B and Qwen3-8B: attainability | models |
                    build-eval | run | analyze
  groundwork        EXPLORATORY study 2 groundwork (no benchmark item scored): wanda-speed | memory | exact-test |
                    letters | candidates | power | accounting
  study2            study 2 (docs/study2_plan.md, registered): calibration | tokens | cost | freeze | freeze-list |
                    dryrun | confirm (reads a sealed set once) | analyze
  allocation        EXPLORATORY allocation headroom search (Qwen3-4B): split | run --phase P --cards C |
                    attainability | select | analyze
  allocation-partd  EXPLORATORY Part D (Qwen3-8B, mask-only MLP channels): trajectory --card C | reference | score --card C
  nm-ladder         EXPLORATORY partial 2:4 ladder (Qwen3-8B): run --phase check|ladder --cards C | orders | analyze
  nm-generation     EXPLORATORY 2:4 generation check (Qwen3-8B, FreebaseQA): split | run --phase check|main --cards C | analyze
  study2-generation EXPLORATORY post hoc: Study 2's certified levels on FreebaseQA: run --cards C | analyze
  study3            CONFIRMATORY Study 3 (FreebaseQA at Study 2's levels): provenance | zcrit --n N | attainability |
                    dryrun | seal | confirm --model K | analyze
  proposal-compare  EXPLORATORY: the proposal's two comparisons (CPU): partA (analysis of the 2 x 2 runs) |
                    partB-build | partB-replay [--workers N] | partB-analyze
  fourway-matched   EXPLORATORY Part A follow-up: arms A and B against arm E at matched sparsity:
                    select | score (GPU, pinned) | analyze
  fourway-gemini    EXPLORATORY Part A follow-up with the Gemini controller (CPU): cost | analyze
  results-index    one index of every experiment: configs, code hashes, commit, reports, headline numbers
  backup            zip the runs root with a per-file SHA-256 manifest and copy it to verified destinations
                    (the live run itself: `supervise` with a `kind: ranked_search` method)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .utils import runtime as rt


def _cfg(args):
    from .config import load_config

    return load_config(args.config, args.set)


def cmd_prepare(args) -> int:
    from .config import data_dir
    from .data.prepare import prepare
    from .model import load_tokenizer, model_path, tokenizer_id
    from .utils.log import setup_logging

    cfg = _cfg(args)
    setup_logging()
    m = cfg["model"]
    if not Path(model_path(cfg)).exists() and not args.skip_model_download:
        from huggingface_hub import snapshot_download

        print(f"Pre-downloading {m['name_or_path']} so runs never wait on the network...")
        snapshot_download(m["name_or_path"], revision=m.get("revision"),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges*", "vocab*"])
    tok = load_tokenizer(cfg)
    man = prepare(cfg, tok, data_dir(cfg), tokenizer_id(cfg))
    print("counts:", man["counts"])
    print("probe questions per domain:", man["probe_domains"])
    print("final questions per domain:", man["final_domains"])
    return 0


def cmd_run(args) -> int:
    from .runner import execute

    try:
        cfg = _cfg(args)
    except rt.ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return rt.EXIT_CONFIG
    return execute(cfg, args.method, float(args.target), int(args.seed), args.force_resume)


def _csv(s, typ=str):
    return [typ(x) for x in s.split(",")] if s else None


def cmd_supervise(args) -> int:
    from .supervisor import Supervisor, build_plan

    cfg = _cfg(args)
    plan = build_plan(cfg, _csv(args.methods), _csv(args.targets, float), _csv(args.seeds, int))
    if args.dry_run:
        for p in plan:
            print(p["id"])
        return 0
    return Supervisor(cfg, args.config, args.set).run(plan)


def cmd_status(args) -> int:
    from .config import runs_dir
    from .supervisor import build_plan
    from .utils.checkpoint import CheckpointStore, NoCheckpoint
    from .utils.io import read_json

    cfg = _cfg(args)
    root = runs_dir(cfg)
    led_p = root / "_matrix" / "ledger.json"
    led = read_json(led_p) if led_p.exists() else {}
    now = time.time()
    print(f"{'run':38} {'status':18} {'stage':12} {'iter':>5} {'sparsity':>9} {'tries':>5} {'heartbeat':>10}")
    for item in build_plan(cfg):
        d = root / item["id"]
        status = "done" if (d / "DONE").exists() else led.get(item["id"], {}).get("status", "pending" if not d.exists() else "started")
        stage, it, rho, tries, hb = "", "", "", led.get(item["id"], {}).get("attempts", ""), ""
        if d.exists():
            try:
                S, _ = CheckpointStore(d).load_latest()
                srch = S.get("search") or {}
                it = str(srch.get("iteration", 1) - 1) if srch else ""  # completed iterations
                rho = f"{srch.get('rho', 0):.4f}" if srch else ""
                done = S.get("stages_done", [])
                stage = done[-1] if done else "search" if srch else ""
            except NoCheckpoint:
                pass
            try:
                h = read_json(d / "heartbeat.json")
                hb = f"{now - h['ts']:.0f}s ago" if status != "done" else ""
                stage = stage if status == "done" else h.get("phase", stage)
            except Exception:
                pass
        print(f"{item['id']:38} {status:18} {stage:12} {it:>5} {rho:>9} {str(tries):>5} {hb:>10}")
    return 0


def cmd_verify(args) -> int:
    from .config import data_dir, runs_dir
    from .data.prepare import verify
    from .model import tokenizer_id
    from .utils.checkpoint import CheckpointStore, NoCheckpoint

    cfg = _cfg(args)
    ok = True
    try:
        verify(data_dir(cfg), tokenizer_id(cfg))
        print("data: OK")
    except Exception as e:
        ok = False
        print(f"data: FAILED - {e}")
    root = runs_dir(cfg)
    if root.exists():
        for d in sorted(root.iterdir()):
            if d.name.startswith("_") or not d.is_dir():
                continue
            try:
                S, _ = CheckpointStore(d).load_latest()
                print(f"{d.name}: OK (checkpoint #{S['ckpt_index']}, state {S.get('state_id')})")
            except NoCheckpoint as e:
                if (d / "ckpt").exists() and any((d / "ckpt").iterdir()):
                    ok = False
                    print(f"{d.name}: NO VALID CHECKPOINT - {e}")
    return 0 if ok else 1


def cmd_report(args) -> int:
    from .report import write_report

    p = write_report(_cfg(args), args.reference, args.bootstrap)
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten to {p.parent}")
    return 0


def cmd_make_tiny(args) -> int:
    from .model import build_tiny_model

    print(build_tiny_model(args.out))
    return 0


def cmd_adaptive_fixture(args) -> int:
    from .adaptive.fixture import write_fixture

    print(f"fixture written to {write_fixture(args.out)}")
    return 0


def cmd_adaptive_build(args) -> int:
    from .adaptive.build import build
    from .adaptive.config import load_adaptive
    from .utils.log import setup_logging

    setup_logging()
    build(load_adaptive(args.config, args.set), _csv(args.only), args.force, args.dry_run)
    return 0


def cmd_adaptive_replay(args) -> int:
    from .adaptive.config import cfg_path, load_adaptive
    from .adaptive.replay import replay_main

    cfg = load_adaptive(args.config, args.set)
    cache = Path(args.cache) if args.cache else cfg_path(cfg, cfg["cache_dir"])
    out = Path(args.out) if args.out else cfg_path(cfg, cfg["out_dir"])
    p = replay_main(cfg, cache, out)
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten to {p.parent}")
    return 0


def cmd_gate_design(args) -> int:
    from .adaptive.config import load_adaptive
    from .adaptive.gate_design import design

    p = design(load_adaptive(args.config, args.set))
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten to {p.parent}")
    return 0


def cmd_live_bench(args) -> int:
    from .live_bench import live_bench
    from .utils.log import setup_logging

    setup_logging()
    p = live_bench(_cfg(args), _csv(args.methods))
    print(f"written to {p}")
    return 0


def cmd_live_report(args) -> int:
    from .live_report import write_live_report

    p = write_live_report(_cfg(args))
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten to {p.parent}")
    return 0


def cmd_gap_diagnostic(args) -> int:
    from .gap_diagnostic import reanalyze, run
    from .utils.log import setup_logging

    setup_logging()
    out = Path(args.out).expanduser()
    p = reanalyze(_cfg(args), out, args.bootstrap) if args.reanalyze else run(_cfg(args), args.arm, out, args.bootstrap)
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten to {p.parent}")
    return 0


def cmd_controller_check(args) -> int:
    import json

    from .controller_check import check

    res = check(_cfg(args), args.method, Path(args.prompts_from).expanduser(), args.iteration, Path(args.out).expanduser())
    print(json.dumps({k: v for k, v in res.items() if k != "raw_response"}, indent=1))
    print("\nraw response (first 1500 chars):\n" + (res.get("raw_response") or "")[:1500])
    return 0 if res.get("ok") else 1


def cmd_fixed_state(args) -> int:
    from . import fixed_state as fs
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "prepare":
        p = fs.prepare(cfg)
    elif args.phase == "record-models":
        p = fs.record_models(cfg)
    elif args.phase == "query":
        if not args.model:
            raise SystemExit("--model is required for the query phase")
        p = fs.query(cfg, args.model)
    elif args.phase == "score":
        p = fs.score(cfg)
    else:
        p = fs.report(cfg)
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_ranker(args) -> int:
    from . import ranker
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "collect":
        p = ranker.collect(cfg)
    else:
        p = ranker.evaluate(cfg)
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_gradient_live(args) -> int:
    from . import gradient_audit as ga
    from .utils.log import setup_logging

    cfg = _cfg(args)
    setup_logging()
    fn = {"audit-data": ga.audit_data, "register": ga.register, "freeze": ga.freeze, "diagnose": ga.diagnose,
          "audit": ga.audit, "audit-materialized": ga.audit_materialized, "report": ga.report}[args.phase]
    p = fn(cfg)
    if args.phase in ("report", "audit-materialized"):
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_gradient_boundary(args) -> int:
    from . import gradient_boundary as gb
    from .utils.log import setup_logging

    cfg = _cfg(args)
    setup_logging()
    fn = {"recover": gb.recover, "margin-plan": gb.margin_plan, "audit": gb.boundary_audit, "calibrate": gb.calibrate,
          "compare": gb.compare}[args.phase]
    p = fn(cfg)
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_archive_checkpoints(args) -> int:
    from .archive import archive_all
    from .utils.io import read_json
    from .utils.log import setup_logging

    setup_logging()
    p = archive_all(Path(args.root).expanduser(), Path(args.out).expanduser(), _csv(args.experiments))
    idx = read_json(p)
    for r in idx["runs"]:
        print(f"{r['run_dir']}: {r['status']} ({r.get('states', 0)} states)")
    print(f"\nwritten: {p}")
    return 0 if all(not r["status"].startswith("FAILED") for r in idx["runs"]) else 1


def cmd_results_index(args) -> int:
    from .results_index import build_index

    p = build_index(Path(args.registry), Path(args.root).expanduser())
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_backup(args) -> int:
    from .results_index import backup

    rec = backup(Path(args.root).expanduser(), [Path(d).expanduser() for d in args.dest], Path(args.stage).expanduser())
    for c in rec["copies"]:
        print(f"{c['path']}: verified={c['verified']} (sha256 match {c['sha256_match']}, {c['members']} members)")
    print(f"{rec['files']} files, {rec['bytes_uncompressed'] / 1e6:.0f} MB -> {rec['zip_bytes'] / 1e6:.0f} MB, sha256 {rec['zip_sha256']}")
    return 0 if all(c["verified"] for c in rec["copies"]) else 1


def cmd_population_regate(args) -> int:
    from . import population_regate as pr
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    p = pr.register(cfg) if args.phase == "register" else pr.run(cfg)
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_pool_signals(args) -> int:
    from . import pool_signals as ps
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    p = ps.score(cfg) if args.phase == "score" else ps.analyze(cfg)
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def _study(cfg):
    from .confirmatory_study import study

    return study(cfg)


def cmd_confirmatory(args) -> int:
    from . import confirmatory as cf
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase in ("freeze", "confirm", "report") and not args.batch:
        raise SystemExit(f"confirmatory {args.phase} needs --batch")
    fn = {"build-data": lambda: cf.build_data(cfg), "admissibility": lambda: cf.admissibility(cfg),
          "freeze": lambda: cf.freeze(cfg, args.batch), "confirm": lambda: cf.confirm(cfg, args.batch),
          "report": lambda: cf.report(cfg, args.batch), "study": lambda: _study(cfg)}[args.phase]
    p = fn()
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print()
    print(f"written: {p}")
    return 0


def cmd_exploratory(args) -> int:
    from .exploratory import exploratory
    from .utils.log import setup_logging

    setup_logging()
    p = exploratory(_cfg(args))
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_bound_dev(args) -> int:
    from . import bound_dev as bd
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    p = {"simulate": bd.simulate, "apply": bd.apply}[args.phase](cfg)
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_compensation(args) -> int:
    from . import compensation_feasibility as cf
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "score" and not args.operator:
        raise SystemExit("compensation score needs --operator mask|comp")
    p = {"reference": lambda: cf.reference(cfg), "build-eval": lambda: cf.build_eval(cfg),
         "score": lambda: cf.score(cfg, args.operator), "compensate": lambda: cf.compensate(cfg),
         "analyze": lambda: cf.analyze(cfg)}[args.phase]()
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_unstructured(args) -> int:
    from . import unstructured_feasibility as uf
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase in ("models", "build-eval", "run") and not args.model:
        raise SystemExit(f"unstructured {args.phase} needs --model")
    p = {"attainability": lambda: uf.attainability(cfg), "models": lambda: uf.models(cfg, args.model),
         "build-eval": lambda: uf.build_eval(cfg, args.model), "run": lambda: uf.run(cfg, args.model),
         "analyze": lambda: uf.analyze(cfg)}[args.phase]()
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_groundwork(args) -> int:
    from . import study2_groundwork as g
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "wanda-speed" and not args.model:
        raise SystemExit("groundwork wanda-speed needs --model")
    p = {"wanda-speed": lambda: g.wanda_speed(cfg, args.model), "memory": lambda: g.memory(cfg),
         "exact-test": lambda: g.exact_test(cfg), "letters": lambda: g.letters(cfg),
         "candidates": lambda: g.candidates(cfg), "power": lambda: g.power(cfg),
         "accounting": lambda: g.accounting_grid(cfg)}[args.phase]()
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_study2(args) -> int:
    from . import study2 as s2
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    from . import study2_confirm as sc

    if args.phase in ("calibration", "freeze", "confirm") and not args.model:
        raise SystemExit(f"study2 {args.phase} needs --model")
    p = {"calibration": lambda: s2.calibration(cfg, args.model), "tokens": lambda: s2.tokens(cfg),
         "cost": lambda: s2.cost(cfg), "freeze": lambda: s2.freeze(cfg, args.model),
         "freeze-list": lambda: s2.freeze_list(cfg), "dryrun": lambda: sc.dryrun(cfg),
         "confirm": lambda: sc.confirm(cfg, args.model), "analyze": lambda: sc.analyze(cfg)}[args.phase]()
    print(f"\nwritten: {p}")
    return 0


def cmd_allocation(args) -> int:
    import os

    if args.phase != "worker":  # the driver and the CPU phases never touch a GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import allocation_analysis as aa
    from . import allocation_headroom as ah
    from .utils.log import setup_logging

    cfg = _cfg(args)
    if args.phase == "worker":
        return ah.worker(cfg, args.run_phase)
    setup_logging()
    if args.phase == "run":
        if not args.run_phase or not args.cards:
            raise SystemExit("allocation run needs --phase and --cards")
        p = ah.run(cfg, args.run_phase, [int(c) for c in args.cards.split(",")], args.config)
    else:
        p = {"split": lambda: ah.split(cfg), "attainability": lambda: aa.attainability(cfg),
             "select": lambda: aa.select(cfg), "analyze": lambda: aa.analyze(cfg)}[args.phase]()
    print(f"\nwritten: {p}")
    return 0


def cmd_allocation_partd(args) -> int:
    import os

    # one card, PCI order; the CPU phase never touches a GPU (the trajectory's own process is pinned by its launcher)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if args.phase in ("trajectory", "score") and args.card is None:
        raise SystemExit(f"allocation-partd {args.phase} needs --card")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.card) if args.phase == "score" else ""
    from . import allocation_partd as pd
    from .utils.log import setup_logging

    cfg = _cfg(args)
    setup_logging()
    p = {"trajectory": lambda: pd.trajectory(cfg, int(args.card), args.config), "reference": lambda: pd.reference(cfg),
         "score": lambda: pd.score(cfg, int(args.card))}[args.phase]()
    print(f"\nwritten: {p}")
    return 0


def cmd_nm_ladder(args) -> int:
    import os

    if args.phase != "worker":  # the driver and the CPU phases never touch a GPU (each worker is pinned to its card)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import nm_ladder as nl
    from .utils.log import setup_logging

    cfg = _cfg(args)
    if args.phase == "worker":
        return nl.worker(cfg, args.run_phase)
    setup_logging()
    if args.phase == "run":
        if not args.run_phase or not args.cards:
            raise SystemExit("nm-ladder run needs --phase and --cards")
        p = nl.run(cfg, args.run_phase, [int(c) for c in args.cards.split(",")], args.config)
    else:
        p = {"orders": lambda: nl.orders(cfg), "analyze": lambda: nl.analyze(cfg)}[args.phase]()
    print(f"\nwritten: {p}")
    return 0


def cmd_nm_generation(args) -> int:
    import os

    if args.phase != "worker":  # the driver and the CPU phases never touch a GPU (each worker is pinned to its card)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import nm_generation as ng
    from .utils.log import setup_logging

    cfg = _cfg(args)
    if args.phase == "worker":
        return ng.worker(cfg, args.run_phase)
    setup_logging()
    if args.phase == "run":
        if not args.run_phase or not args.cards:
            raise SystemExit("nm-generation run needs --phase and --cards")
        p = ng.run(cfg, args.run_phase, [int(c) for c in args.cards.split(",")], args.config)
    else:
        p = {"split": lambda: ng.split(cfg), "analyze": lambda: ng.analyze(cfg)}[args.phase]()
    print(f"\nwritten: {p}")
    return 0


def cmd_study2_generation(args) -> int:
    import os

    if args.phase != "worker":  # the driver and the CPU phases never touch a GPU (each worker is pinned to its card)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import study2_generation as sg
    from .utils.log import setup_logging

    cfg = _cfg(args)
    if args.phase == "worker":
        if not args.model:
            raise SystemExit("study2-generation worker needs --model")
        return sg.worker(cfg, args.model)
    setup_logging()
    if args.phase == "run":
        if not args.cards:
            raise SystemExit("study2-generation run needs --cards")
        p = sg.run(cfg, [int(c) for c in args.cards.split(",")], args.config)
    else:
        p = sg.analyze(cfg)
    print(f"\nwritten: {p}")
    return 0


def cmd_study3(args) -> int:
    import os

    if args.phase not in ("dryrun", "confirm"):  # the CPU phases never touch a GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import study3 as s3
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "provenance":
        p = s3.provenance(cfg, args.extra_root)
    elif args.phase == "zcrit":
        if not args.n:
            raise SystemExit("study3 zcrit needs --n")
        p = s3.zcrit(cfg, args.n)
    elif args.phase == "attainability":
        p = s3.attainability(cfg)
    elif args.phase == "dryrun":
        p = s3.dryrun(cfg)
    elif args.phase == "seal":
        p = s3.seal(cfg)
    elif args.phase == "confirm":
        if not args.model:
            raise SystemExit("study3 confirm needs --model")
        p = s3.confirm(cfg, args.model)
    else:
        p = s3.analyze(cfg, dry=args.dry)
    print(f"\nwritten: {p}")
    return 0


def cmd_proposal_compare(args) -> int:
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # every phase is CPU only; the Part A runs are made by supervise
    from . import proposal_compare as pc
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    if args.phase == "partA":
        p = pc.part_a(cfg)
    elif args.phase == "partB-build":
        p = pc.build_cache(cfg)
    elif args.phase == "partB-replay":
        p = pc.replay(cfg, args.workers)
    else:
        p = pc.analyze_b(cfg)
    print(f"\nwritten: {p}")
    return 0


def cmd_fourway_matched(args) -> int:
    import os

    from . import fourway_matched as fm
    from .utils.log import setup_logging

    if args.phase != "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # select and analyze are CPU only
    setup_logging()
    cfg = _cfg(args)
    p = {"select": fm.select, "score": fm.score, "analyze": fm.analyze}[args.phase](cfg)
    print(f"\nwritten: {p}")
    return 0


def cmd_fourway_gemini(args) -> int:
    import os

    from . import fourway_gemini as fg
    from .utils.log import setup_logging

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    setup_logging()
    cfg = _cfg(args)
    p = {"cost": fg.cost, "analyze": fg.analyze}[args.phase](cfg)
    print(f"\nwritten: {p}")
    return 0


def cmd_paper_a(args) -> int:
    from .paper_a import build

    p = build(_cfg(args), Path(args.out))
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_matched_signals(args) -> int:
    from . import matched_signals as ms
    from .utils.log import setup_logging

    setup_logging()
    cfg = _cfg(args)
    p = {"register": ms.register, "score": ms.score, "analyze": ms.analyze, "compare": ms.compare,
         "after-rejection": ms.after_rejection, "tv-posthoc": ms.tv_posthoc}[args.phase](cfg)
    if p.suffix == ".md":
        print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def cmd_screen_confirm(args) -> int:
    from .screen_confirm import write_sizes

    p = write_sizes(_cfg(args))
    print(p.read_text(encoding="utf-8"))
    print(f"\nwritten: {p}")
    return 0


def _utf8_output() -> None:
    """Never let a non-ASCII character (the report prints a Greek Delta) crash a print.

    On Windows a redirected/piped stdout uses the legacy ANSI code page (cp1252),
    which cannot encode it.  Pipes and files get UTF-8 - matching the UTF-8 log
    files the supervisor redirects workers into; an interactive console keeps
    its own encoding and only gains the "replace" safety net.
    """
    for s in (sys.stdout, sys.stderr):
        try:
            if s.isatty():
                s.reconfigure(errors="replace")
            else:
                s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass  # replaced/closed stream (e.g. under a test harness): leave it alone


def main(argv=None) -> int:
    _utf8_output()
    ap = argparse.ArgumentParser(prog="capprune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value (repeatable)")

    p = sub.add_parser("prepare"); common(p)
    p.add_argument("--skip-model-download", action="store_true")
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("run"); common(p)
    p.add_argument("--method", required=True)
    p.add_argument("--target", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force-resume", action="store_true", help="resume even if the science config changed")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("supervise"); common(p)
    p.add_argument("--methods"); p.add_argument("--targets"); p.add_argument("--seeds")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_supervise)
    p = sub.add_parser("status"); common(p); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("verify"); common(p); p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("report"); common(p)
    p.add_argument("--reference", default="paper_agent")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("make-tiny"); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_make_tiny)
    p = sub.add_parser("adaptive-fixture"); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_adaptive_fixture)
    p = sub.add_parser("adaptive-build"); common(p)
    p.add_argument("--only", help="comma-separated model names to (re)build, e.g. dense,wsp20")
    p.add_argument("--force", action="store_true", help="rebuild models whose cache file already exists")
    p.add_argument("--dry-run", action="store_true", help="validate config, data and candidate files; load no model")
    p.set_defaults(fn=cmd_adaptive_build)
    p = sub.add_parser("adaptive-replay"); common(p)
    p.add_argument("--cache", help="replay cache directory (default: cache_dir from the config)")
    p.add_argument("--out", help="output directory (default: out_dir from the config)")
    p.set_defaults(fn=cmd_adaptive_replay)
    p = sub.add_parser("gate-design"); common(p); p.set_defaults(fn=cmd_gate_design)
    p = sub.add_parser("live-bench"); common(p)
    p.add_argument("--methods", help="comma-separated arms (default: the matrix)")
    p.set_defaults(fn=cmd_live_bench)
    p = sub.add_parser("live-report"); common(p); p.set_defaults(fn=cmd_live_report)
    p = sub.add_parser("gap-diagnostic"); common(p)
    p.add_argument("--arm", required=True, help="live arm whose selected checkpoint is diagnosed, e.g. greedy_cap")
    p.add_argument("--out", required=True, help="output directory (kept apart from the run artifacts)")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--reanalyze", action="store_true", help="recompute tables from the saved per-item answers (no GPU)")
    p.set_defaults(fn=cmd_gap_diagnostic)
    p = sub.add_parser("controller-check"); common(p)
    p.add_argument("--method", default="llm_cap", help="arm whose controller settings are used")
    p.add_argument("--prompts-from", required=True, help="a run's caches/controller.sqlite (opened read-only)")
    p.add_argument("--iteration", type=int, default=2)
    p.add_argument("--out", required=True, help="where the check's own cache and JSON result go (not a run dir)")
    p.set_defaults(fn=cmd_controller_check)
    p = sub.add_parser("fixed-state"); common(p)
    p.add_argument("phase", choices=["prepare", "record-models", "query", "score", "report"])
    p.add_argument("--model", help="controller model for the query phase, e.g. qwen2.5:14b-instruct")
    p.set_defaults(fn=cmd_fixed_state)
    p = sub.add_parser("ranker"); common(p)
    p.add_argument("phase", choices=["collect", "evaluate"])
    p.set_defaults(fn=cmd_ranker)
    p = sub.add_parser("gradient-live"); common(p)
    p.add_argument("phase", choices=["audit-data", "register", "freeze", "diagnose", "audit", "audit-materialized", "report"])
    p.set_defaults(fn=cmd_gradient_live)
    p = sub.add_parser("archive-checkpoints")
    p.add_argument("--root", default="~/cap-prune-runs", help="runs root: <experiment>/<run>/journal.jsonl")
    p.add_argument("--out", default="~/cap-prune-runs/_archive/checkpoints")
    p.add_argument("--experiments", help="comma-separated experiment folders (default: all)")
    p.set_defaults(fn=cmd_archive_checkpoints)
    p = sub.add_parser("screen-confirm"); common(p)
    p.add_argument("phase", choices=["sizes"])
    p.set_defaults(fn=cmd_screen_confirm)
    p = sub.add_parser("confirmatory"); common(p)
    p.add_argument("phase", choices=["build-data", "admissibility", "freeze", "confirm", "report", "study"])
    p.add_argument("--batch", help="a batch of runs named in confirmatory.batches (freeze / confirm / report)")
    p.set_defaults(fn=cmd_confirmatory)
    p = sub.add_parser("exploratory", help="EXPLORATORY: frontier, loss curves, C1 mechanism (CPU, scored outcomes)"); common(p)
    p.set_defaults(fn=cmd_exploratory)
    p = sub.add_parser("bound-dev", help="bound development (docs/bound_development_plan.md; CPU)"); common(p)
    p.add_argument("phase", choices=["simulate", "apply"])
    p.set_defaults(fn=cmd_bound_dev)
    p = sub.add_parser("compensation", help="EXPLORATORY: compensation feasibility on Qwen3-1.7B (docs/compensation_feasibility_plan.md)"); common(p)
    p.add_argument("phase", choices=["reference", "build-eval", "score", "compensate", "analyze"])
    p.add_argument("--operator", choices=["mask", "comp"])
    p.set_defaults(fn=cmd_compensation)
    p = sub.add_parser("unstructured", help="EXPLORATORY: uniform unstructured Wanda feasibility, Qwen3-1.7B and Qwen3-8B "
                                            "(docs/unstructured_feasibility_plan.md)"); common(p)
    p.add_argument("phase", choices=["attainability", "models", "build-eval", "run", "analyze"])
    p.add_argument("--model", choices=["qwen3-1.7b", "qwen3-8b"])
    p.set_defaults(fn=cmd_unstructured)
    p = sub.add_parser("groundwork", help="EXPLORATORY: study 2 groundwork, no benchmark item is scored "
                                          "(docs/study2_groundwork.md)"); common(p)
    p.add_argument("phase", choices=["wanda-speed", "memory", "exact-test", "letters", "candidates", "power", "accounting"])
    p.add_argument("--model", choices=["qwen3-1.7b", "qwen3-8b"])
    p.set_defaults(fn=cmd_groundwork)
    p = sub.add_parser("study2", help="study 2 (docs/study2_plan.md, registered): freeze, dry run, confirmation, analysis"); common(p)
    p.add_argument("phase", choices=["calibration", "tokens", "cost", "freeze", "freeze-list", "dryrun", "confirm", "analyze"])
    p.add_argument("--model", choices=["qwen3-4b", "qwen3-8b", "qwen3-14b", "granite-3.3-8b"])
    p.set_defaults(fn=cmd_study2)
    p = sub.add_parser("allocation", help="EXPLORATORY: allocation headroom search on Qwen3-4B "
                                          "(docs/allocation_headroom_plan.md)"); common(p)
    p.add_argument("phase", choices=["split", "run", "attainability", "select", "analyze", "worker"])
    p.add_argument("--phase", dest="run_phase", help="run/worker: check | reference | fixed | search | rescore | gate")
    p.add_argument("--cards", help="run: comma-separated card indices (PCI order), one worker per card")
    p.set_defaults(fn=cmd_allocation)
    p = sub.add_parser("allocation-partd", help="EXPLORATORY: allocation headroom Part D on Qwen3-8B "
                                                "(docs/allocation_headroom_plan.md)"); common(p)
    p.add_argument("phase", choices=["trajectory", "reference", "score"])
    p.add_argument("--card", type=int, help="trajectory/score: the one card (PCI order)")
    p.set_defaults(fn=cmd_allocation_partd)
    p = sub.add_parser("nm-ladder", help="EXPLORATORY: partial 2:4 ladder on Qwen3-8B (docs/nm_ladder_plan.md)"); common(p)
    p.add_argument("phase", choices=["run", "orders", "analyze", "worker"])
    p.add_argument("--phase", dest="run_phase", help="run/worker: check | ladder")
    p.add_argument("--cards", help="run: comma-separated card indices (PCI order), one worker per card")
    p.set_defaults(fn=cmd_nm_ladder)
    p = sub.add_parser("nm-generation", help="EXPLORATORY: 2:4 generation check on Qwen3-8B (docs/nm_generation_plan.md)"); common(p)
    p.add_argument("phase", choices=["split", "run", "analyze", "worker"])
    p.add_argument("--phase", dest="run_phase", help="run/worker: check | main")
    p.add_argument("--cards", help="run: comma-separated card indices (PCI order), one worker per card")
    p.set_defaults(fn=cmd_nm_generation)
    p = sub.add_parser("study2-generation", help="EXPLORATORY, post hoc: Study 2's certified levels on FreebaseQA "
                                                 "(docs/study2_generation_plan.md)"); common(p)
    p.add_argument("phase", choices=["run", "analyze", "worker"])
    p.add_argument("--cards", help="run: comma-separated card indices (PCI order), one worker per card at a time")
    p.add_argument("--model", help="worker: the Study 2 model key")
    p.set_defaults(fn=cmd_study2_generation)
    p = sub.add_parser("study3", help="CONFIRMATORY: Study 3, FreebaseQA at Study 2's certified levels "
                                      "(docs/study3_plan.md)"); common(p)
    p.add_argument("phase", choices=["provenance", "zcrit", "attainability", "dryrun", "seal", "confirm", "analyze"])
    p.add_argument("--model", help="confirm: the Study 2 model key")
    p.add_argument("--n", type=int, help="zcrit: the number of items")
    p.add_argument("--extra-root", action="append", default=[], help="provenance: another folder to scan (repeatable)")
    p.add_argument("--dry", action="store_true", help="analyze: the dry run's records (DEV), not the confirmation's")
    p.set_defaults(fn=cmd_study3)
    p = sub.add_parser("proposal-compare", help="EXPLORATORY: the proposal's two comparisons "
                                                "(docs/proposal_compare_plan.md)"); common(p)
    p.add_argument("phase", choices=["partA", "partB-build", "partB-replay", "partB-analyze"])
    p.add_argument("--workers", type=int, help="partB-replay: worker processes (default: the config's)")
    p.set_defaults(fn=cmd_proposal_compare)
    p = sub.add_parser("fourway-matched", help="EXPLORATORY: Part A follow-up at matched sparsity "
                                               "(docs/fourway_matched_plan.md)"); common(p)
    p.add_argument("phase", choices=["select", "score", "analyze"])
    p.set_defaults(fn=cmd_fourway_matched)
    p = sub.add_parser("fourway-gemini", help="EXPLORATORY: Part A follow-up with the Gemini controller "
                                              "(docs/fourway_gemini_plan.md)"); common(p)
    p.add_argument("phase", choices=["cost", "analyze"])
    p.set_defaults(fn=cmd_fourway_gemini)
    p = sub.add_parser("paper-a", help="paper A figures and tables from run files (matplotlib)"); common(p)
    p.add_argument("--out", default="docs/paper/workshop")
    p.set_defaults(fn=cmd_paper_a)
    p = sub.add_parser("matched-signals"); common(p)
    p.add_argument("phase", choices=["register", "score", "analyze", "compare", "after-rejection",
                                          "tv-posthoc"])
    p.set_defaults(fn=cmd_matched_signals)
    p = sub.add_parser("pool-signals"); common(p)
    p.add_argument("phase", choices=["score", "analyze"])
    p.set_defaults(fn=cmd_pool_signals)
    p = sub.add_parser("population-regate"); common(p)
    p.add_argument("phase", choices=["register", "run"])
    p.set_defaults(fn=cmd_population_regate)
    p = sub.add_parser("results-index")
    p.add_argument("--registry", default=str(Path(__file__).resolve().parents[1] / "configs" / "results_registry.yaml"))
    p.add_argument("--root", default="~/cap-prune-runs")
    p.set_defaults(fn=cmd_results_index)
    p = sub.add_parser("backup")
    p.add_argument("--root", default="~/cap-prune-runs")
    p.add_argument("--dest", action="append", required=True, help="destination folder (repeatable); every copy is verified")
    p.add_argument("--stage", required=True, help="where the zip is built (normally the first destination)")
    p.set_defaults(fn=cmd_backup)
    p = sub.add_parser("gradient-boundary"); common(p)
    p.add_argument("phase", choices=["recover", "margin-plan", "audit", "calibrate", "compare"])
    p.set_defaults(fn=cmd_gradient_boundary)
    args = ap.parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except rt.ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return rt.EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
