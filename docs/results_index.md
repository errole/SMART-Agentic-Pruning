# CAP-Prune results index

Generated 2026-12-08 01:34:38 from `C:\Users\elbas\cap-prune-runs`. Code: commit `94db18f14f298f64d72c6eff193e650b749b56e7` on `research/fourway-gemini` (working tree clean: True). Environment: {'python': '3.12.10', 'platform': 'Windows-11-10.0.26300-SP0', 'transformers': '5.23.0'}.

Code provenance: results produced before the first research commit came from uncommitted code; for runs with a `registration.json` the SHA-256 (16 hex) of the key source files at registration is listed with the files that have changed since. Headline numbers are copied from each experiment's own JSON outputs.

| experiment | label | configs (sha256/12) | reports | code changed since registration |
|---|---|---|---|---|
| **exp1-adaptive-pilot**: Experiment 1: adaptive candidate evaluation (offline replay, 3 allocation policies) | pilot | `configs/adaptive_pilot.yaml` 6423623ba952 | `C:\Users\elbas\cap-prune-runs\adaptive\pilot\replay\summary.md` | not registered (pre-commit code) |
| **gate-design**: Capability-gate design on development data (MMLU validation) - locked the live gate | development (locks settings) | `configs/gate_dev.yaml` 629edd37b21c | `C:\Users\elbas\cap-prune-runs\adaptive\gate-dev\design\summary.md` | not registered (pre-commit code) |
| **live-gate-gemini**: Experiment 2: capability gate in the live loop, Gemini controller (arms A-D) | pilot, one seed (arm B paused at 7/10 by API quota; arm D not started) | `configs/live_gate.yaml` a57ca023a6f3 | `C:\Users\elbas\cap-prune-runs\live-gate\_live\report.md` | not registered (pre-commit code) |
| **live-gate-ollama**: Experiment 2 with a local controller (Ollama Qwen2.5-7B) | exploratory, one seed | `configs/live_gate_local.yaml` 4e18bc3d6d06 | `C:\Users\elbas\cap-prune-runs\live-gate-ollama\_live\report.md` | not registered (pre-commit code) |
| **gap-diagnostic**: 2x2 gap diagnostic of the greedy checkpoint (pool vs held-out x 0- vs 5-shot) | diagnostic (held-out split inspected) | `configs/live_gate.yaml` a57ca023a6f3 | `C:\Users\elbas\cap-prune-runs\live-gate-diagnostics\greedy_cap_gap\summary.md` | not registered (pre-commit code) |
| **fixed-state**: Fixed-state controller comparison (Qwen2.5-14B vs 7B, free-form vs shortlist) | pilot | `configs/fixed_state.yaml` 97465ad161f6 | `C:\Users\elbas\cap-prune-runs\fixed-state\compare\report.md` | not registered (pre-commit code) |
| **ranker**: Learned action ranking (offline, leave-one-trajectory-out) | offline comparison | `configs/ranker.yaml` 659422b25c3b | `C:\Users\elbas\cap-prune-runs\ranker\data\report.md` | not registered (pre-commit code) |
| **gradient-live**: Gradient-only top-1 live pilot (10 proposals / 30k questions) | fresh MMLU-CF audit (first use of MMLU-CF) | `configs/gradient_live.yaml` c53cc31bbbfa | `C:\Users\elbas\cap-prune-runs\gradient-live\_analysis\report.md`<br>`C:\Users\elbas\cap-prune-runs\gradient-live\_analysis\audit_materialized\audit_materialized.md` | not registered (pre-commit code) |
| **gradient-live-ext**: Extended gradient-only search (arm A: top-1, 30 proposals / 100k questions) | exploratory audit (sets inspected before) | `configs/gradient_live_ext.yaml` 128bd5f3cfac | `C:\Users\elbas\cap-prune-runs\gradient-live-ext\_analysis\report.md`<br>`C:\Users\elbas\cap-prune-runs\gradient-live-ext\_analysis\audit_materialized\audit_materialized.md` | gradient_audit.py, gradient_live.py, pruning/masks.py, pruning/profile.py, pruning/wanda.py |
| **gradient-boundary**: Compression boundary of the top-1 trajectory + gate-margin calibration | exploratory (calibration inconclusive) | `configs/gradient_boundary.yaml` 95ff6d7afab7 | `C:\Users\elbas\cap-prune-runs\gradient-boundary\report.md` | not registered (pre-commit code) |
| **gradient-top2**: Arm B: gradient top-2 fallback, current gate | exploratory audit | `configs/gradient_top2.yaml` 8d8b6ce6053a | `C:\Users\elbas\cap-prune-runs\gradient-top2\_analysis\audit_materialized\audit_materialized.md` | gradient_live.py, pruning/masks.py, pruning/profile.py, pruning/wanda.py |
| **gradient-top2-strict**: Arm C: gradient top-2 fallback, stricter gate (margin 2.0 pts, exploratory) | exploratory audit, exploratory margin | `configs/gradient_top2_strict.yaml` c98443c15468 | `C:\Users\elbas\cap-prune-runs\gradient-top2-strict\_analysis\audit_materialized\audit_materialized.md` | gradient_live.py, pruning/masks.py, pruning/profile.py, pruning/wanda.py |
| **gradient-compare**: A vs B vs C live-policy comparison | exploratory | `configs/gradient_compare.yaml` 9a0c18da0dc2 | `C:\Users\elbas\cap-prune-runs\gradient-compare\report.md` | not registered (pre-commit code) |
| **population-regate**: Retrospective population-level re-gating of runs A/B/C (pre-registered rule v1, CPU) | retrospective (pre-registered rule); audit comparisons exploratory | `configs/population_regate.yaml` d3ea97fb323f<br>`docs/population_gate_rule.md` 0f0d38c75f2a | `C:\Users\elbas\cap-prune-runs\population-regate\report.md`<br>`C:\Users\elbas\cap-prune-runs\population-regate\phase1_summary.md` | not registered (pre-commit code) |
| **pool-signals**: Continuous paired signals on the gate pool vs. exploratory audit losses (7 checkpoints) | exploratory, descriptive (n = 7) | `configs/pool_signals.yaml` 4aa5aba7fcc0<br>`docs/pool_signals_plan.md` 766f242b70f5 | `C:\Users\elbas\cap-prune-runs\pool-signals\report.md`<br>`C:\Users\elbas\cap-prune-runs\pool-signals\phase2_summary.md` | not registered (pre-commit code) |
| **screen-confirm**: Screen-then-confirm protocol (v1 + amendment 1: IUT, fixed sequence): confirmation sample sizes (no confirmation run yet) | protocol (committed before any new scoring); sample-size planning only | `configs/screen_confirm.yaml` f2d560ef47d8<br>`configs/screen_confirm_v2.yaml` bd9649ce183c<br>`docs/screen_confirm_protocol.md` 8783a0146b09 | `C:\Users\elbas\cap-prune-runs\screen-confirm\confirmation_sizes.md`<br>`C:\Users\elbas\cap-prune-runs\screen-confirm\confirmation_sizes_v2.md` | not registered (pre-commit code) |
| **matched-signals**: Matched-compression signal test: KL vs. net flip as choice signals among equal-size actions (3 stall parents x 11) | exploratory (pre-registered plan and split; gate-pool items only, no audit sets) | `configs/matched_signals.yaml` 261e54f5264d<br>`docs/matched_signal_plan.md` da6fec8149ce | `C:\Users\elbas\cap-prune-runs\matched-signals\report.md` | none |
| **matched-signals-ordinary**: Matched-signal test on ordinary parents (ranker trajectories, 13 x 11) vs. the stall parents; policy recommendation | exploratory (pre-registered parent list, plan and split; parents as units; after-rejection and TV tables post hoc) | `configs/matched_signals_ordinary.yaml` 19c4335580a4<br>`docs/matched_signal_plan_ordinary.md` 8e71e1ad9887 | `C:\Users\elbas\cap-prune-runs\matched-signals-ordinary\comparison.md`<br>`C:\Users\elbas\cap-prune-runs\matched-signals-ordinary\report.md`<br>`C:\Users\elbas\cap-prune-runs\matched-signals-ordinary\after_rejection.md`<br>`C:\Users\elbas\cap-prune-runs\matched-signals-ordinary\tv_posthoc.md` | none |
| **confirmatory-smollm3-3b**: Confirmatory study, model 1 SmolLM3-3B-Base (pilot = seed 0, main = seeds 1-2; arms a/b/c, every frozen checkpoint scored) | confirmatory (plan v1 f0152c8, amendments 1-3); S1-S4 added after the pilot (post hoc for the pilot) | `configs/confirmatory.yaml` 11370e65afbc<br>`configs/confirmatory_smollm3.yaml` 13383362f5f4<br>`docs/confirmatory_study_plan.md` 352e52f4aa92 | `C:\Users\elbas\cap-prune-runs\confirmatory\smollm3-3b\registration.md`<br>`C:\Users\elbas\cap-prune-runs\confirmatory\smollm3-3b\batches\pilot\report.md`<br>`C:\Users\elbas\cap-prune-runs\confirmatory\smollm3-3b\batches\main\report.md` | none |
| **confirmatory-granite-3.3-2b**: Confirmatory study, model 2 Granite-3.3-2B-Base (main = seeds 0-2; arms a/b/c, every frozen checkpoint scored) | confirmatory (plan v1 f0152c8, amendments 1-3); S1-S4 added after the pilot | `configs/confirmatory.yaml` 11370e65afbc<br>`configs/confirmatory_granite.yaml` 759e0816a1ab<br>`docs/confirmatory_study_plan.md` 352e52f4aa92 | `C:\Users\elbas\cap-prune-runs\confirmatory\granite-3.3-2b\registration.md`<br>`C:\Users\elbas\cap-prune-runs\confirmatory\granite-3.3-2b\batches\main\report.md` | none |
| **confirmatory-study**: Confirmatory study summary over both models: primary endpoint paired across seeds, C1, C4, C6, S1-S4, cost | confirmatory (primary, C1, C4, C6); S1-S4 secondary, added after the pilot | `configs/confirmatory.yaml` 11370e65afbc<br>`docs/confirmatory_study_plan.md` 352e52f4aa92 | `C:\Users\elbas\cap-prune-runs\confirmatory\study\study.md` | not registered (pre-commit code) |
| **exploratory-confirmatory-outcomes**: EXPLORATORY analyses of the scored confirmation outcomes: certification frontier (2-5 points x 500-full items), loss curves, C1 mechanism | exploratory (post hoc on the confirmatory outcomes; not part of the confirmatory claims) | `configs/confirmatory.yaml` 11370e65afbc | `C:\Users\elbas\cap-prune-runs\exploratory\exploratory.md` | not registered (pre-commit code) |
| **bound-development**: Bound development for paper B: candidate per-category bounds, simulated validity and sample sizes, applied to the scored outcomes; go/no-go | method development on seen data (plan 231c2a6 committed before any candidate touched real data); selects a method, not a claim | `configs/confirmatory.yaml` 11370e65afbc<br>`docs/bound_development_plan.md` fe280d65dc7b | `C:\Users\elbas\cap-prune-runs\bound-dev\simulation.md`<br>`C:\Users\elbas\cap-prune-runs\bound-dev\real_data.md` | not registered (pre-commit code) |
| **compensation-feasibility**: EXPLORATORY: does a ridge least-squares refit of each pruned layer's output weights reduce the accuracy lost per step? Same masks, with and without (Qwen3-1.7B) | exploratory (development model, seen items; plan e9a61d2 committed before any model was scored) | `configs/compensation_feasibility.yaml` dc2b604d8012<br>`docs/compensation_feasibility_plan.md` dbde8c6f2ea1 | `C:\Users\elbas\cap-prune-runs\compensation-feasibility\analysis\analysis.md` | not registered (pre-commit code) |
| **unstructured-feasibility**: EXPLORATORY: does uniform one-shot unstructured Wanda keep every category within 2 points to a much higher compression than channel removal? (Qwen3-1.7B, Qwen3-8B) | exploratory (Qwen3-1.7B seen items; Qwen3-8B screening pool, sealed first; plan 805b7a5 committed before any model was scored) | `configs/unstructured_feasibility.yaml` 114a491dbca7<br>`configs/confirmatory_qwen3_8b.yaml` d8f6ec94b334<br>`docs/unstructured_feasibility_plan.md` 7dae47c38b3e | `C:\Users\elbas\cap-prune-runs\unstructured-feasibility\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\confirmatory\qwen3-8b\registration.md` | not registered (pre-commit code) |
| **study2**: Study 2: how much uniform one-shot unstructured Wanda survives per-category certification (3 points), by size (Qwen3-4B, 8B, 14B) and in a second family (Granite-3.3-8B-Instruct) | confirmatory (plan f11067e registered before any new model was scored; freeze list 3600b644 before any sealed item was read; arm A not run, H4 not evaluated) | `configs/study2.yaml` acd7d1446302<br>`configs/confirmatory_qwen3_4b.yaml` a81cd8338e7b<br>`configs/confirmatory_qwen3_8b.yaml` d8f6ec94b334<br>`configs/confirmatory_qwen3_14b.yaml` 83e055023477<br>`configs/confirmatory_granite_8b.yaml` 1ba940040380<br>`docs/study2_plan.md` 2a75d3cb0bcf | `C:\Users\elbas\cap-prune-runs\study2\confirm\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\study2\confirm\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\study2\freeze_list.json` | not registered (pre-commit code) |
| **allocation-headroom**: EXPLORATORY: with the same number of weights zeroed as uniform 35 %, does a non-uniform Wanda allocation across layers and matrix types lose less in the worst MMLU category? (Qwen3-4B); Part D: mask-only MLP-channel reach on Qwen3-8B | exploratory (screening-pool items; plan f2f2eb6 committed before any search trial or Part D step) | `configs/allocation_headroom.yaml` 361f68301430<br>`configs/allocation_partd_qwen3_8b.yaml` 8b9fb60f645a<br>`docs/allocation_headroom_plan.md` 3515079ea15c<br>`docs/allocation_headroom_selection.json` 01b93c2d990b | `C:\Users\elbas\cap-prune-runs\allocation-headroom\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\allocation-headroom\attainability\attainability.json`<br>`C:\Users\elbas\cap-prune-runs\allocation-headroom\partd\partd.json` | not registered (pre-commit code) |
| **nm-ladder**: EXPLORATORY: how large a share of Qwen3-8B can be put under 2:4, the rest dense, before any MMLU category loses more than 2 points? Order S (the existing N:M mode's order) and Order D (deepest block first), seeds 0-2 | exploratory (feasibility evaluation set, screening pool; plan eec9220 committed before any ladder evaluation; no speed measured) | `configs/nm_ladder_qwen3_8b.yaml` 13ad3f4f5025<br>`docs/nm_ladder_plan.md` 111abbe564b0<br>`docs/nm_ladder_orders.json` c5f265c03518 | `C:\Users\elbas\cap-prune-runs\nm-ladder\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\nm-ladder\analysis\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\nm-ladder\orders\orders.json` | not registered (pre-commit code) |
| **nm-generation**: EXPLORATORY: does partial 2:4 (Order D, the nm-ladder's better order) also hurt answers the model has to write? FreebaseQA DEV on Qwen3-8B, with Order S and uniform Wanda for comparison | exploratory (FreebaseQA DEV of the repository's eval split; split 312f389 and plan f67d505 committed before any pruned model was scored; HELD never scored) | `configs/nm_generation_qwen3_8b.yaml` b54b2e6e47c2<br>`docs/nm_generation_plan.md` 5c8d88716130<br>`docs/nm_generation_split.json` 43195b7fc316 | `C:\Users\elbas\cap-prune-runs\nm-generation\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\nm-generation\analysis\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\nm-generation\split\split.json` | not registered (pre-commit code) |
| **study2-generation**: EXPLORATORY, post hoc: do Study 2's certified models also keep their factual-QA accuracy? FreebaseQA DEV at each run's certified and first failing level, all four models | exploratory, post hoc, descriptive (Study 2's frozen masks; plan 5e3c91a committed before any model was scored; DEV only; changes nothing in Study 2) | `configs/study2_generation.yaml` e384fbfd3dc6<br>`docs/study2_generation_plan.md` 63c0b9b9ec0d | `C:\Users\elbas\cap-prune-runs\study2-generation\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\study2-generation\analysis\analysis.json` | not registered (pre-commit code) |
| **study3**: Study 3: do Study 2's MMLU-certified levels hold for factual QA? FreebaseQA's sealed set at Study 2's frozen masks, the same 3-point CP ladder plus a 2-point harm test, all four models | confirmatory (plan 4e94b8d registered and the set sealed before any sealed item was read; registration 2225ce0e; each model read the 3,967 sealed items once; changes nothing in Study 2) | `configs/study3.yaml` 3b138b7d4040<br>`docs/study3_plan.md` b505785504ad | `C:\Users\elbas\cap-prune-runs\study3\analysis\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\study3\analysis\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\study3\registration.json`<br>`C:\Users\elbas\cap-prune-runs\study3\provenance\provenance.json` | none |
| **proposal-compare-a**: EXPLORATORY: the proposal's 2 x 2, controller (local LLM, heuristic) x acceptance rule (perplexity rollback, CAP gate), Qwen3-1.7B at a 20 % target, seeds 0-2, plus round-robin arm D | exploratory, description only (development model with inspected held-out data; plan ab535b4 committed before any run) | `configs/proposal_compare.yaml` d2709f8875b4<br>`docs/proposal_compare_plan.md` 9cdec8dd276a | `C:\Users\elbas\cap-prune-runs\proposal-compare\partA\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\partA\analysis.json` | not registered (pre-commit code) |
| **proposal-compare-b**: EXPLORATORY: four testing strategies (equal, observed loss, uncertainty, CAP-Prune) replayed at 1,000-3,000 questions per checkpoint on the stored outcomes of Study 2 and paper A (395 checkpoints) | exploratory, description only (no model run; plan ab535b4 committed before the replay; every outcome file SHA-256 checked) | `configs/proposal_compare.yaml` d2709f8875b4<br>`docs/proposal_compare_plan.md` 9cdec8dd276a | `C:\Users\elbas\cap-prune-runs\proposal-compare\partB\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\partB\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\partB\cache\checkpoints.json` | not registered (pre-commit code) |
| **proposal-compare-matched**: EXPLORATORY: Part A follow-up, arms A and B (local LLM) against arm E (heuristic + perplexity) at matched MLP sparsity, Qwen3-1.7B, seeds 0-2 | exploratory, description only (development model with inspected held-out data; plan f85144d committed before any scoring) | `configs/fourway_matched.yaml` 31583f6b9089<br>`docs/fourway_matched_plan.md` 3daa1b5d9d79 | `C:\Users\elbas\cap-prune-runs\proposal-compare\matched\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\matched\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\matched\selection.json` | not registered (pre-commit code) |
| **proposal-compare-gemini**: EXPLORATORY: Part A follow-up with the base paper's controller (Gemini gemini-3-flash-preview): arms A and B re-run, seeds 0-2, matched sparsity against arm E, two advantage criteria | exploratory, description only (development model with inspected held-out data; plan 414b169 committed before any run; criteria fixed in the plan) | `configs/fourway_gemini.yaml` e00cf2131148<br>`docs/fourway_gemini_plan.md` b0fd6e340715 | `C:\Users\elbas\cap-prune-runs\proposal-compare\gemini\analysis.md`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\gemini\analysis.json`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\gemini\cost.json`<br>`C:\Users\elbas\cap-prune-runs\proposal-compare\gemini\matched\analysis.json` | not registered (pre-commit code) |
| **kl-probe-smoke-qwen**: GPU smoke test of the amendment-2 proposer (KL probe after a rank-1 rejection, counterfactual log) on Qwen3-1.7B | smoke test (NOT a result; rank-1 reject forced by the test hook) | `configs/kl_probe_smoke_qwen.yaml` 0fa7d12e5b0d | - | not registered (pre-commit code) |
| **unstructured**: Unstructured-mode CAP-Prune matrix (started, never progressed past setup) | incomplete | `configs/base.yaml` ef931627011e | - | not registered (pre-commit code) |

## Headline numbers

### exp1-adaptive-pilot: Experiment 1: adaptive candidate evaluation (offline replay, 3 allocation policies)
Folder `adaptive/pilot` (present); docs `docs/adaptive_evaluation.md`; runs: none.
* round_robin: 10,700 questions, accept/reject/inconclusive 0/5/2, false accepts 0
* threshold_aware: 7,700 questions, accept/reject/inconclusive 0/6/1, false accepts 0
* widest_interval: 10,600 questions, accept/reject/inconclusive 0/5/2, false accepts 0

### gate-design: Capability-gate design on development data (MMLU validation) - locked the live gate
Folder `adaptive/gate-dev` (present); docs `docs/live_gate.md`; runs: none.
* locked: {'tolerance': 0.03, 'budget': 5614, 'spending': 'uniform', 'min_sample': 100, 'batch_size': 100, 'alpha_false_accept': 0.05, 'alpha_false_reject': 0.05}

### live-gate-gemini: Experiment 2: capability gate in the live loop, Gemini controller (arms A-D)
Folder `live-gate` (present); docs `docs/live_gate.md`; runs: dense (science b7ea635bd4d2e4b9), greedy_cap__t10__s0 (science e953b3271808439a), llm_cap__t10__s0 (science aaee9401bde68f73), llm_ppl__t10__s0 (science 4e46bc1ccea82d67).
* greedy_cap__t10__s0: MLP/eligible sparsity 3.72 %, stop max_iterations; held-out MMLU (5-shot) worst category STEM +5.18 pts, overall +2.82 pts
* llm_cap__t10__s0: no final summary (run unfinished)
* llm_cap_rr__t10__s0: no final summary (run unfinished)
* llm_ppl__t10__s0: MLP/eligible sparsity 10.42 %, stop target_reached; held-out MMLU (5-shot) worst category STEM +18.23 pts, overall +14.27 pts

### live-gate-ollama: Experiment 2 with a local controller (Ollama Qwen2.5-7B)
Folder `live-gate-ollama` (present); docs `docs/live_gate.md`; runs: dense (science 0ec03024bb4ea634), llm_cap__t10__s0 (science fadff14feeebf704), llm_cap_rr__t10__s0 (science 3e5f4604526b13ed), llm_ppl__t10__s0 (science 2d77cd18140793da).
* llm_cap__t10__s0: MLP/eligible sparsity 1.15 %, stop max_iterations; held-out MMLU (5-shot) worst category Other +1.61 pts, overall +1.25 pts
* llm_cap_rr__t10__s0: MLP/eligible sparsity 1.19 %, stop max_iterations; held-out MMLU (5-shot) worst category Other +1.88 pts, overall +1.33 pts
* llm_ppl__t10__s0: MLP/eligible sparsity 3.94 %, stop max_iterations; held-out MMLU (5-shot) worst category STEM +7.61 pts, overall +3.57 pts

### gap-diagnostic: 2x2 gap diagnostic of the greedy checkpoint (pool vs held-out x 0- vs 5-shot)
Folder `live-gate-diagnostics/greedy_cap_gap` (present); docs `docs/live_gate.md`; runs: none.
* holdout|0: overall +1.84, worst STEM +4.23
* holdout|5: overall +2.82, worst STEM +5.18
* pool|0: overall +1.37, worst STEM +2.78
* pool|5: overall +1.85, worst Humanities +2.34

### fixed-state: Fixed-state controller comparison (Qwen2.5-14B vs 7B, free-form vs shortlist)
Folder `fixed-state/compare` (present); docs `docs/fixed_state.md`; runs: none.
* greedy shortlist: mean worst-category loss +3.97, accepts 1/4
* qwen2.5:14b-instruct free: mean worst-category loss +3.64, accepts 3/12
* qwen2.5:14b-instruct shortlist: mean worst-category loss +3.93, accepts 6/12
* qwen2.5:7b-instruct free: mean worst-category loss +3.70, accepts 6/12
* qwen2.5:7b-instruct shortlist: mean worst-category loss +3.81, accepts 4/12

### ranker: Learned action ranking (offline, leave-one-trajectory-out)
Folder `ranker/data` (present); docs `docs/ranker.md`; runs: none.
* unseen trajectories, mean worst-category loss: random +2.17, greedy +1.65, gradient +1.09, probe +1.17, ridge +1.10, ridge+probe +1.16, gradient sequential @probe budget +1.09, ridge sequential @probe budget +1.10

### gradient-live: Gradient-only top-1 live pilot (10 proposals / 30k questions)
Folder `gradient-live` (present); docs `docs/gradient_live.md`; runs: gradient_top1__t00__s0 (science 2b6007042db5a463).
Provenance note: Ran on uncommitted code. Reproduced exactly with later code: gradient-live-ext replayed attempts 1-10 (shortlists, actions, gate decisions, question counts, per-category counts, final mask) under verify_prefix.
* frozen `03810f5b84f494f6`: 10 accepts / 10 proposals, 20,200 paired gate questions, stop proposal_cap, MLP sparsity 7.44 %
* materialised: 78,643,200 params removed (4.57 %)
* MMLU held-out final split (exploratory (reused questions)): worst Other +0.48, largest simultaneous UB Other +1.45 -> meets the limit; the simultaneous upper bounds support it
* MMLU-CF validation (fresh): worst Social Sciences +0.23, largest simultaneous UB Social Sciences +1.86 -> meets the limit; the simultaneous upper bounds support it

### gradient-live-ext: Extended gradient-only search (arm A: top-1, 30 proposals / 100k questions)
Folder `gradient-live-ext` (present); docs `docs/gradient_live.md`; runs: gradient_top1__t00__s0 (science ee3f94ea2c15507e).
Provenance note: gradient_live.py / gradient_audit.py changed after registration (top-2 fallback, gate margin, logging, reports). Reproduced exactly with the later code: gradient-top2 (arm B) replayed attempts 1-16 under verify_prefix, final mask included.
* frozen `e65e9461315ef207`: 15 accepts / 16 proposals, 36,952 paired gate questions, stop candidate_rejected, MLP sparsity 11.16 %
* materialised: 117,964,800 params removed (6.86 %)
* MMLU-CF validation (exploratory (MMLU-CF validation, inspected in the pilot's audit; comparison only)): worst Other +2.16, largest simultaneous UB Other +3.51 -> point estimates meet the limit, but the intervals do not exclude a loss above it
* MMLU held-out final split (exploratory (reused questions)): worst STEM +3.65, largest simultaneous UB STEM +5.39 -> does NOT meet the limit (a category's point estimate is above it)

### gradient-boundary: Compression boundary of the top-1 trajectory + gate-margin calibration
Folder `gradient-boundary` (present); docs `docs/gradient_live.md`; runs: none.
* attempt 10: 4.57 % params, largest UB MMLU-CF validation +1.86, MMLU held-out final split +1.45, meets audit: True
* attempt 11: 5.03 % params, largest UB MMLU-CF validation +1.51, MMLU held-out final split +1.18, meets audit: True
* attempt 12: 5.48 % params, largest UB MMLU-CF validation +2.67, MMLU held-out final split +2.06, meets audit: True
* attempt 13: 5.94 % params, largest UB MMLU-CF validation +3.48, MMLU held-out final split +1.90, meets audit: False
* attempt 14: 6.40 % params, largest UB MMLU-CF validation +3.95, MMLU held-out final split +5.55, meets audit: False
* attempt 15: 6.86 % params, largest UB MMLU-CF validation +3.51, MMLU held-out final split +5.39, meets audit: False
* attempt 16 rank 2: 7.31 % params, largest UB MMLU-CF validation +3.95, MMLU held-out final split +6.03, meets audit: False
* margin calibration: chosen None pts (conclusive: False)

### gradient-top2: Arm B: gradient top-2 fallback, current gate
Folder `gradient-top2` (present); docs `docs/gradient_live.md`; runs: gradient_top2__t00__s0 (science 08bbcefb5637a4c2).
* frozen `4ac58c5aa8348773`: 17 accepts / 21 proposals, 51,274 paired gate questions, stop fallback_exhausted, MLP sparsity 12.65 %
* materialised: 133,693,440 params removed (7.77 %)
* MMLU-CF validation (exploratory (MMLU-CF validation, inspected in the pilot's audit; comparison only)): worst Other +2.23, largest simultaneous UB Other +3.65 -> point estimates meet the limit, but the intervals do not exclude a loss above it
* MMLU held-out final split (exploratory (reused questions)): worst STEM +4.12, largest simultaneous UB STEM +5.92 -> does NOT meet the limit (a category's point estimate is above it)

### gradient-top2-strict: Arm C: gradient top-2 fallback, stricter gate (margin 2.0 pts, exploratory)
Folder `gradient-top2-strict` (present); docs `docs/gradient_live.md`; runs: gradient_top2__t00__s0 (science 10e532179d07b326).
* frozen `05e68e072909705a`: 7 accepts / 10 proposals, 33,206 paired gate questions, stop fallback_exhausted, MLP sparsity 5.21 %
* materialised: 55,050,240 params removed (3.20 %)
* MMLU-CF validation (exploratory (MMLU-CF validation, inspected in the pilot's audit; comparison only)): worst Other +0.14, largest simultaneous UB Social Sciences +1.05 -> meets the limit; the simultaneous upper bounds support it
* MMLU held-out final split (exploratory (reused questions)): worst Other +0.05, largest simultaneous UB Other +0.86 -> meets the limit; the simultaneous upper bounds support it

### gradient-compare: A vs B vs C live-policy comparison
Folder `gradient-compare` (present); docs `docs/gradient_live.md`; runs: none.
* A (gradient top-1, current gate (the extended run, reused: same settings)): 6.86 % params, 36,952 paired questions, 678 s search; MMLU-CF validation: point estimates meet the limit, but the intervals do not exclude a loss above it; MMLU held-out final split: does NOT meet the limit (a category's point estimate is above it)
* B (gradient top-2, current gate): 7.77 % params, 51,274 paired questions, 962 s search; MMLU-CF validation: point estimates meet the limit, but the intervals do not exclude a loss above it; MMLU held-out final split: does NOT meet the limit (a category's point estimate is above it)
* C (gradient top-2, locked stricter gate): 3.20 % params, 33,206 paired questions, 597 s search; MMLU-CF validation: meets the limit; the simultaneous upper bounds support it; MMLU held-out final split: meets the limit; the simultaneous upper bounds support it

### population-regate: Retrospective population-level re-gating of runs A/B/C (pre-registered rule v1, CPU)
Folder `population-regate` (present); docs `docs/population_gate.md`; runs: none.
* run A: first population non-accept at attempt 1 (inconclusive (revealed items); live accept) -> stop with 0.00 % of parameters removed
* run B: first population non-accept at attempt 1 (inconclusive (revealed items); live accept) -> stop with 0.00 % of parameters removed
* run C: first population non-accept at attempt 3 (inconclusive (revealed items); live accept) -> stop with 0.91 % of parameters removed

### pool-signals: Continuous paired signals on the gate pool vs. exploratory audit losses (7 checkpoints)
Folder `pool-signals` (present); docs `docs/population_gate.md`; runs: none.
* comparison: Spearman per-category / worst / overall: S0 +0.60/+0.82/+0.86; S0b +0.82/+0.93/+0.93; S1 -0.36/-0.54/-0.50; S2 +0.80/+0.96/+0.93
* exploratory: Spearman per-category / worst / overall: S0 +0.90/+0.89/+0.93; S0b +0.83/+0.93/+0.82; S1 -0.15/-0.54/-0.29; S2 +0.80/+0.96/+0.82

### screen-confirm: Screen-then-confirm protocol (v1 + amendment 1: IUT, fixed sequence): confirmation sample sizes (no confirmation run yet)
Folder `screen-confirm` (present); docs `docs/screen_confirm_protocol.md`; runs: none.
* v1 (Bonferroni): confirmation items per category for 80 % power at a true loss of 1.0 pt (final-checkpoint q): Humanities 4,000, Other 5,200, STEM 5,300, Social Sciences 3,750 (total 18,250)
* amendment 1 (IUT + fixed sequence): confirmation items per category for 80 % power at a true loss of 1.0 pt (final-checkpoint q): Humanities 2,800, Other 3,500, STEM 3,600, Social Sciences 2,700 (total 12,600)

### matched-signals: Matched-compression signal test: KL vs. net flip as choice signals among equal-size actions (3 stall parents x 11)
Folder `matched-signals` (present); docs `docs/matched_signals.md`; runs: none.
* lead criterion (KL regret below net flip from n on): 100
* n=100/category pooled regret (pts): S0 0.88, KL 0.36, S1c 0.37, gradient rank 1 2.13, random 1.56
* n=200/category pooled regret (pts): S0 0.65, KL 0.30, S1c 0.39, gradient rank 1 2.13, random 1.56
* n=300/category pooled regret (pts): S0 0.56, KL 0.27, S1c 0.37, gradient rank 1 2.13, random 1.56
* n=400/category pooled regret (pts): S0 0.64, KL 0.27, S1c 0.38, gradient rank 1 2.13, random 1.56

### matched-signals-ordinary: Matched-signal test on ordinary parents (ranker trajectories, 13 x 11) vs. the stall parents; policy recommendation
Folder `matched-signals-ordinary` (present); docs `docs/matched_signals_ordinary.md`; runs: none.
* recommendation (pre-registered rule, n = 100): KL only after a rank-1 rejection
* n=100: where the gate accepted rank 1 (12 parents) KL beats/matches/worse 5/0/7, mean KL - rank 1 +0.13 pts (sign p 0.77)
* n=200: where the gate accepted rank 1 (12 parents) KL beats/matches/worse 5/0/7, mean KL - rank 1 +0.12 pts (sign p 0.77)
* n=300: where the gate accepted rank 1 (12 parents) KL beats/matches/worse 5/0/7, mean KL - rank 1 +0.07 pts (sign p 0.77)
* n=400: where the gate accepted rank 1 (12 parents) KL beats/matches/worse 5/0/7, mean KL - rank 1 +0.10 pts (sign p 0.77)

### confirmatory-smollm3-3b: Confirmatory study, model 1 SmolLM3-3B-Base (pilot = seed 0, main = seeds 1-2; arms a/b/c, every frozen checkpoint scored)
Folder `confirmatory/smollm3-3b` (present); docs `docs/confirmatory_report.md`; runs: none.
* smollm3-3b main ppl_top1__t00__s1: confirmed 37,748,736 params (1.23 %), checkpoint 2; screened final 566,231,040; stop proposal_cap; S1 overshoot 528,482,304; S3 (5 pts) 56,623,104 [added after the pilot]
* smollm3-3b main cap_top1__t00__s1: confirmed 37,748,736 params (1.23 %), checkpoint 2; screened final 94,371,840; stop candidate_rejected; S1 overshoot 56,623,104; S3 (5 pts) 56,623,104 [added after the pilot]
* smollm3-3b main cap_klprobe__t00__s1: confirmed 37,748,736 params (1.23 %), checkpoint 2; screened final 113,246,208; stop fallback_exhausted; S1 overshoot 75,497,472; S3 (5 pts) 56,623,104 [added after the pilot]
* smollm3-3b main ppl_top1__t00__s2: confirmed 75,497,472 params (2.46 %), checkpoint 4; screened final 566,231,040; stop proposal_cap; S1 overshoot 490,733,568; S3 (5 pts) 94,371,840 [added after the pilot]
* smollm3-3b main cap_top1__t00__s2: confirmed 75,497,472 params (2.46 %), checkpoint 4; screened final 94,371,840; stop candidate_rejected; S1 overshoot 18,874,368; S3 (5 pts) 94,371,840 [added after the pilot]
* smollm3-3b main cap_klprobe__t00__s2: confirmed 75,497,472 params (2.46 %), checkpoint 4; screened final 150,994,944; stop fallback_exhausted; S1 overshoot 75,497,472; S3 (5 pts) 113,246,208 [added after the pilot]
* smollm3-3b pilot ppl_top1__t00__s0: confirmed 56,623,104 params (1.84 %), checkpoint 3; screened final 566,231,040; stop proposal_cap; S1 overshoot 509,607,936; S3 (5 pts) 94,371,840 [added after the pilot (post hoc for this batch)]
* smollm3-3b pilot cap_top1__t00__s0: confirmed 56,623,104 params (1.84 %), checkpoint 3; screened final 113,246,208; stop candidate_rejected; S1 overshoot 56,623,104; S3 (5 pts) 94,371,840 [added after the pilot (post hoc for this batch)]
* smollm3-3b pilot cap_klprobe__t00__s0: confirmed 56,623,104 params (1.84 %), checkpoint 3; screened final 169,869,312; stop fallback_exhausted; S1 overshoot 113,246,208; S3 (5 pts) 94,371,840 [added after the pilot (post hoc for this batch)]

### confirmatory-granite-3.3-2b: Confirmatory study, model 2 Granite-3.3-2B-Base (main = seeds 0-2; arms a/b/c, every frozen checkpoint scored)
Folder `confirmatory/granite-3.3-2b` (present); docs `docs/confirmatory_report.md`; runs: none.
* granite-3.3-2b main ppl_top1__t00__s0: confirmed 47,185,920 params (1.86 %), checkpoint 3; screened final 471,859,200; stop proposal_cap; S1 overshoot 424,673,280; S3 (5 pts) 47,185,920 [added after the pilot]
* granite-3.3-2b main cap_top1__t00__s0: confirmed 47,185,920 params (1.86 %), checkpoint 3; screened final 47,185,920; stop candidate_rejected; S1 overshoot 0; S3 (5 pts) 47,185,920 [added after the pilot]
* granite-3.3-2b main cap_klprobe__t00__s0: confirmed 62,914,560 params (2.48 %), checkpoint 4; screened final 94,371,840; stop fallback_exhausted; S1 overshoot 31,457,280; S3 (5 pts) 78,643,200 [added after the pilot]
* granite-3.3-2b main ppl_top1__t00__s1: confirmed 62,914,560 params (2.48 %), checkpoint 4; screened final 471,859,200; stop proposal_cap; S1 overshoot 408,944,640; S3 (5 pts) 62,914,560 [added after the pilot]
* granite-3.3-2b main cap_top1__t00__s1: confirmed 62,914,560 params (2.48 %), checkpoint 4; screened final 62,914,560; stop candidate_rejected; S1 overshoot 0; S3 (5 pts) 62,914,560 [added after the pilot]
* granite-3.3-2b main cap_klprobe__t00__s1: confirmed 78,643,200 params (3.10 %), checkpoint 5; screened final 125,829,120; stop fallback_exhausted; S1 overshoot 47,185,920; S3 (5 pts) 125,829,120 [added after the pilot]
* granite-3.3-2b main ppl_top1__t00__s2: confirmed 47,185,920 params (1.86 %), checkpoint 3; screened final 471,859,200; stop proposal_cap; S1 overshoot 424,673,280; S3 (5 pts) 110,100,480 [added after the pilot]
* granite-3.3-2b main cap_top1__t00__s2: confirmed 47,185,920 params (1.86 %), checkpoint 3; screened final 62,914,560; stop candidate_rejected; S1 overshoot 15,728,640; S3 (5 pts) 62,914,560 [added after the pilot]
* granite-3.3-2b main cap_klprobe__t00__s2: confirmed 47,185,920 params (1.86 %), checkpoint 3; screened final 110,100,480; stop fallback_exhausted; S1 overshoot 62,914,560; S3 (5 pts) 110,100,480 [added after the pilot]

### confirmatory-study: Confirmatory study summary over both models: primary endpoint paired across seeds, C1, C4, C6, S1-S4, cost
Folder `confirmatory/study` (present); docs `docs/confirmatory_report.md`; runs: none.
Provenance note: derived summary with no registration of its own: written by `capprune confirmatory study` at commit 21ab08d (clean tree; study.json records it) from the two registered model folders above
* model 1 smollm3-3b: confirmed params removed, mean over seeds - ppl_top1 56,623,104, cap_top1 56,623,104, cap_klprobe 56,623,104; (b)-(a) same sign in every seed: False; (c)-(b): False
* model 1 C1: mean worst-category gap +0.39 points, 95 % CI [+0.18, +0.59]; C1 criterion True; C4 criterion False
* model 2 granite-3.3-2b: confirmed params removed, mean over seeds - ppl_top1 52,428,800, cap_top1 52,428,800, cap_klprobe 62,914,560; (b)-(a) same sign in every seed: False; (c)-(b): False
* model 2 C1: mean worst-category gap -0.26 points, 95 % CI [-0.38, -0.12]; C1 criterion False; C4 criterion False
* C6 KL vs rank 2: 11 better / 8 worse / 2 ties of 21, p = 0.648; criterion met False; C1 supported False; C4 supported False

### exploratory-confirmatory-outcomes: EXPLORATORY analyses of the scored confirmation outcomes: certification frontier (2-5 points x 500-full items), loss curves, C1 mechanism
Folder `exploratory` (present); docs `docs/exploratory_report.md`; runs: none.
Provenance note: derived from the confirmatory batches' outcomes.npz (SHA-256 checked); the 3-point column reproduces every recorded claim, S3 and S4
* EXPLORATORY (post hoc on the scored confirmation outcomes)
* model 1 smollm3-3b frontier, arm (b), median certified: 2 pts: n=500 0.00 %, n=1000 0.00 %, n=2000 0.61 %, n=full 0.61 %; 3 pts: n=500 0.00 %, n=1000 0.61 %, n=2000 1.23 %, n=full 1.84 %; 5 pts: n=500 0.61 %, n=1000 1.84 %, n=2000 2.46 %, n=full 3.07 %
* model 2 granite-3.3-2b frontier, arm (b), median certified: 2 pts: n=500 0.00 %, n=1000 0.00 %, n=2000 0.62 %, n=full 1.24 %; 3 pts: n=500 0.00 %, n=1000 1.24 %, n=2000 1.86 %, n=full 1.86 %; 5 pts: n=500 1.24 %, n=1000 1.86 %, n=2000 2.48 %, n=full 2.48 %
* model 1 C1 mechanism: Social Sciences pool 954, gap +0.76 pts, 39 % of decisions use the whole pool (8 points: no inference)
* model 2 C1 mechanism: Social Sciences pool 954, gap -0.10 pts, 34 % of decisions use the whole pool (8 points: no inference)

### bound-development: Bound development for paper B: candidate per-category bounds, simulated validity and sample sizes, applied to the scored outcomes; go/no-go
Folder `bound-dev` (present); docs `docs/bound_development_plan.md`; runs: none.
* method development on seen data: it selects a method, it is not a claim
* validity (worst coverage): betting 0.9647 (valid), cp_union 0.9943 (valid), exact_score 0.9502 (valid), normal 0.9260 (not valid)
* best valid bound exact_score; condition 1 (>= 25 % fewer items at 1 pt, q 6-9 %): True (ratios 0.51, 0.51, 0.49, 0.51)
* condition 2 (arm (a) orders, >= 4 of 6 pairs gain a checkpoint; ceiling 5): False (0 of 6); B proceeds: False

### compensation-feasibility: EXPLORATORY: does a ridge least-squares refit of each pruned layer's output weights reduce the accuracy lost per step? Same masks, with and without (Qwen3-1.7B)
Folder `compensation-feasibility` (present); docs `docs/compensation_feasibility_report.md`; runs: none.
* EXPLORATORY (development model Qwen3-1.7B; seen items)
* mask-only reach R_mask = 13 steps (L = 40; extended: False)
* compensated reach R_comp = 13; verdict NO-GO (GO: R_comp >= 2 R_mask and +5; NO-GO: < 1.5 R_mask)

### unstructured-feasibility: EXPLORATORY: does uniform one-shot unstructured Wanda keep every category within 2 points to a much higher compression than channel removal? (Qwen3-1.7B, Qwen3-8B)
Folder `unstructured-feasibility` (present); docs `docs/unstructured_feasibility_report.md`; runs: qwen3-1.7b (science None), qwen3-8b (science None).
* EXPLORATORY (Qwen3-1.7B: seen items; Qwen3-8B: its screening pool, sealed set unopened)
* qwen3-1.7b: reach 2 level(s) = 8.17 % of all parameters; confirmation rule on this set (not a certificate): s10 (8.17 %)
* qwen3-8b: reach 6 level(s) = 25.43 % of all parameters; confirmation rule on this set (not a certificate): s20 (16.96 %)
* verdict on Qwen3-8B: GO (GO: reach >= 20 % of all parameters; NO-GO: < 10 %)

### study2: Study 2: how much uniform one-shot unstructured Wanda survives per-category certification (3 points), by size (Qwen3-4B, 8B, 14B) and in a second family (Granite-3.3-8B-Instruct)
Folder `study2` (present); docs `docs/study2_report.md`; runs: none.
* CONFIRMATORY (each model's sealed set read once, after its freeze list verified)
* qwen3-4b: claims seed 0 s32.5 (29.35 % of all parameters), seed 1 s32.5 (29.35 % of all parameters), seed 2 s30.0 (27.09 % of all parameters)
* qwen3-8b: claims seed 0 s32.5 (27.56 % of all parameters), seed 1 s32.5 (27.56 % of all parameters), seed 2 s30.0 (25.43 % of all parameters)
* qwen3-14b: claims seed 0 s35.0 (31.31 % of all parameters), seed 1 s35.0 (31.31 % of all parameters), seed 2 s35.0 (31.31 % of all parameters)
* granite-3.3-8b: claims seed 0 s30.0 (29.25 % of all parameters), seed 1 s30.0 (29.25 % of all parameters), seed 2 s22.5 (21.93 % of all parameters)
* H1 supported; H2 supported; H3 supported; H4 not evaluated; freeze list 3600b6449b23ebde

### allocation-headroom: EXPLORATORY: with the same number of weights zeroed as uniform 35 %, does a non-uniform Wanda allocation across layers and matrix types lose less in the worst MMLU category? (Qwen3-4B); Part D: mask-only MLP-channel reach on Qwen3-8B
Folder `allocation-headroom` (present); docs `docs/allocation_headroom_report.md`; runs: none.
* EXPLORATORY (Qwen3-4B: its screening pool; this experiment opened no sealed set; SEARCH half for the search, GATE half read once after the selection was committed; Part D: Qwen3-8B's feasibility evaluation set)
* selected allocation: T073; verdict: INCONCLUSIVE
* D (worst-category loss, uniform 35 % minus selected at 35 %, GATE, seeds 0-2) = +0.41 points, 95 % interval [-0.64, +1.72], per seed +0.41, +0.78, +0.34
* Part D (Qwen3-8B, mask-only MLP channels, 3,328 per step): reach 18 steps = 8.99 % of all parameters (modest)

### nm-ladder: EXPLORATORY: how large a share of Qwen3-8B can be put under 2:4, the rest dense, before any MMLU category loses more than 2 points? Order S (the existing N:M mode's order) and Order D (deepest block first), seeds 0-2
Folder `nm-ladder` (present); docs `docs/nm_ladder_report.md`; runs: none.
* EXPLORATORY (Qwen3-8B's feasibility evaluation set, from its screening pool; this experiment opened no sealed set; no speed measured)
* Order D: reach seed 0 the 30 % level = 12.96 % of all parameters zeroed, seed 1 the 30 % level = 12.96 % of all parameters zeroed, seed 2 the 30 % level = 12.96 % of all parameters zeroed
* Order S: reach seed 0 the 10 % level = 4.25 % of all parameters zeroed, seed 1 the 10 % level = 4.25 % of all parameters zeroed, seed 2 the 15 % level = 6.40 % of all parameters zeroed
* better order D; reading GO (GO: reach at or above the 20 % level in 2 of 3 seeds; NO-GO: below the 10 % level); 4.47 GPU hours

### nm-generation: EXPLORATORY: does partial 2:4 (Order D, the nm-ladder's better order) also hurt answers the model has to write? FreebaseQA DEV on Qwen3-8B, with Order S and uniform Wanda for comparison
Folder `nm-generation` (present); docs `docs/nm_generation_report.md`; runs: none.
* EXPLORATORY (Qwen3-8B; FreebaseQA DEV, 2,000 items of the repository's eval split; HELD never scored; no sealed set opened; no speed measured)
* reading: DOES NOT HOLD (Order D at the 30 % level, FreebaseQA loss in points: seed 0 +16.35, seed 1 +17.35, seed 2 +17.65; HOLDS needs <= 2 in seed 0 and in 2 of 3 seeds)
* joint reach (Order D, seed 0, FreebaseQA and MMLU 0-shot within 2 points): none (the first level, 10 %, already exceeds 2 points)
* FreebaseQA loss (points), seed 0: D-s0-L010 +7.40, D-s0-L020 +15.10, D-s0-L030 +16.35, D-s0-L040 +17.10, S-s0-L010 +1.85, S-s0-L020 +6.80, S-s0-L030 +9.25, W-s0-L005 +0.35, W-s0-L010 -0.20, W-s0-L015 -0.10, W-s0-L020 +0.50
* DEV 68bdc9031be7287e, HELD cdeb97afeb1d6eac; 1.96 GPU hours

### study2-generation: EXPLORATORY, post hoc: do Study 2's certified models also keep their factual-QA accuracy? FreebaseQA DEV at each run's certified and first failing level, all four models
Folder `study2-generation` (present); docs `docs/study2_generation_report.md`; runs: none.
* EXPLORATORY, post hoc, descriptive (Study 2's frozen masks; FreebaseQA DEV, 2,000 items; HELD never scored; no sealed set opened; docs/study2_report.md unchanged)
* kept (FreebaseQA loss at the certified level <= 2 points): 0 of 12 runs
* qwen3-4b (dense 35.00 %), loss in points at the claim: seed 0 32.5 % +5.20, seed 1 32.5 % +5.30, seed 2 30 % +4.70
* qwen3-8b (dense 46.25 %), loss in points at the claim: seed 0 32.5 % +3.05, seed 1 32.5 % +2.95, seed 2 30 % +2.40
* qwen3-14b (dense 56.60 %), loss in points at the claim: seed 0 35 % +4.55, seed 1 35 % +5.20, seed 2 35 % +4.45
* granite-3.3-8b (dense 66.55 %), loss in points at the claim: seed 0 30 % +4.30, seed 1 30 % +4.25, seed 2 22.5 % +2.95
* at the first failing level: +3.05 to +7.05; 2.48 GPU hours

### study3: Study 3: do Study 2's MMLU-certified levels hold for factual QA? FreebaseQA's sealed set at Study 2's frozen masks, the same 3-point CP ladder plus a 2-point harm test, all four models
Folder `study3` (present); docs `docs/study3_report.md`; runs: none.
* CONFIRMATORY (FreebaseQA's sealed set, read once per model at Study 2's frozen masks; no MMLU sealed set opened; docs/study2_report.md unchanged)
* qwen3-4b (dense 35.87 %): seed 0 FreebaseQA 22.5 % vs MMLU 32.5 %, harm at the MMLU level +4.84 (lower +3.46, shown), seed 1 FreebaseQA 20 % vs MMLU 32.5 %, harm at the MMLU level +5.19 (lower +3.78, shown), seed 2 FreebaseQA 20 % vs MMLU 30 %, harm at the MMLU level +4.74 (lower +3.43, shown)
* qwen3-8b (dense 47.69 %): seed 0 FreebaseQA 25 % vs MMLU 32.5 %, harm at the MMLU level +3.50 (lower +2.19, shown), seed 1 FreebaseQA 25 % vs MMLU 32.5 %, harm at the MMLU level +4.03 (lower +2.68, shown), seed 2 FreebaseQA 25 % vs MMLU 30 %, harm at the MMLU level +3.15 (lower +1.90, not shown)
* qwen3-14b (dense 57.83 %): seed 0 FreebaseQA 22.5 % vs MMLU 35 %, harm at the MMLU level +5.67 (lower +4.27, shown), seed 1 FreebaseQA 22.5 % vs MMLU 35 %, harm at the MMLU level +5.97 (lower +4.55, shown), seed 2 FreebaseQA 22.5 % vs MMLU 35 %, harm at the MMLU level +5.80 (lower +4.39, shown)
* granite-3.3-8b (dense 68.26 %): seed 0 FreebaseQA 20 % vs MMLU 30 %, harm at the MMLU level +4.06 (lower +2.61, shown), seed 1 FreebaseQA 20 % vs MMLU 30 %, harm at the MMLU level +4.56 (lower +3.08, shown), seed 2 FreebaseQA 20 % vs MMLU 22.5 %, harm at the MMLU level +2.34 (lower +1.12, not shown)
* F1 supported (12 of 12 runs below the MMLU claim); F2 supported (harm shown in 10 runs, 4 models); with Holm supported (9 runs); n 3967; 9.33 GPU hours

### proposal-compare-a: EXPLORATORY: the proposal's 2 x 2, controller (local LLM, heuristic) x acceptance rule (perplexity rollback, CAP gate), Qwen3-1.7B at a 20 % target, seeds 0-2, plus round-robin arm D
Folder `proposal-compare/partA` (present); docs `docs/fourway_report.md`; runs: dense (science 174bb3bcef914166), greedy_cap__t20__s0 (science 3bacee7b7caa1adb), greedy_cap__t20__s1 (science d9af66687cd7adb5), greedy_cap__t20__s2 (science b5d4ad70945c4617), greedy_ppl__t20__s0 (science cbd7bcdcb6e87f31), greedy_ppl__t20__s1 (science 34d520937ae315a9), greedy_ppl__t20__s2 (science 56c49e621319c2b6), llm_cap__t20__s0 (science 724287a27bec0122), llm_cap__t20__s1 (science f2caa378c2e4dfa6), llm_cap__t20__s2 (science 834b2abe259de1a2), llm_cap_rr__t20__s0 (science 828b1e7d4c793b94), llm_cap_rr__t20__s1 (science 2500fb2f4fe5081a), llm_cap_rr__t20__s2 (science 34dec5401fd57ba0), llm_ppl__t20__s0 (science 3c5def0d03969a11), llm_ppl__t20__s1 (science ee3b459bdd7f9a67), llm_ppl__t20__s2 (science 58232826fcbf6064).
* EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; description only)
* greedy_cap: seed 0 MLP sparsity 3.72 %, held-out largest loss +5.18 (STEM), 29,927 questions, max_iterations; seed 1 MLP sparsity 3.35 %, held-out largest loss +5.55 (STEM), 25,725 questions, max_iterations; seed 2 MLP sparsity 4.46 %, held-out largest loss +4.81 (STEM), 28,922 questions, max_iterations
* greedy_ppl: seed 0 MLP sparsity 20.09 %, held-out largest loss +34.49 (Social Sciences), 0 questions, target_reached; seed 1 MLP sparsity 20.28 %, held-out largest loss +35.30 (Social Sciences), 0 questions, target_reached; seed 2 MLP sparsity 20.28 %, held-out largest loss +34.75 (Other), 0 questions, target_reached
* llm_cap: seed 0 MLP sparsity 0.86 %, held-out largest loss +1.59 (STEM), 37,426 questions, max_iterations; seed 1 MLP sparsity 1.56 %, held-out largest loss +3.16 (Other), 26,069 questions, max_iterations; seed 2 MLP sparsity 1.23 %, held-out largest loss +1.66 (Other), 36,725 questions, max_iterations
* llm_ppl: seed 0 MLP sparsity 2.94 %, held-out largest loss +4.29 (Other), 0 questions, max_iterations; seed 1 MLP sparsity 3.61 %, held-out largest loss +6.22 (Other), 0 questions, max_iterations; seed 2 MLP sparsity 3.20 %, held-out largest loss +4.83 (Other), 0 questions, max_iterations
* llm_cap_rr: seed 0 MLP sparsity 1.23 %, held-out largest loss +1.98 (Other), 41,552 questions, max_iterations; seed 1 MLP sparsity 2.23 %, held-out largest loss +0.64 (Other), 21,700 questions, max_iterations; seed 2 MLP sparsity 0.93 %, held-out largest loss +3.49 (STEM), 35,783 questions, max_iterations
* controller_cap (llm_cap - greedy_cap): largest loss -3.04 points [t95 -4.56, -1.53], sparsity -2.63 points
* controller_ppl (llm_ppl - greedy_ppl): largest loss -29.73 points [t95 -31.18, -28.29], sparsity -16.96 points
* gate_heuristic (greedy_cap - greedy_ppl): largest loss -29.67 points [t95 -30.47, -28.86], sparsity -16.37 points
* gate_llm (llm_cap - llm_ppl): largest loss -2.97 points [t95 -3.57, -2.38], sparsity -2.03 points
* run GPU hours 3.40 of 16 (worker card 2.11, controller card 1.30; the live-bench sessions are added in docs/fourway_report.md)

### proposal-compare-b: EXPLORATORY: four testing strategies (equal, observed loss, uncertainty, CAP-Prune) replayed at 1,000-3,000 questions per checkpoint on the stored outcomes of Study 2 and paper A (395 checkpoints)
Folder `proposal-compare/partB` (present); docs `docs/budget_replay_report.md`; runs: none.
* EXPLORATORY (no model run; stored per-item outcomes of Study 2 and paper A; description only)
* 395 checkpoints: SAFE 175, BORDERLINE 39, HARMFUL 181; 200 replay seeds
* balanced at 3,000: 1004 questions, accepted 44.5 %, undecided 10.0 %, false accepts 1.4 % of HARMFUL, false rejects 3.3 % of SAFE
* cap at 3,000: 911 questions, accepted 47.0 %, undecided 7.4 %, false accepts 1.8 % of HARMFUL, false rejects 3.1 % of SAFE
* loss_ranked at 3,000: 865 questions, accepted 50.9 %, undecided 6.2 %, false accepts 3.6 % of HARMFUL, false rejects 1.2 % of SAFE
* neyman at 3,000: 1001 questions, accepted 44.7 %, undecided 10.0 %, false accepts 1.4 % of HARMFUL, false rejects 3.2 % of SAFE

### proposal-compare-matched: EXPLORATORY: Part A follow-up, arms A and B (local LLM) against arm E (heuristic + perplexity) at matched MLP sparsity, Qwen3-1.7B, seeds 0-2
Folder `proposal-compare/matched` (present); docs `docs/fourway_report.md`; runs: none.
* EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; description only)
* reproduction check: dense 512/512, llm_ppl__t20__s0 8428/8428 held-out items agree with the stored audits
* llm_cap - greedy_ppl at the nearest E state, largest loss +1.30 points [t95 -2.57, +5.17]: seed 0 0.86 % vs 1.12 % +0.51; seed 1 1.56 % vs 1.12 % +3.09; seed 2 1.23 % vs 1.12 % +0.29
* llm_ppl - greedy_ppl at the nearest E state, largest loss +1.47 points [t95 -5.26, +8.20]: seed 0 2.94 % vs 2.42 % +1.17; seed 1 3.61 % vs 4.09 % +4.32; seed 2 3.20 % vs 2.42 % -1.08

### proposal-compare-gemini: EXPLORATORY: Part A follow-up with the base paper's controller (Gemini gemini-3-flash-preview): arms A and B re-run, seeds 0-2, matched sparsity against arm E, two advantage criteria
Folder `proposal-compare/gemini` (present); docs `docs/fourway_report.md`; runs: llm_cap__t20__s0 (science 03bf4a9a939636bd), llm_cap__t20__s1 (science 5077882f18216a65), llm_cap__t20__s2 (science 46a56de3c2dad055), llm_ppl__t20__s0 (science 8d2f0557fee19290), llm_ppl__t20__s1 (science 6c02079da721d1e2), llm_ppl__t20__s2 (science 269ee5ce28eb42e7).
* EXPLORATORY (Qwen3-1.7B, the development model, held-out data inspected before; Gemini controller)
* B-Gemini: Gemini + CAP gate: seed 0 MLP sparsity 8.71 %, largest loss +3.86 (STEM), 27,066 questions, max_iterations; seed 1 MLP sparsity 3.61 %, largest loss +5.71 (STEM), 27,266 questions, max_iterations; seed 2 MLP sparsity 4.50 %, largest loss +4.39 (STEM), 30,327 questions, max_iterations
* A-Gemini: Gemini + perplexity: seed 0 MLP sparsity 19.87 %, largest loss +26.10 (Social Sciences), 0 questions, target_reached; seed 1 MLP sparsity 18.86 %, largest loss +27.67 (Social Sciences), 0 questions, agent_stop; seed 2 MLP sparsity 20.09 %, largest loss +27.45 (Social Sciences), 0 questions, target_reached
* criterion 1, llm_cap vs arm E at matched sparsity: lower in seeds [0, 2] -> holds
* criterion 1, llm_ppl vs arm E at matched sparsity: lower in seeds [0, 1, 2] -> holds
* criterion 2, B-Gemini vs arm C (more sparsity, no higher loss): seeds [0, 2] -> holds
* Gemini cost $0.79 as recorded in the journals (retried replies not included; see the report); models that answered ['gemini-3-flash-preview']
* GPU hours 1.47 of 3

### kl-probe-smoke-qwen: GPU smoke test of the amendment-2 proposer (KL probe after a rank-1 rejection, counterfactual log) on Qwen3-1.7B
Folder `_smoke/kl-probe-qwen` (present); docs `docs/screen_confirm_protocol.md`; runs: gradient_top1__t00__s0 (science 293cb08bc808f2a1).
* gradient_top1__t00__s0: stop proposal_cap, 6,500 questions charged (KL probe 4,000), probe picks [3]

### unstructured: Unstructured-mode CAP-Prune matrix (started, never progressed past setup)
Folder `unstructured` (present); docs `README.md`; runs: cap_prune__t20__s0 (science 10d1da77622d1a41), dense (science eaf17ecc04a66c2d).
* cap_prune__t20__s0: no final summary (run unfinished)

## Checkpoint archive (every accepted state, rebuilt and verified)

* `C:\Users\elbas\cap-prune-runs\gradient-live\gradient_top1__t00__s0`: archived, 10 states
* `C:\Users\elbas\cap-prune-runs\gradient-live-ext\gradient_top1__t00__s0`: archived, 15 states
* `C:\Users\elbas\cap-prune-runs\gradient-top2\gradient_top2__t00__s0`: archived, 17 states
* `C:\Users\elbas\cap-prune-runs\gradient-top2-strict\gradient_top2__t00__s0`: archived, 7 states
* `C:\Users\elbas\cap-prune-runs\live-gate\dense`: nothing to archive (no accepted state), 0 states
* `C:\Users\elbas\cap-prune-runs\live-gate\greedy_cap__t10__s0`: archived, 4 states
* `C:\Users\elbas\cap-prune-runs\live-gate\llm_cap__t10__s0`: archived, 4 states
* `C:\Users\elbas\cap-prune-runs\live-gate\llm_ppl__t10__s0`: archived, 2 states
* `C:\Users\elbas\cap-prune-runs\live-gate-ollama\dense`: nothing to archive (no accepted state), 0 states
* `C:\Users\elbas\cap-prune-runs\live-gate-ollama\llm_cap__t10__s0`: archived, 8 states
* `C:\Users\elbas\cap-prune-runs\live-gate-ollama\llm_cap_rr__t10__s0`: archived, 7 states
* `C:\Users\elbas\cap-prune-runs\live-gate-ollama\llm_ppl__t10__s0`: archived, 10 states
* `C:\Users\elbas\cap-prune-runs\unstructured\cap_prune__t20__s0`: nothing to archive (no accepted state), 0 states
* `C:\Users\elbas\cap-prune-runs\unstructured\dense`: nothing to archive (no accepted state), 0 states

## Test records

* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_081017c1df2d`: 129 passed in 805.83s (0:13:25) (commit `081017c1df2d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_19caeeb4f434`: 104 passed in 790.08s (0:13:10) (commit `19caeeb4f434`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_5ebd540e74e4`: 138 passed in 928.02s (0:15:28) (commit `5ebd540e74e4`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_6bb49c4e18dc`: 114 passed in 834.59s (0:13:54) (commit `6bb49c4e18dc`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_d3864f0d5e83`: 120 passed in 764.70s (0:12:44) (commit `d3864f0d5e83`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-23_earlier-session`: see folder (commit `n/a`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-24_21ab08de3818`: 154 passed in 939.68s (0:15:39) (commit `21ab08de3818`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-24_fbb65f148b39`: 147 passed in 863.59s (0:14:23) (commit `fbb65f148b39`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-25_1664df04c7e3`: 154 passed in 996.78s (0:16:36) (commit `1664df04c7e3`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-25_355866462662`: 171 passed in 1114.91s (0:18:34) (commit `355866462662`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_1845d412a15d`: 181 passed in 998.80s (0:16:38) (commit `1845d412a15d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_4324cce9d4c9`: 172 passed in 1142.76s (0:19:02) (commit `4324cce9d4c9`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_5e9146ac6f0f`: 181 passed in 988.78s (0:16:28) (commit `5e9146ac6f0f`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_c67746fa0d59`: 181 passed in 1103.06s (0:18:23) (commit `c67746fa0d59`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_d541290ce453`: 172 passed in 1222.65s (0:20:22) (commit `d541290ce453`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-26_f547e00809a7`: 181 passed in 1011.69s (0:16:51) (commit `f547e00809a7`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-27_6690aed46d4f`: 214 passed in 1101.11s (0:18:21) (commit `6690aed46d4f`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-27_d77b9f34e08d`: 1 failed, 193 passed in 1555.59s (0:25:55) (commit `d77b9f34e08d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-27_d77b9f34e08d_r2`: interrupted (power outage), no result (commit `d77b9f34e08d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-27_d77b9f34e08d_r3`: 194 passed in 1154.62s (0:19:14) (commit `d77b9f34e08d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-29_2d3407851a1b`: 234 passed in 1287.95s (0:21:27) (commit `2d3407851a1b`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-11-29_42bad2d68db1`: 220 passed in 1206.96s (0:20:06) (commit `42bad2d68db1`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-06_f3fe8415d61d`: 243 passed in 1260.32s (0:21:00) (commit `f3fe8415d61d`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_003c1c3c062f`: 316 passed in 1306.59s (0:21:46) (commit `003c1c3c062f`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_5712ed8e4901`: 234 passed in 1402.69s (0:23:22) (commit `5712ed8e4901`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_84e4439106b2`: 280 passed in 1153.11s (0:19:13) (commit `84e4439106b2`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_875451182221`: 285 passed in 1356.60s (0:22:36) (commit `875451182221`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_b3858bcb794e`: 257 passed in 1372.19s (0:22:52) (commit `b3858bcb794e`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_b8384d8c639e`: 269 passed in 1145.90s (0:19:05) (commit `b8384d8c639e`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_bd13e5468282`: 309 passed in 1334.78s (0:22:14) (commit `bd13e5468282`)
* `C:\Users\elbas\cap-prune-runs\_tests\2026-12-07_e3dad147e9a0`: 299 passed in 1305.88s (0:21:45) (commit `e3dad147e9a0`)

## Backups (verified copies of the runs root)

* 2026-11-23_170822: `cap-prune-runs_2026-11-23_170822_9c4891aa6438.zip` (111 MB, 2398 files, sha256 `ff583044aa138247...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-23_170822_9c4891aa6438.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-23_170822_9c4891aa6438.zip` verified=True
* 2026-11-23_175649: `cap-prune-runs_2026-11-23_175649_6bb49c4e18dc.zip` (119 MB, 3913 files, sha256 `7b3a65b922adacea...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-23_175649_6bb49c4e18dc.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-23_175649_6bb49c4e18dc.zip` verified=True
* 2026-11-23_185601: `cap-prune-runs_2026-11-23_185601_7ba4d2cd25f6.zip` (135 MB, 5437 files, sha256 `a08ed0642b2f8652...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-23_185601_7ba4d2cd25f6.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-23_185601_7ba4d2cd25f6.zip` verified=True
* 2026-11-23_211610: `cap-prune-runs_2026-11-23_211610_b51875043128.zip` (180 MB, 6974 files, sha256 `33f7ac526ef29aff...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-23_211610_b51875043128.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-23_211610_b51875043128.zip` verified=True
* 2026-11-23_221838: `cap-prune-runs_2026-11-23_221838_b97fbb89e772.zip` (187 MB, 8687 files, sha256 `689985a3fa25dd8d...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-23_221838_b97fbb89e772.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-23_221838_b97fbb89e772.zip` verified=True
* 2026-11-24_022031: `cap-prune-runs_2026-11-24_022031_2a8f20ddddc2.zip` (284 MB, 10692 files, sha256 `6a74e6a48b84ee9d...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-24_022031_2a8f20ddddc2.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-24_022031_2a8f20ddddc2.zip` verified=True
* 2026-11-25_092139: `cap-prune-runs_2026-11-25_092139_1664df04c7e3.zip` (733 MB, 15144 files, sha256 `99e7d591d14fe6f3...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-25_092139_1664df04c7e3.zip` verified=True; `c:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-25_092139_1664df04c7e3.zip` verified=True
* 2026-11-25_110330: `cap-prune-runs_2026-11-25_110330_355866462662.zip` (740 MB, 16905 files, sha256 `4e128ac7a384e460...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-25_110330_355866462662.zip` verified=True; `c:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-25_110330_355866462662.zip` verified=True
* 2026-11-26_113120: `cap-prune-runs_2026-11-26_113120_5e9146ac6f0f.zip` (3051 MB, 22483 files, sha256 `ee3432caa7c4c76f...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-26_113120_5e9146ac6f0f.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-26_113120_5e9146ac6f0f.zip` verified=True
* 2026-11-27_092409: `cap-prune-runs_2026-11-27_092409_1a20c4a5c5f9.zip` (3106 MB, 32960 files, sha256 `9507cf44a5650eee...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-27_092409_1a20c4a5c5f9.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-27_092409_1a20c4a5c5f9.zip` verified=True
* 2026-11-29_045207: `cap-prune-runs_2026-11-29_045207_42bad2d68db1.zip` (3153 MB, 36997 files, sha256 `0b9bce1612f2aa30...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-29_045207_42bad2d68db1.zip` verified=True; `c:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-29_045207_42bad2d68db1.zip` verified=True
* 2026-11-30_045407: `cap-prune-runs_2026-11-30_045407_71576eb8eca4.zip` (3301 MB, 39348 files, sha256 `ca7a0f361890fe3b...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-11-30_045407_71576eb8eca4.zip` verified=True; `c:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-11-30_045407_71576eb8eca4.zip` verified=True
* 2026-12-06_171748: `cap-prune-runs_2026-12-06_171748_f3fe8415d61d.zip` (3390 MB, 42091 files, sha256 `f57887a6f8409ec3...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-06_171748_f3fe8415d61d.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-06_171748_f3fe8415d61d.zip` verified=True
* 2026-12-07_004711: `cap-prune-runs_2026-12-07_004711_5712ed8e4901.zip` (3452 MB, 44240 files, sha256 `c17036cddfd663df...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_004711_5712ed8e4901.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_004711_5712ed8e4901.zip` verified=True
* 2026-12-07_044205: `cap-prune-runs_2026-12-07_044205_b8384d8c639e.zip` (3501 MB, 48529 files, sha256 `07fbb47e76235945...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_044205_b8384d8c639e.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_044205_b8384d8c639e.zip` verified=True
* 2026-12-07_080252: `cap-prune-runs_2026-12-07_080252_84e4439106b2.zip` (3523 MB, 50697 files, sha256 `0b3203c7624ccc39...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_080252_84e4439106b2.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_080252_84e4439106b2.zip` verified=True
* 2026-12-07_105451: `cap-prune-runs_2026-12-07_105451_875451182221.zip` (3545 MB, 52891 files, sha256 `fd4ef6ec758351e5...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_105451_875451182221.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_105451_875451182221.zip` verified=True
* 2026-12-07_180904: `cap-prune-runs_2026-12-07_180904_e3dad147e9a0.zip` (3577 MB, 55390 files, sha256 `a165fd2be8d0c90b...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_180904_e3dad147e9a0.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_180904_e3dad147e9a0.zip` verified=True
* 2026-12-07_220119: `cap-prune-runs_2026-12-07_220119_bd13e5468282.zip` (3702 MB, 58782 files, sha256 `4d4952bf3ce94d4c...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_220119_bd13e5468282.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_220119_bd13e5468282.zip` verified=True
* 2026-12-07_233307: `cap-prune-runs_2026-12-07_233307_003c1c3c062f.zip` (3723 MB, 61212 files, sha256 `985e23b6ef7561d3...`) -> `E:\cap-prune-backups\cap-prune-runs_2026-12-07_233307_003c1c3c062f.zip` verified=True; `C:\Users\elbas\OneDrive\Documents\Education\NYU Tandon - GY\Efficient AI Computing Algorithm and Implementation\project\CAP-Prune-backups\cap-prune-runs_2026-12-07_233307_003c1c3c062f.zip` verified=True
