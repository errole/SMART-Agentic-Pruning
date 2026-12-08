# Proposal comparison: plan (2026-12-07)

**Status: EXPLORATORY.** This plan fixes everything below before any Part A run or Part B replay. It is committed and
pushed first; the commit is cited in both reports.
* **Question.** The course proposal promised two comparisons:
  * **Part A:** "separately measure the contributions of adaptive testing and LLM-guided pruning", under matched
    testing and controller/search budgets.
  * **Part B:** compare "equal testing across domains, allocation based on observed loss, a statistical uncertainty
    policy, and CAP-Prune under matched testing ... budgets".
* **Part A's model, Qwen3-1.7B, is the development model.** Its held-out data (the MMLU final split, FreebaseQA eval
  and WikiText-2 test) has been inspected before, in the live-gate pilots and the gap diagnostic. Both reports say so.
* **Description only.** No hypothesis is tested and no pass/fail verdict is given.
* **Code:** [`capprune/proposal_compare.py`](../capprune/proposal_compare.py) (analysis and replay, CPU),
  [`configs/proposal_compare.yaml`](../configs/proposal_compare.yaml), the `proposal-compare` CLI command and
  [`tests/test_proposal_compare.py`](../tests/test_proposal_compare.py). The runs themselves use the existing
  `supervise` and `live-bench` commands, unchanged.

**Hard rules.**
1. No `sealed/` folder is opened. Stored per-item outcome files of finished studies are read; nothing is written under
   `study2/`, `study3/`, `confirmatory/` or any existing run folder. All outputs go to
   `~/cap-prune-runs/proposal-compare/`.
2. No package is installed, upgraded or removed.
3. Branch `research/proposal-compare` from `origin/main` (`bb42ec1`), in `C:\Users\elbas\cap-prune-alloc`.
4. Everything is resumable. One process per card, pinned.
5. Part A's budget is 16 GPU hours. Part B uses no GPU.

## Part A: LLM guidance against adaptive testing (Qwen3-1.7B)

### A1. Arms: controller x acceptance rule

| arm | method | controller | acceptance rule | status |
|---|---|---|---|---|
| A | `llm_ppl` | local LLM | perplexity rollback (> 15 % vs parent, as in the base paper) | existing live-gate arm |
| B | `llm_cap` | local LLM | CAP capability gate, threshold-aware allocation | existing live-gate arm |
| E | `greedy_ppl` | heuristic (`HeuristicController`) | perplexity rollback | **new: the missing cell** |
| C | `greedy_cap` | heuristic | CAP capability gate, threshold-aware allocation | existing live-gate arm |
| D | `llm_cap_rr` | local LLM | CAP capability gate, round-robin allocation | existing; **the extra arm** |

* **A, B, E and C form the 2 x 2.** D is not part of any comparison; it is reported on its own.
* **D runs last,** after all 2 x 2 runs, and is the first thing dropped if the budget requires it (A6).
* **`greedy_ppl`** is a new method entry in the config only: `{controller: heuristic, gate: ppl}`. No code changes.

### A2. Settings, identical across arms

Inherited unchanged from [`live_gate_local.yaml`](../configs/live_gate_local.yaml) and
[`live_gate.yaml`](../configs/live_gate.yaml) (the live-gate pilot), except where marked.

| setting | value |
|---|---|
| model | `Qwen/Qwen3-1.7B`, bf16, the cached weights the pilots used |
| pruning | structured Wanda on MLP channels, multiples of 64; units `L0.mlp`…`L27.mlp`; per-unit cap 0.875 |
| actions | each proposal adds 0.01–0.10 sparsity per unit it names |
| calibration | C4 train windows of the run seed (128 × 2,048 tokens) |
| iteration limit | **10 proposals per run**; no patience stop (`patience: null`) |
| target | **0.20 of the eligible (MLP) weights** (changed from the pilot's 0.10: the proposal's lower target), tolerance 0.005 |
| seeds | **0, 1, 2** (changed from the pilot's seed 0 only) |
| perplexity rule | roll back if the C4-validation perplexity (32 × 2,048 tokens) rises by more than 15 % against the parent |
| capability gate | the locked gate: tolerance 3 points per MMLU category, budget 5,614 questions (the whole pruning-time probe pool), minimum sample and batch 100, α 0.05 per side, uniform spending, order seed 0 |
| final audit | MMLU final split (60 % of MMLU test, 8,428 items, 5-shot), FreebaseQA eval (3,996 items), WikiText-2 test |
| deployment check | off during the search |

* **Run folders are new:** `~/cap-prune-runs/proposal-compare/partA/<method>__t20__s<seed>/`, and one dense
  reference run, `dense/`.
* **The heuristic controller** uses the pilot's settings: first step 1 % of eligible weights, ×1.25 after an accept
  with perplexity change under 2 %, ×0.5 after a rollback, capped at 3 %. With 10 proposals it cannot pass about
  23 %, and only if every step is accepted. This is part of the matched search budget, not a change.

### A3. Controller

* **Model:** Ollama `qwen2.5:7b-instruct`, digest `845dbda0ea48…`, Q4_K_M, the pilot's model. The settings are
  the same for every LLM arm:
  * temperature 0.5, max tokens 8,192, history window 1;
  * the run seed is sent with every request;
  * on an outage the run pauses and the supervisor retries (`on_unavailable: pause`).
* **Server: a separate Ollama server on `127.0.0.1:11435`,** pinned to card 1 (`GPU-b71feb2f…`).
  * It runs CUDA only (Vulkan off), with a 32,768-token context, the pilot's.
  * Ollama is version 0.40.19. The pilot ran 0.40.16; the tray app has since updated itself.
  * The user's own Ollama server on 11434 is left as it is, with no model loaded. Stopping it was refused, so the
    config's only change to the controller is the endpoint URL.
* **controller-check passed** before this plan was written, on 2026-12-07 at 18:47
  (`~/cap-prune-runs/proposal-compare/controller-check/`):
  * the pilot's check prompt (Gemini arm B, iteration 2, read from a copy of its cache) was sent through the
    experiment's adapter;
  * the JSON was complete on the first try, with no unknown units, every increment in [0.01, 0.10], and none over
    the unit cap;
  * the model loaded on card 1 only, fully in GPU memory, with a 32,768-token context.

### A4. Hardware and order

* **Card 0** (`GPU-fd9a22de…`, which does not drive the display) runs every pruning worker, one at a time
  (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). **Card 1** holds only the controller server.
* **Order:**
  1. `supervise --methods dense,llm_ppl,llm_cap,greedy_ppl,greedy_cap` (dense, then seed-major);
  2. `supervise --methods llm_cap_rr`, subject to A6;
  3. the controller model is unloaded, and live-bench runs on card 0 (A8);
  4. `proposal-compare partA`.
* **Resuming:** rerun the same driver. `supervise` skips finished runs and resumes a partial run from its last
  checkpoint. The driver restarts the pinned controller server if it is not answering. Restarts are logged and
  reported.

### A5. Per run (the proposal's list)

* **Achieved sparsity:** the share of eligible MLP weights removed (`achieved_sparsity`). The share of all
  parameters comes from live-bench.
* **Largest domain loss on held-out MMLU:** per category, dense accuracy minus pruned accuracy on all 8,428
  final-split items, as `live-report` computes it. Also the overall MMLU loss.
* **FreebaseQA** exact match and **WikiText-2** perplexity, next to dense.
* **Total GPU time:** the run's GPU seconds (wall time minus controller wait) and its wall time, from its summary.
* **Questions used:**
  * capability arms: the MMLU probe questions scored by the gate, summed over attempts;
  * perplexity arms: 0 MMLU questions, plus the number of perplexity evaluations (32 C4 windows each).
* **Decisions and stop:** accept, reject, inconclusive and stop counts; the stop reason (`max_iterations`,
  `target_reached` or `agent_stop`); and early stops, meaning any stop reason other than `max_iterations`.
* **Controller validity:** valid proposals, fallbacks, unknown units and clamped increments, plus rollback and parent
  digest checks.

### A6. Budget

**Estimate.** The local pilot's run times were measured on an RTX 5090 at a 10 % target: dense 312 s, `llm_ppl` 484 s,
`llm_cap` 778 s, `llm_cap_rr` 814 s, and `greedy_cap` 608 s in the Gemini run's folder. At a 20 % target the
capability arms should meet more rejections, each costing up to 5,614 questions.

| item | central | upper |
|---|---|---|
| dense audit | 0.1 h | 0.1 h |
| 6 perplexity runs (A, E) | 0.9 h | 1.2 h |
| 9 capability runs (B, C, D) | 2.3 h | 3.2 h |
| 3 live-bench sessions | 0.5 h | 0.6 h |
| **card 0 (workers)** | **3.8 h** | **5.1 h** |
| card 1 held for the controller during the 9 LLM runs | 2.0 h | 2.8 h |
| **total** | **5.8 h** | **7.9 h** |

* **Accounting.** GPU hours = card 0's worker time plus card 1's time while the LLM runs hold it. Card 1 is counted
  in full, although the controller is busy only about 1–3 s per proposal.
* The two RTX PRO 6000 Max-Q cards differ from the pilot's 5090. Even at 1.5 times the upper estimate (12 h), the
  total is within the 16 h budget, so the extra arm D is included.
* **Drop rule.** After the 2 x 2 runs, the measured total is projected forward. If finishing D and the bench would pass
  16 h, D is dropped (first one seed at a time, last seed first), then the bench. The four arms and three seeds are
  always kept.

### A7. Comparisons (fixed now; description only)

Each difference is the first arm minus the second, **paired by seed** (same calibration windows, same gate question
orders):

| comparison | first − second |
|---|---|
| gate effect, LLM controller | `llm_cap` − `llm_ppl` |
| gate effect, heuristic controller | `greedy_cap` − `greedy_ppl` |
| controller effect, perplexity rule | `llm_ppl` − `greedy_ppl` |
| controller effect, CAP gate | `llm_cap` − `greedy_cap` |

Each comparison is reported on two endpoints:
* **The largest held-out category loss** (points).
  * Per seed: the difference, with a 95 % paired, category-stratified item bootstrap interval. It uses 2,000
    resamples, with items resampled jointly for dense and both arms, and the largest category recomputed in each
    resample.
  * Over seeds: the mean difference with a 95 % t interval (2 degrees of freedom).
* **Achieved sparsity** (points of eligible weights). Per-seed differences, and their mean with the same t interval.

Notes:
* **What the two kinds of interval cover.** The item bootstrap covers item sampling for one seed. The t interval
  covers variation across seeds, and with three seeds it is wide.
* **No pass/fail verdict.** The two effects are reported side by side. The 2 x 2 is not tested for interaction.

### A8. Speed and memory

* `live-bench` runs without code changes, so it is used, with `live_bench` settings from the pilot: prompt 512, 128
  generated tokens, batch 1, 5 warm-ups and 20 interleaved rounds.
* **One session per seed,** with `--set "matrix.seeds=[s]"`. A single session over three seeds would key models by
  arm and mix up the seeds, so each session holds dense and that seed's five selected checkpoints.
* Every session runs on card 0 after all runs, with the controller model unloaded and no other process on card 0.
* **Reported against each session's own dense model:**
  * prompt-processing (prefill) latency;
  * token-generation (decode) latency;
  * their pruned/dense ratios with bootstrap 95 % intervals and the tool's verdict;
  * peak GPU memory.
  * A session whose dense decode spread exceeds 10 % of its median is marked noisy, as the tool does.

## Part B: testing strategies at a fixed question budget (no GPU)

### B1. The replay cache

Every scored checkpoint's stored per-item outcomes, from two finished studies. No model is run.

| study | files | checkpoints | items per checkpoint |
|---|---|---|---|
| Study 2 | `study2/confirm/<model>/runs/seed<s>/<level>/outcomes.npz`, 4 models × 3 seeds × 12 levels | 144 | 13,100 (MMLU test) |
| paper A confirmatory study | `confirmatory/<model>/batches/<batch>/<run>.outcomes.npz`, SmolLM3-3B (3 pilot + 6 main runs), Granite-3.3-2B (9 main runs) | 251 | 13,100 (MMLU-CF) |

* **Each file is checked against the SHA-256 in its record** (`result.json`, `confirm.json`) before it is used.
  * Each checkpoint's per-category counts must reproduce the recorded counts.
  * Its recomputed certificate must equal the recorded `pass`.
* **Excluded:**
  * Study 2's S3 5-shot rescoring (`s3_5shot.npz`), which is a second scoring of an already-included checkpoint;
  * the Granite precheck folder, which holds no scored checkpoint.
* **Included:** paper A's checkpoints scored after a run's first failure ("descriptive only" in that study). They
  are scored checkpoints with stored outcomes.
* Item ids and categories come from the outcome files themselves, so no `sealed/` file is needed.

### B2. Ground truth per checkpoint (from all its stored items)

| label | rule |
|---|---|
| SAFE | the 3-point certificate holds: in every category the one-sided 95 % Clopper–Pearson union upper bound on the paired loss is at most 3 points (`screen_confirm.iut_test`, both studies' own test) |
| HARMFUL | some category's observed loss exceeds 3 points |
| BORDERLINE | neither |

The count of each is reported, overall and by model.

### B3. Policies: the existing implementations in [`search/testing.py`](../capprune/search/testing.py)

| the proposal's strategy | repo policy | the next round's questions go… |
|---|---|---|
| equal testing across domains | `balanced` | in equal shares |
| allocation based on observed loss | `loss_ranked` | in proportion to the observed loss (posterior mean) |
| statistical uncertainty policy | `neyman` | in proportion to the posterior SD |
| CAP-Prune | `cap` | in proportion to SD × (0.25 + 4 P(violation)(1 − P(violation))) |

**One decision rule and one minimum coverage for all four** (`sequential_test`, rule `per_domain`, unchanged):
* **Paired outcomes** (lost, agree, gained) per category, with a Dirichlet(0.5, 4, 0.5) posterior and 4,000
  Monte-Carlo draws.
* **Violation:** a category's loss exceeds 3 points. The limit is constant, and the imbalance clause is switched off.
* **Rounds:** a first round of 30 questions per category (the minimum coverage), then rounds of 300.
* **Accept** when every category has P(violation) ≤ 0.20. **Reject** when some category has P(violation) ≥ 0.90 after at
  least 60 of its questions. **Undecided** when the budget is spent.

**The settings are `base.yaml`'s.** The thresholds 0.20 and 0.90 were marked "(TUNE)" there and were never tuned for
this replay.

### B4. Budgets and replay seeds

* **Budgets:** 1,000, 2,000 and 3,000 questions per checkpoint (`step_budget`).
* **Replay seeds:** 200, numbered r = 0…199.
* **Question order:** for seed r, each category's order is `sequential_test`'s own, drawn from (r, the checkpoint's
  index). The same order serves every policy and budget, so policies are compared on identical question sequences.
* **Resuming:** one shard per checkpoint; a shard already written under the same rule hash is kept.

### B5. Reported per policy and budget

All on the 395 checkpoints, by study, and by model:
* **questions used** (mean per checkpoint);
* **outcomes:** the shares accepted, rejected and undecided;
* **false accepts:** HARMFUL checkpoints accepted (count, and rate among HARMFUL);
* **false rejects:** SAFE checkpoints rejected (rate among SAFE);
* **descriptive extras:** the acceptance rates among SAFE and BORDERLINE checkpoints.

**Intervals** are the 2.5–97.5 % percentiles, over the 200 replay seeds, of each per-seed statistic. They cover the
question order only: the checkpoints are a fixed set, and many come from the same runs. No pass/fail verdict.

## Finish

* **Reports:**
  * `docs/fourway_report.md` (Part A) and `docs/budget_replay_report.md` (Part B).
  * Each is marked EXPLORATORY, states that Qwen3-1.7B is the development model with inspected held-out data, and
    ends with two or three plain sentences on what the result says about the proposal's question.
* **Then:**
  1. the results index via the tool;
  2. the full test suite;
  3. a push, and a PR against main left unmerged;
  4. a backup zip with its SHA-256 checksum, copied to `E:\cap-prune-backups\` and OneDrive `CAP-Prune-backups\`,
     verified after copying, with `sealed/` folders zipped unopened.

## Stop conditions (stop and report)

* controller-check fails (it passed);
* a run fails beyond the supervisor's restart budget;
* the controller stays unavailable;
* a stored outcome file differs from its recorded SHA-256, or its counts or certificate differ from the recorded ones;
* anything would require opening a `sealed/` folder or changing a recorded result;
* the budget rule (A6) would drop more than D and the bench.

## Decisions made without the user (10-minute rule; none touches sealed data or recorded results)

1. **Part B uses `search/testing.py`'s four policies,** which match the proposal's four strategies under one decision
   rule and one minimum coverage. The newer exact-bound evaluator (`adaptive/`, the live gate's) has three policies
   (`round_robin`, `widest_interval`, `threshold_aware`) and no observed-loss policy. So Part B's "CAP-Prune" is the
   Bayesian `cap` allocation, not the live gate's exact-bound threshold-aware gate that Part A uses.
2. **Part B's decision settings are `base.yaml`'s,** with the limit held at a constant 3 points and the imbalance
   clause off.
3. **"Met the 3-point certificate"** is each checkpoint's own test on all its stored items, recomputed and checked
   against the recorded one. It is not the run's fixed-sequence claim.
4. **Which checkpoints count:** Study 2's 144 0-shot levels, and all 251 of paper A's scored checkpoints, including
   those after a first failure.
5. **Part A includes the extra arm D,** run last, because the estimate is within budget.
6. **The controller runs on a separate pinned Ollama server on port 11435.** Stopping the user's server was refused.
   The context is set to the pilot's 32,768 tokens, and Vulkan is off so the server can only use card 1.
7. **Card assignment:** workers on card 0, which does not drive the display; the controller on card 1. Both cards
   count toward the GPU hours.
8. **Comparison intervals:** a per-seed item bootstrap plus a t interval over seeds, as in A7.
9. **live-bench runs once per seed,** to avoid the arm-keyed mix-up described in A8.
10. **The held-out loss uses all 8,428 final-split items,** as `live-report` does. The gap diagnostic's five
    exemplar duplicates are not excluded.
