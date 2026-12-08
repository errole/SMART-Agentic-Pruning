# Part A follow-up, the base paper's controller: plan (2026-12-08)

**Status: EXPLORATORY.** This plan fixes the follow-up, including the two advantage criteria, before any pruning run.
It is committed and pushed first. The result goes into [`fourway_report.md`](fourway_report.md) as a dated section
that changes no existing number.
* **Question.** With the base paper's controller (Gemini) instead of the local 7B model, do the LLM arms of Part A
  prune more, or lose less at the same sparsity, than the heuristic?
* **Qwen3-1.7B is the development model, and its held-out data has been inspected before.** The report says so.
* **Branch.** PR #21 was merged (`789ecbe`) before this follow-up began, so the work is on a new branch,
  `research/fourway-gemini`, from `origin/main`.
* **Code** (commit `8811c06`, before any call):
  * [`configs/fourway_gemini.yaml`](../configs/fourway_gemini.yaml);
  * [`capprune/fourway_gemini.py`](../capprune/fourway_gemini.py) and the `fourway-gemini cost|analyze` command;
  * `fourway_matched`, extended to read arm E from Part A's folder;
  * [`tests/test_fourway_gemini.py`](../tests/test_fourway_gemini.py).

**Hard rules (as before).**
1. No `sealed/` folder is opened.
2. Part A's run folders are only read.
3. New run folders only: `~/cap-prune-runs/proposal-compare/gemini/`.
4. No package is installed, upgraded or removed.
5. Pruning runs one at a time on card 0 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). Everything is
   resumable.
6. **Budgets:** 3 GPU hours, and $10 of Gemini calls.
7. **The key** is read by the controller from `GEMINI_API_KEY`, sent only in the request header, and never printed,
   logged, committed or written to any file. The check's output files were searched for it.
8. **No fallback to another model:**
   * `allow_model_switch: false`, and the only endpoint is Gemini's;
   * `on_unavailable: pause`, so an outage never falls back to the heuristic.

## G1. Controller: the Gemini model and settings of `live_gate.yaml`

* **Model:** `gemini-3-flash-preview`, through Google's OpenAI-compatible endpoint
  (`https://generativelanguage.googleapis.com/v1beta/openai`).
* **Settings** (`base.yaml`'s, inherited by `live_gate.yaml`):
  * temperature 0.5, max tokens 8,192, history window 1;
  * 6 retry rounds with backoff, a 180 s timeout, JSON response format.
* **`send_seed: false`,** as in the pilot, because this endpoint rejects the seed field. So unlike Part A's local
  arms, the controller gets no seed.
* **Checked in code:** the resolved controller block equals `live_gate.yaml`'s. Against Part A, only
  `controller.model` and `controller.endpoints` differ; search, gate, final audit and pruning are identical.
* **Recording.** The adapter now records the model id the server reports (`served_model`) and each call's usage as
  returned, in the run journal. This is metadata only.

**controller-check (2026-12-07 23:59, before this plan).**
* **The prompt:** Part A's own, from arm B (`llm_cap`) seed 0, iteration 2 (20 % target), sent through the
  experiment's adapter.
* **The check alone used `controller.retries=1`,** so that a quota or key error would surface at once.
* **The answer:**
  * the JSON was complete on the first try;
  * 10 known units, each +0.05, inside [0.01, 0.10] and under the 0.875 unit cap;
  * `sanitize` changed nothing.

| | value |
|---|---|
| model requested | `gemini-3-flash-preview` |
| **model id that answered** (server-reported) | **`gemini-3-flash-preview`** |
| input tokens | 1,986 |
| output tokens (visible) | 478 |
| thinking tokens (total − input − output) | 6,444 |
| total | 8,908 |
| cost of the call (at $0.50 / $3.00 per million input / output, thinking billed as output) | $0.0218 |
| **projected cost of all 60 planned calls** (2 arms × 3 seeds × 10 proposals) | **$1.31** |
| upper bound: every call at the full 8,192 output tokens | $1.53 |

* **Thinking uses most of the 8,192-token allowance** (6,922 of it here), so some calls may be cut short and
  repaired with one re-ask. Repairs are counted and reported.
* **Prices** are Google's list prices for `gemini-3-flash-preview`, standard tier: $0.50 per million input tokens and
  $3.00 per million output tokens, including thinking.

## G2. Runs

| arm | method | controller | rule |
|---|---|---|---|
| A-Gemini | `llm_ppl` | Gemini | perplexity rollback (> 15 %) |
| B-Gemini | `llm_cap` | Gemini | CAP capability gate, threshold-aware |

* **The runs:** seeds 0, 1 and 2, in `~/cap-prune-runs/proposal-compare/gemini/<method>__t20__s<seed>/`.
* **Every other setting is Part A's:** target 20 %, 10 proposals, the gate's 5,614-question budget, the final audit,
  and the calibration windows of each seed.
* **Dense is Part A's audit,** not rerun: the same model and data, reproduced exactly in Part A and in its follow-up.
* **Reported per run, as in Part A:**
  * achieved sparsity, the largest held-out category loss, MMLU loss, FreebaseQA, WikiText-2;
  * GPU time, questions used, decisions, early stops and the stop reason;
  * controller validity: valid replies, repairs, unknown units, the served model id;
  * tokens and cost.

## G3. Matched sparsity (as in `fourway_matched_plan.md`)

* **E's checkpoint:** for each seed, arm E's accepted checkpoint (Part A, `greedy_ppl`) nearest in MLP sparsity to
  that seed's A-Gemini and B-Gemini final checkpoints.
  * Ties go to the earlier iteration; dense is not a candidate.
  * The checkpoints just below and just above are a secondary description.
* **Scoring:** E's checkpoints are rebuilt from their stored masks (hash and sparsity checked) and scored on the same
  8,428 held-out MMLU items with the final audit's procedure.
* **Reusing earlier scores.** An E checkpoint already scored in the earlier follow-up, with the same mask hash and the
  same procedure, is reused, not rescored.
* **Reproduction check:** A-Gemini seed 0's final checkpoint is rescored on all 8,428 items, and dense on its first
  512, against their stored audits.
* **Differences:** the Gemini arm minus E, paired by seed.
  * Per seed: an item bootstrap 95 % interval (2,000 resamples).
  * Over seeds: a t interval (2 degrees of freedom).
  * The sparsity of each side is reported.

## G4. Advantage: fixed now

| | criterion | evaluated on |
|---|---|---|
| **1. matched sparsity** | lower largest-category loss than arm E's nearest checkpoint, in at least two of the three seeds | each Gemini arm separately (A-Gemini, B-Gemini) |
| **2. under the gate** | more MLP sparsity than arm C (Part A's `greedy_cap`, same seed), and a largest loss no higher than C's, in at least two of the three seeds | B-Gemini |

* **Point estimates.** "Lower" means strictly lower, so a tie is not lower. "No higher" includes equal. "More
  sparsity" means strictly more.
* **Intervals** are reported next to the criteria, but they do not enter them.
* **The report states plainly** whether criterion 1 holds for each arm, whether criterion 2 holds, and so whether
  either holds.

## G5. Budget, order and stop rules

* **GPU estimate (card 0):**

  | item | estimate |
  |---|---|
  | three A-Gemini runs | about 10 min each (Part A's 6 min, plus about 26 s of controller wait per proposal) |
  | three B-Gemini runs | about 14 min each |
  | matched scoring | up to 0.5 h (6 primary states plus brackets, fewer if reused) |
  | **total** | **about 1.8 h of the 3** |

  If Gemini takes larger steps, the gate arms will meet more rejections and take longer.
* **Drop rule:** the bracket states are dropped first. The six runs and the primary matches are always kept. If the
  six runs alone would pass 3 GPU hours, stop and report.
* **Order:**
  1. the six runs, under `supervise`, seed-major;
  2. `fourway-matched select | score | analyze`;
  3. `fourway-gemini cost | analyze`.
* **Stop and report:**
  * if `GEMINI_API_KEY` is missing;
  * on any quota or authentication error. The driver watches every log for HTTP 429, 401 or 403,
    `RESOURCE_EXHAUSTED`, `PERMISSION_DENIED`, `UNAUTHENTICATED`, or an API-key message, and stops all run processes
    at once;
  * if the controller is unavailable twice, because the supervisor would otherwise wait and retry;
  * if the projected cost passes $10;
  * if a mask hash or sparsity differs from its record.

## Finish

1. A dated section in [`fourway_report.md`](fourway_report.md), changing no existing number.
2. A results registry entry and the index regenerated with the tool, line endings matched first.
3. The full test suite.
4. A push and a PR against main, left unmerged.
5. A backup zip with its SHA-256, copied to `E:\cap-prune-backups\` and OneDrive `CAP-Prune-backups\` and verified.

## Decisions made without the user

1. **New branch:** PR #21 was already merged, so the work is on `research/fourway-gemini` from `origin/main`, as in
   the previous follow-up's instruction for that case.
2. **The check's prompt** is Part A's own (20 % target), not the pilot's (10 %), so the token count represents these
   runs.
3. **The check alone used one retry round,** to surface quota or key errors immediately.
4. **Dense** is Part A's audit, and **identical E scores** are reused.
5. **Criterion 1** is evaluated for each Gemini arm separately, and **criterion 2** for B-Gemini against C. Both use
   point estimates, with ties as above.
6. **Card 0 counts in full,** including the time it waits on Gemini during a run.
