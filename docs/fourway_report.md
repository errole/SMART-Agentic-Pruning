# LLM guidance against adaptive testing: four-way report (2026-12-07)

**Status: EXPLORATORY. Description only; no pass/fail verdict.**
* **Plan:** [`proposal_compare_plan.md`](proposal_compare_plan.md), Part A. It was committed and pushed (`ab535b4`)
  before any run. Every run used that commit on a clean tree. Nothing in the plan was changed.
* **Qwen3-1.7B is the project's development model, and its held-out data has been inspected before,** in the
  live-gate pilots and the gap diagnostic. The held-out numbers below (MMLU final split, FreebaseQA eval, WikiText-2
  test) are therefore not an untouched test.
* **One model, three seeds.** Every interval over seeds has 2 degrees of freedom.
* **Addendum (2026-12-07):** a follow-up at matched sparsity is at the end of this report. It changes no number above.
* **Addendum (2026-12-08):** a follow-up with the base paper's controller (Gemini) follows it. It changes no number
  above.

**Question.** The proposal promised to "separately measure the contributions of adaptive testing and LLM-guided
pruning", under matched testing and controller/search budgets. With the same pruning mode, the same 10 proposals per
run and the same testing settings, what does each change on its own do to held-out capability loss and to how far a
run prunes?

**Sources.** Paths are relative to `~/cap-prune-runs/proposal-compare/partA/`:

| key | file |
|---|---|
| ⟨runs⟩ | `<method>__t20__s<seed>/journal.jsonl` (every attempt), `final/summary.json`, `final/mmlu.json` (held-out per item) |
| ⟨dense⟩ | `dense/final/` |
| ⟨analysis⟩ | `analysis.json` (rendered as `analysis.md`), written by `capprune proposal-compare partA` at `ab535b4` on a clean tree |
| ⟨bench⟩ | `_live/bench-<session>.json`, one session per seed |
| ⟨driver⟩ | `driver.log`, `supervise.out`, `bench.out` |
| ⟨server⟩ | `../ollama/serve.log` (the controller server) |

## 1. Setup

| arm | method | controller | acceptance rule |
|---|---|---|---|
| A | `llm_ppl` | local LLM | perplexity rollback: undo a step that raises C4 perplexity by more than 15 % (the base paper's rule) |
| B | `llm_cap` | local LLM | CAP capability gate, threshold-aware allocation |
| E | `greedy_ppl` | heuristic | perplexity rollback |
| C | `greedy_cap` | heuristic | CAP capability gate, threshold-aware allocation |
| D | `llm_cap_rr` | local LLM | CAP capability gate, round-robin allocation (the extra arm, in no comparison) |

**Identical across arms** (plan A2):
* **Model and pruning:** Qwen3-1.7B, bf16, structured Wanda on MLP channels in multiples of 64, 28 units `L0.mlp`…`L27.mlp`.
* **Each proposal** adds 0.01–0.10 to the sparsity of each unit it names.
* **10 proposals per run,** target 20 % of the eligible (MLP) weights, seeds 0, 1, 2.
* **The capability gate:** at most 3 points of loss per MMLU category on the pruning-time probe pool, up to 5,614
  questions per proposal, α 0.05 per side.
* **The audit after each run:** MMLU final split (8,428 items, 5-shot), FreebaseQA eval and WikiText-2 test.

**Controller:**
* **Model:** Ollama `qwen2.5:7b-instruct` (Q4_K_M), the pilot's model, served on its own pinned server on card 1.
  * Settings for every LLM arm: temperature 0.5, history window 1, and the run seed sent with each request.
  * Ollama is 0.40.19; the pilot ran 0.40.16.
* **Worker:** every pruning run ran on card 0, one at a time.

**Pairing.** Runs with the same seed share calibration windows and gate question orders. The heuristic arms show it:
`greedy_ppl` and `greedy_cap` made the same proposals, with the same perplexity changes, up to the gate's first
rejection.

## 2. Results

**Main table: arm means over the three seeds, with the range in brackets** ⟨analysis⟩. "Largest loss" is the largest
held-out MMLU category loss against dense, in accuracy points.

| arm | MLP sparsity % | largest loss | MMLU loss | FreebaseQA EM (dense 0.209) | WikiText-2 (dense 16.72) | MMLU questions used | GPU min per run | accept / reject (3 runs) | stop reason |
|---|---|---|---|---|---|---|---|---|---|
| A: LLM + perplexity | 3.25 [2.94–3.61] | 5.11 [4.29–6.22] | 3.18 [2.44–3.73] | 0.167 [0.159–0.174] | 23.52 [21.58–26.04] | 0 | 5.7 [5.7–5.8] | 26 / 4 | `max_iterations` |
| B: LLM + CAP gate | 1.22 [0.86–1.56] | 2.14 [1.59–3.16] | 1.24 [0.77–1.91] | 0.201 [0.200–0.202] | 16.89 [16.87–16.93] | 33,407 [26,069–37,426] | 9.9 [8.7–11.1] | 19 / 11 | `max_iterations` |
| E: heuristic + perplexity | 20.21 [20.09–20.28] | 34.84 [34.49–35.30] | 27.72 [26.02–29.00] | 0.098 [0.090–0.106] | 21.57 [20.66–22.21] | 0 | 5.7 [5.6–6.0] | 27 / 0 | `target_reached` |
| C: heuristic + CAP gate | 3.84 [3.35–4.46] | 5.18 [4.81–5.55] | 2.41 [1.97–2.82] | 0.192 [0.188–0.199] | 16.99 [16.97–17.00] | 28,191 [25,725–29,927] | 9.0 [8.7–9.2] | 13 / 17 | `max_iterations` |
| D: LLM + CAP gate, round-robin (extra) | 1.46 [0.93–2.23] | 2.04 [0.64–3.49] | 1.17 [0.53–1.53] | 0.204 [0.202–0.206] | 16.90 [16.79–17.07] | 33,012 [21,700–41,552] | 9.7 [8.3–10.8] | 25 / 5 | `max_iterations` |

* **Only the heuristic controller under the perplexity rule reached 20 %.** It stopped early (`target_reached`) after
  9 proposals, with 26–29 points lost on held-out MMLU overall and 34–35 in its worst category.
* **Every other run spent all 10 proposals** (`max_iterations`) and ended at 0.9–4.5 % sparsity.
* **No run stopped on the controller's own initiative** (`agent_stop`), and no attempt was inconclusive.

<details><summary>Per run, and per category</summary>

| arm | seed | MLP sparsity | largest loss (category) | MMLU loss | FreebaseQA | WikiText-2 | GPU s | wall s | MMLU questions | perplexity evaluations | accept / reject / inconcl. | stop reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llm_ppl` | 0 | 2.94 % | +4.29 (Other) | +2.44 | 0.1737 | 21.58 | 348 | 358 | 0 | 10 | 9 / 1 / 0 | `max_iterations` |
| `llm_ppl` | 1 | 3.61 % | +6.22 (Other) | +3.73 | 0.1592 | 26.04 | 343 | 355 | 0 | 10 | 9 / 1 / 0 | `max_iterations` |
| `llm_ppl` | 2 | 3.20 % | +4.83 (Other) | +3.36 | 0.1692 | 22.93 | 342 | 353 | 0 | 10 | 8 / 2 / 0 | `max_iterations` |
| `llm_cap` | 0 | 0.86 % | +1.59 (STEM) | +0.77 | 0.2005 | 16.93 | 664 | 676 | 37,426 | 10 | 6 / 4 / 0 | `max_iterations` |
| `llm_cap` | 1 | 1.56 % | +3.16 (Other) | +1.91 | 0.2020 | 16.88 | 521 | 530 | 26,069 | 10 | 5 / 5 / 0 | `max_iterations` |
| `llm_cap` | 2 | 1.23 % | +1.66 (Other) | +1.04 | 0.2010 | 16.87 | 606 | 614 | 36,725 | 10 | 8 / 2 / 0 | `max_iterations` |
| `greedy_ppl` | 0 | 20.09 % | +34.49 (Social Sciences) | +26.02 | 0.1064 | 21.83 | 361 | 361 | 0 | 9 | 9 / 0 / 0 | `target_reached` |
| `greedy_ppl` | 1 | 20.28 % | +35.30 (Social Sciences) | +29.00 | 0.0901 | 22.21 | 336 | 336 | 0 | 9 | 9 / 0 / 0 | `target_reached` |
| `greedy_ppl` | 2 | 20.28 % | +34.75 (Other) | +28.14 | 0.0961 | 20.66 | 334 | 334 | 0 | 9 | 9 / 0 / 0 | `target_reached` |
| `greedy_cap` | 0 | 3.72 % | +5.18 (STEM) | +2.82 | 0.1894 | 16.99 | 551 | 551 | 29,927 | 10 | 4 / 6 / 0 | `max_iterations` |
| `greedy_cap` | 1 | 3.35 % | +5.55 (STEM) | +1.97 | 0.1994 | 17.00 | 523 | 523 | 25,725 | 10 | 3 / 7 / 0 | `max_iterations` |
| `greedy_cap` | 2 | 4.46 % | +4.81 (STEM) | +2.44 | 0.1877 | 16.97 | 547 | 547 | 28,922 | 10 | 6 / 4 / 0 | `max_iterations` |
| `llm_cap_rr` | 0 | 1.23 % | +1.98 (Other) | +1.46 | 0.2017 | 16.84 | 648 | 659 | 41,552 | 10 | 9 / 1 / 0 | `max_iterations` |
| `llm_cap_rr` | 1 | 2.23 % | +0.64 (Other) | +0.53 | 0.2030 | 17.07 | 499 | 511 | 21,700 | 10 | 9 / 1 / 0 | `max_iterations` |
| `llm_cap_rr` | 2 | 0.93 % | +3.49 (STEM) | +1.53 | 0.2062 | 16.79 | 599 | 608 | 35,783 | 10 | 7 / 3 / 0 | `max_iterations` |

Held-out loss per category (points, dense minus pruned):

| arm | seed | Humanities | Other | STEM | Social Sciences |
|---|---|---|---|---|---|
| `llm_ppl` | 0 | +1.27 | +4.29 | +2.22 | +2.60 |
| `llm_ppl` | 1 | +2.58 | +6.22 | +4.33 | +2.33 |
| `llm_ppl` | 2 | +2.83 | +4.83 | +2.91 | +3.14 |
| `llm_cap` | 0 | +0.14 | +1.18 | +1.59 | +0.49 |
| `llm_cap` | 1 | +1.42 | +3.16 | +2.91 | +0.38 |
| `llm_cap` | 2 | +0.57 | +1.66 | +1.37 | +0.81 |
| `greedy_ppl` | 0 | +19.48 | +28.04 | +25.53 | +34.49 |
| `greedy_ppl` | 1 | +21.21 | +34.21 | +29.33 | +35.30 |
| `greedy_ppl` | 2 | +19.72 | +34.75 | +27.96 | +34.54 |
| `greedy_cap` | 0 | +2.05 | +2.25 | +5.18 | +2.17 |
| `greedy_cap` | 1 | +0.67 | +1.82 | +5.55 | +0.43 |
| `greedy_cap` | 2 | +1.27 | +2.63 | +4.81 | +1.62 |
| `llm_cap_rr` | 0 | +0.96 | +1.98 | +1.90 | +1.25 |
| `llm_cap_rr` | 1 | +0.60 | +0.64 | +0.48 | +0.38 |
| `llm_cap_rr` | 2 | +1.06 | +1.02 | +3.49 | +0.76 |

</details>

## 3. The four planned comparisons

Each difference is the first arm minus the second, paired by seed. Per seed, the bracket is a 95 % paired,
category-stratified item bootstrap (2,000 resamples). Over seeds, it is a 95 % t interval with 2 degrees of freedom.
Negative means the first arm lost less, or pruned less.

| comparison | seed 0 | seed 1 | seed 2 | mean [t 95 %] |
|---|---|---|---|---|
| gate effect, LLM: `llm_cap` − `llm_ppl`, **largest loss** | -2.70 [-4.30, -0.86] | -3.06 [-4.72, -1.00] | -3.16 [-4.61, -1.50] | **-2.97** [-3.57, -2.38] |
| gate effect, LLM: `llm_cap` − `llm_ppl`, **sparsity** (points) | -2.08 | -2.05 | -1.97 | **-2.03** [-2.17, -1.89] |
| gate effect, heuristic: `greedy_cap` − `greedy_ppl`, **largest loss** | -29.31 [-32.54, -26.09] | -29.75 [-33.14, -27.45] | -29.94 [-33.56, -27.81] | **-29.67** [-30.47, -28.86] |
| gate effect, heuristic: `greedy_cap` − `greedy_ppl`, **sparsity** (points) | -16.37 | -16.93 | -15.81 | **-16.37** [-17.76, -14.98] |
| controller effect, perplexity rule: `llm_ppl` − `greedy_ppl`, **largest loss** | -30.20 [-33.23, -27.06] | -29.08 [-32.42, -26.81] | -29.92 [-33.25, -28.10] | **-29.73** [-31.18, -28.29] |
| controller effect, perplexity rule: `llm_ppl` − `greedy_ppl`, **sparsity** (points) | -17.15 | -16.67 | -17.08 | **-16.96** [-17.61, -16.32] |
| controller effect, CAP gate: `llm_cap` − `greedy_cap`, **largest loss** | -3.59 [-5.23, -1.61] | -2.39 [-3.91, -0.19] | -3.15 [-4.58, -1.17] | **-3.04** [-4.56, -1.53] |
| controller effect, CAP gate: `llm_cap` − `greedy_cap`, **sparsity** (points) | -2.86 | -1.79 | -3.24 | **-2.63** [-4.50, -0.76] |

* **Gate effect, heuristic controller.** The perplexity rule never stopped the heuristic. Its largest rise in perplexity
  from one step was 12.5 %, under the 15 % limit, so it pruned to 20 % and lost 34–35 points in a category. The gate
  rejected 4–7 of its 10 proposals and stopped it at 3.4–4.5 % sparsity, 30 points less loss.
* **Gate effect, LLM controller.** The gate cut the largest loss by 3.0 points [2.4, 3.6] and sparsity by 2.0 points.
  The perplexity rule did roll back 1–2 LLM steps per run, each raising perplexity by 16–31 %. It accepted steps that
  cost up to 8.8 % perplexity each.
* **Controller effect, perplexity rule.** The LLM arm lost 29.7 points less than the heuristic, but pruned 17 points
  less: it reached 2.9–3.6 %.
* **Controller effect, capability gate.** The LLM arm lost 3.0 points less [1.5, 4.6], and pruned 2.6 points less
  [0.8, 4.5].
* **In every comparison the arm with the smaller loss is also the arm that pruned less.** So none of the four
  differences separates less damage per unit of sparsity from simply pruning less. The plan fixed no adjustment for
  this, and none is made.
* **Outside the planned comparisons.** The two arms that ended at similar sparsity sit on the diagonal of the 2 × 2:
  * A (LLM + perplexity) reached 2.9–3.6 % with a largest loss of 4.3–6.2 points;
  * C (heuristic + gate) reached 3.4–4.5 % with 4.8–5.6 points.

  This is noted, not tested.

## 4. How the two controllers moved ⟨runs⟩

**The heuristic**
* Its first step is about 1 % of eligible weights. It grows the step ×1.25 after an accept with a perplexity change under 2 %,
  halves it after a rollback, and caps it at 3 %.
* It spreads each step as +0.05 over 6–17 units, mostly the middle layers L9–L23.
* Under the perplexity rule every step was accepted, and it reached 20 % in 9 steps.
* Under the gate, rejections shrank its steps to 2–5 units, and 13 of its 30 proposals were accepted.

**The LLM**
* In the 2 × 2 it named one or two units per proposal (once three, once five), with increments of 0.01–0.10.
  * Mostly `L0.mlp` and `L1.mlp`.
  * Otherwise the next early layers L2–L7, and once L17 and L18.
* **Under the perplexity rule** it put 37–43 % of L0's and L1's channels into the mask. 22 of its 30 feedback messages
  said "Too conservative - Minimal sparsity gain; you can prune more aggressively", and it still took the same small
  steps. Its worst category was Other in all three runs.
* **Under the gate,** it shrank its increments to 0.01–0.03 after most rejections, and it ended at 0.9–1.6 %.
* **Its step size caps its progress.** Two units at the maximum 0.10 add 0.71 % of eligible weights, so 10 such
  proposals reach at most 7.1 %. At the increments it chose, reaching 20 % within 10 proposals was out of reach under
  either rule.
* **Validity:** every reply of the LLM arms was valid, with no fallbacks, unknown units or clamped increments. The
  controller took 8–12 s per run in all, about 1 s per proposal.

## 5. Testing cost and GPU time ⟨analysis⟩ ⟨driver⟩

* **MMLU questions:**
  * the gate arms scored 25,725–37,426 probe questions per run: B 33,407 on average (3,341 per proposal), and
    C 28,191 (2,819 per proposal);
  * the perplexity arms scored none.
* **Perplexity evaluations:** every arm computed one C4 perplexity evaluation (32 × 2,048 tokens) per proposal, 9 or
  10 per run.
  * Only the perplexity arms decided on it.
  * The heuristic also uses it to size its next step.
  * The LLM sees it in its feedback.
* **GPU time per run** (wall time minus controller wait), with the final audit: 5.6–6.0 min for the perplexity arms,
  8.7–11.1 min for the gate arms.
* **GPU hours: 3.85 of the 16-hour budget.**
  * Card 0: 2.11 h of runs (dense included) and 0.44 h of benchmarks, 2.55 h in all.
  * Card 1: 1.30 h, the wall time of the nine LLM runs, counted in full.
  * Counted instead for the whole time my controller server was up during the runs (18:47–21:09, 2.4 h), the total
    would be 4.9 h.
  * The plan estimated 5.8 h (central) and 7.9 h (upper). The driver took 2 h 36 min end to end.

## 6. The extra arm D: round-robin allocation under the gate ⟨runs⟩

D is in no comparison. It is reported on its own, next to B, which has the same controller and gate but
threshold-aware allocation. Values are means over seeds, with the range in brackets.

| arm | MLP sparsity % | largest loss | MMLU questions | accept / reject | questions per accept | questions per reject |
|---|---|---|---|---|---|---|
| B: threshold-aware | 1.22 [0.86–1.56] | 2.14 [1.59–3.16] | 33,407 | 19 / 11 | 3,808 | 2,534 |
| D: round-robin | 1.46 [0.93–2.23] | 2.04 [0.64–3.49] | 33,012 | 25 / 5 | 3,054 | 4,537 |

* **Only in seed 0 did B and D see the same trial.** There the LLM made the same first two proposals in both arms. The
  second, `L1 +0.05, L0 +0.05`, was rejected by both:
  * threshold-aware allocation needed 3,103 questions;
  * round-robin needed 4,861.

  In the pilot, the one rejected trial the two arms shared cost 3,061 against 4,861.
* **After that, and from the first proposal in seeds 1 and 2, the proposals differed,** so the totals mix allocation
  with different proposals. For example, in D's seed 1 the LLM kept to L17 and L18, and those steps were accepted
  cheaply (1,300–2,600 questions each).
* **Validity:** every one of D's 30 replies was valid, with 9–11 s of controller time per run.

## 7. Speed and memory ⟨bench⟩

* **How it was measured.** `live-bench` ran unchanged, once per seed (plan A8), on card 0 after all runs. The
  controller model was unloaded first, and the server reported no model loaded.
  * Settings: prompt 512 tokens, 128 generated tokens, batch 1, 5 warm-ups and 20 interleaved rounds.
  * bf16 with SDPA attention, torch 2.11.0+cu128, on an RTX PRO 6000 Blackwell Max-Q.
* **Each session** holds dense and that seed's five final checkpoints, with the pruned channels physically removed.
  Ratios are pruned over dense, with the tool's bootstrap 95 % interval and verdict.
* **The seed 0 session is marked noisy:** its dense decode spread (IQR) was 10.5 % of the median, over the plan's
  10 % mark.

| session | seed | dense prefill ms | dense decode ms/token | dense decode IQR / median | dense peak GiB |
|---|---|---|---|---|---|
| `bench-20261207-211821` | 0 | 30.4 | 25.87 | 10.5 % (noisy) | 3.41 |
| `bench-20261207-212730` | 1 | 32.4 | 26.10 | 6.4 % | 3.41 |
| `bench-20261207-213551` | 2 | 29.0 | 23.56 | 2.1 % | 3.41 |

| arm | seed | parameters removed | prefill ratio [95 %] | prefill verdict | decode ratio [95 %] | decode verdict | peak GiB |
|---|---|---|---|---|---|---|---|
| A `llm_ppl` | 0 | 1.84 % | 0.985 [0.975, 1.082] | inconclusive | 1.013 [0.939, 1.036] | inconclusive | 3.35 |
| A `llm_ppl` | 1 | 2.27 % | 0.929 [0.855, 1.091] | inconclusive | 0.995 [0.971, 1.074] | inconclusive | 3.34 |
| A `llm_ppl` | 2 | 2.00 % | 0.997 [0.959, 1.038] | inconclusive | 1.004 [0.992, 1.012] | inconclusive | 3.34 |
| B `llm_cap` | 0 | 0.53 % | 0.987 [0.954, 1.015] | inconclusive | 0.969 [0.938, 1.051] | inconclusive | 3.39 |
| B `llm_cap` | 1 | 0.97 % | 0.925 [0.885, 0.996] | faster | 1.014 [0.948, 1.054] | inconclusive | 3.38 |
| B `llm_cap` | 2 | 0.76 % | 1.003 [0.974, 1.019] | inconclusive | 0.997 [0.985, 1.006] | inconclusive | 3.38 |
| E `greedy_ppl` | 0 | 14.08 % | 0.958 [0.934, 1.011] | inconclusive | 0.979 [0.960, 1.004] | inconclusive | 3.01 |
| E `greedy_ppl` | 1 | 14.23 % | 0.956 [0.934, 1.044] | inconclusive | 0.988 [0.974, 1.017] | inconclusive | 3.01 |
| E `greedy_ppl` | 2 | 14.23 % | 0.992 [0.979, 1.025] | inconclusive | 0.998 [0.987, 1.005] | inconclusive | 3.01 |
| C `greedy_cap` | 0 | 2.34 % | 0.973 [0.951, 1.042] | inconclusive | 0.997 [0.913, 1.033] | inconclusive | 3.33 |
| C `greedy_cap` | 1 | 2.10 % | 0.982 [0.864, 1.050] | inconclusive | 1.007 [0.978, 1.056] | inconclusive | 3.34 |
| C `greedy_cap` | 2 | 2.82 % | 0.985 [0.964, 1.000] | faster | 0.984 [0.974, 0.994] | faster | 3.32 |
| D `llm_cap_rr` | 0 | 0.76 % | 1.011 [0.964, 1.046] | inconclusive | 0.974 [0.957, 1.045] | inconclusive | 3.38 |
| D `llm_cap_rr` | 1 | 1.39 % | 0.996 [0.911, 1.084] | inconclusive | 0.998 [0.939, 1.068] | inconclusive | 3.36 |
| D `llm_cap_rr` | 2 | 0.57 % | 1.003 [0.989, 1.065] | inconclusive | 0.992 [0.981, 1.007] | inconclusive | 3.39 |

* **No arm was consistently faster.** Of the 30 ratios (15 checkpoints, prefill and decode), 27 are inconclusive and
  3 read "faster":
  * B's prefill in seed 1: 0.925 [0.885, 0.996];
  * C's prefill and decode in seed 2: 0.985 and 0.984, with intervals that end at 1.000 and 0.994.

  None of them repeats in another seed. With 30 intervals, a few at the edge are what chance alone would give.
* **Even E showed no measurable change,** although it removed 14 % of all parameters (20 % of the MLP channels): ratios
  0.956–0.998, all inconclusive.
  * My reading, not tested: at batch 1, decoding this 1.7B model is bound by per-step overhead, not by reading
    weights. At the card's nominal memory bandwidth, reading 3.4 GB of weights takes about 2 ms against the measured
    23.6–26.1 ms per token, so removing weights barely moves the time.
* **Peak memory:** dense 3.41 GiB; E 3.01 GiB (−0.40 GiB, −12 %); the other arms 3.32–3.39 GiB.

## 8. Checks

* **Commit:** every run and the analysis used commit `ab535b4` on a clean tree. Each run recorded its commit and
  dirty flag.
* **No failures:**
  * every run finished in one process attempt, with no restarts and no GPU time lost;
  * the controller server stayed up the whole time. It reloaded the model after idle spells of over 5 minutes
    (audits and heuristic runs), as Ollama does by default, and no request failed.
* **Rollbacks and parents:** every rollback restored the parent mask, and every parent digest matched.
* **Dense reproduced the pilot exactly:** MMLU 0.6039, FreebaseQA 0.2087, WikiText-2 16.717.
* **Heuristic + gate, seed 0, reproduced the pilot's arm C exactly:** 3.72 %, STEM +5.18, 29,927 questions, 4
  accepts and 6 rejects. Same code, same seed, and the heuristic never came near either target.
* **The LLM arms are not comparable with the pilot run for run.** The prompt now states a 20 % target instead of 10 %,
  and the Ollama version changed.

## 9. Deviations from the plan

* **None in the runs or the analysis.** Every run, comparison and benchmark session followed the plan.
* **One detail of A8.** The plan said no other process would be on card 0 during the benchmarks. Samsung Magician, a
  desktop app, holds a graphics context on card 0, as it did before the first run (card 0 showed 157 MiB in use with
  nothing of mine on it). It was not stopped.

## 10. Limits

* **Development model, inspected held-out data, one model, three seeds.** Nothing here is a confirmatory result.
* **The 10-proposal limit binds.** Three of the four 2 × 2 arms stopped at the limit, far short of 20 %. So the matched
  search budget compares where each arm got in 10 proposals, not loss at matched sparsity.
* **The gate's limit holds on the pruning-time pool (0-shot), not on held-out data (5-shot).** Held-out, the largest
  loss exceeded 3 points:
  * in C in all three seeds (STEM, 4.8–5.6);
  * in B in seed 1 (Other, 3.2);
  * in D in seed 2 (STEM, 3.5, at 0.93 % sparsity).

  This is the pool-to-held-out gap the gap diagnostic described.
* **One LLM, one prompt.** A different model or prompt could take larger steps.
* **GPU hours count card 1 in full** for every LLM run, although the controller was busy about 1 s per proposal.

## What this says about the proposal's question

Only the heuristic controller with the perplexity rule reached the 20 % target, and it lost about 35 points in its
worst MMLU category. The capability gate and the LLM controller each kept that loss to 1.6–6.2 points, but only by
stopping at 0.9–4.5 % sparsity, so these runs cannot separate either contribution from simply pruning less. The gate
refused steps because it measured capability loss; the LLM chose small steps on its own, even when its feedback told
it to prune more.

## Addendum (2026-12-07): arms A and B against arm E at matched sparsity

**Status: EXPLORATORY. Description only; no pass/fail verdict.** This section was added after the report above and
changes none of its numbers.
* **Plan:** [`fourway_matched_plan.md`](fourway_matched_plan.md). It was committed and pushed at `f85144d` before
  anything was scored. Nothing in the plan changed.
* **Two code fixes followed, before any scoring:**
  * `02aaabd`: a broken print line in the new command;
  * `d2da7e7`: a sparsity tolerance that the journal's 6-decimal rounding exceeded.

  Selection, scoring and analysis ran at `d2da7e7` on a clean tree.
* **Qwen3-1.7B is the development model, with held-out data inspected before,** as above.

**Question.** At the same sparsity, does the LLM's choice of what to prune lose less than the heuristic's?

**How.** Sources are in `~/cap-prune-runs/proposal-compare/matched/` (⟨matched⟩): `selection.json`, `scores/`,
`analysis.json` and `analysis.md`.
* **The heuristic's counterparts.** Arm E (heuristic + perplexity) passed through the sparsity of arms A and B on its
  way to 20 %, and it accepted every step. Its intermediate checkpoints are the heuristic's own choices at about the
  same sparsity.
* **Rebuilt and scored.** For each seed, E's accepted checkpoint nearest in MLP sparsity to that seed's arm A and arm B
  final checkpoint was rebuilt from E's stored mask, with its SHA-256 and sparsity checked against the run's records.
  It was scored on the same 8,428 held-out MMLU items with the final audit's procedure.
* **Reproduction check.** Rescoring arm A seed 0's final checkpoint with this procedure reproduced its stored audit on
  all 8,428 items, and dense's on its first 512. So Part A's stored audits are used for dense, A and B.
* **Differences** are the LLM arm minus E, paired by seed, with the intervals of §3: an item bootstrap per seed and a
  t interval over seeds.
* **GPU:** 0.44 h on card 0, of the 1-hour budget. That covers the check and nine E checkpoints.

**Main table.** "Largest loss" is the largest held-out category loss against dense, in points.

| comparison | seed | LLM arm: MLP sparsity | LLM arm: largest loss | E checkpoint | E: MLP sparsity | E: largest loss | difference [item bootstrap 95 %] |
|---|---|---|---|---|---|---|---|
| B (LLM + CAP gate) − E | 0 | 0.86 % | +1.59 (STEM) | it 1 | 1.12 % | +1.07 (Other) | +0.51 [−0.66, +1.46] |
| B (LLM + CAP gate) − E | 1 | 1.56 % | +3.16 (Other) | it 1 | 1.12 % | +0.07 (Humanities) | +3.09 [+1.98, +4.44] |
| B (LLM + CAP gate) − E | 2 | 1.23 % | +1.66 (Other) | it 1 | 1.12 % | +1.37 (STEM) | +0.29 [−0.79, +1.63] |
| B (LLM + CAP gate) − E | **mean [t 95 %]** | | | | B sparser by 0.10 points | | **+1.30** [−2.57, +5.17] |
| A (LLM + perplexity) − E | 0 | 2.94 % | +4.29 (Other) | it 2 | 2.42 % | +3.12 (STEM) | +1.17 [−0.85, +2.67] |
| A (LLM + perplexity) − E | 1 | 3.61 % | +6.22 (Other) | it 3 | 4.09 % | +1.90 (STEM) | +4.32 [+2.35, +6.17] |
| A (LLM + perplexity) − E | 2 | 3.20 % | +4.83 (Other) | it 2 | 2.42 % | +5.90 (Social Sciences) | −1.08 [−3.36, +0.65] |
| A (LLM + perplexity) − E | **mean [t 95 %]** | | | | A sparser by 0.27 points | | **+1.47** [−5.26, +8.20] |

* **At about the same sparsity, neither LLM arm lost less than the heuristic.**
  * On average the LLM arms lost more: +1.30 points for B and +1.47 for A.
  * Both t intervals include zero: [−2.57, +5.17] and [−5.26, +8.20].
* **Seed 1 drives the means.**
  * There, both LLM arms lost clearly more: +3.09 and +4.32 points, with item intervals above zero.
  * This holds against E's checkpoints on both sides of the arm's sparsity (table below).
  * In the other four seed comparisons, the difference is within item noise (−1.08 to +1.17).
* **The match is approximate.** E's nearest checkpoint was 0.11–0.78 points of sparsity from the arm.
  * The arm was the sparser one in four of the six cases.
  * In seed 1 of A, E was the sparser one (4.09 % against 3.61 %) and still lost 4.3 points less.
* **The gate filtered B's steps; E's were never gated.** B's steps passed the capability gate on the pruning-time pool,
  and E's never faced it. If anything, that favours B.

<details><summary>Secondary: E's checkpoints on either side of the arm's sparsity (description)</summary>

"Lower" is E's nearest checkpoint at or below the arm's sparsity, or dense when E has none. "Upper" is the nearest
at or above. Differences are the LLM arm minus E, with an item bootstrap 95 % interval.

| comparison | seed | arm sparsity | lower: E sparsity, E largest loss, difference | upper: E sparsity, E largest loss, difference |
|---|---|---|---|---|
| B − E | 0 | 0.86 % | dense, 0.00 %, 0.00: **+1.59** [+0.90, +2.85] | it 1, 1.12 %, +1.07: **+0.51** [−0.69, +1.41] |
| B − E | 1 | 1.56 % | it 1, 1.12 %, +0.07: **+3.09** [+2.00, +4.50] | it 2, 2.42 %, +0.91: **+2.25** [+1.15, +3.70] |
| B − E | 2 | 1.23 % | it 1, 1.12 %, +1.37: **+0.29** [−0.79, +1.61] | it 2, 2.42 %, +5.90: **−4.24** [−6.06, −2.80] |
| A − E | 0 | 2.94 % | it 2, 2.42 %, +3.12: **+1.17** [−0.86, +2.74] | it 3, 4.09 %, +6.03: **−1.74** [−3.96, +0.62] |
| A − E | 1 | 3.61 % | it 2, 2.42 %, +0.91: **+5.31** [+3.43, +6.92] | it 3, 4.09 %, +1.90: **+4.32** [+2.34, +6.06] |
| A − E | 2 | 3.20 % | it 2, 2.42 %, +5.90: **−1.08** [−3.40, +0.64] | it 3, 4.09 %, +6.71: **−1.89** [−4.28, +0.22] |

Over seeds (t 95 %):
* B − E: lower +1.66 [−1.83, +5.14], upper −0.49 [−8.84, +7.86].
* A − E: lower +1.80 [−6.24, +9.85], upper +0.23 [−8.56, +9.02].

Held-out loss per category of the E checkpoints (points):

| E checkpoint | seed | MLP sparsity | Humanities | Other | STEM | Social Sciences |
|---|---|---|---|---|---|---|
| it 1 | 0 | 1.12 % | +0.39 | +1.07 | +1.06 | +0.97 |
| it 2 | 0 | 2.42 % | +2.76 | +2.36 | +3.12 | +2.11 |
| it 3 | 0 | 4.09 % | +3.26 | +3.91 | +6.03 | +3.14 |
| it 1 | 1 | 1.12 % | +0.07 | −0.05 | −0.05 | −0.16 |
| it 2 | 1 | 2.42 % | +0.53 | +0.91 | +0.53 | +0.00 |
| it 3 | 1 | 4.09 % | +0.46 | +1.23 | +1.90 | +0.16 |
| it 1 | 2 | 1.12 % | +0.46 | +0.75 | +1.37 | +0.60 |
| it 2 | 2 | 2.42 % | +4.60 | +4.34 | +5.50 | +5.90 |
| it 3 | 2 | 4.09 % | +4.92 | +4.45 | +6.71 | +5.63 |

</details>

* **The heuristic's own loss varies a lot between seeds.** That spread is as large as the differences measured here,
  and three seeds cannot average it out.

  | E's MLP sparsity | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | 2.42 % | 3.1 | 0.9 | 5.9 |
  | 4.09 % | 6.0 | 1.9 | 6.7 |

  Values are E's largest category loss, in points. Each seed uses different calibration windows, so the heuristic
  picks different units.
* **My reading, not tested:** the LLM concentrated its cuts in L0 and L1 (§4), and its worst category was Other in
  five of its six runs. The heuristic spread each of these steps over 6–9 layers, mostly in the middle (L9–L23).

**Limits.**
* The development model, with inspected held-out data, one model and three seeds.
* The match is approximate: E's checkpoints are 1.1–1.7 points apart in this range.
* The E checkpoints are intermediate states of one heuristic run per seed. They are not separately tuned runs.

**What the addendum says about the proposal's question.** At about the same sparsity, the LLM's choice of what to
prune did not lose less than the heuristic's. On average it lost 1.3–1.5 points more in its worst category, with
intervals that include no difference, and in seed 1 both LLM arms lost clearly more. These runs give no sign that
the LLM chose better: the smaller losses of its arms in §3 are accounted for by pruning less.

## Addendum (2026-12-08): the base paper's controller (Gemini)

**Status: EXPLORATORY.** This section was added after everything above and changes none of its numbers.
* **Plan:** [`fourway_gemini_plan.md`](fourway_gemini_plan.md). It was committed and pushed at `414b169`, with the code
  at `8811c06`, before any run. The two advantage criteria were fixed there.
* **Runs and analysis** used `414b169` on a clean tree. Nothing in the plan changed.
* **Qwen3-1.7B is the development model, with held-out data inspected before,** as above.
* **Branch:** PR #21 had been merged, so this is on `research/fourway-gemini`, from `origin/main`.

**Question.** With the base paper's controller instead of the local 7B model, do the LLM arms prune more, or lose
less at the same sparsity, than the heuristic?

**How.** Sources are in `~/cap-prune-runs/proposal-compare/gemini/` (⟨gemini⟩): the run folders, `cost.json`,
`analysis.json`, `matched/` and `controller-check/`.
* **Controller:** `gemini-3-flash-preview` with `live_gate.yaml`'s settings: temperature 0.5, max tokens 8,192,
  history window 1, and no seed sent, because the endpoint rejects it.
  * Every other setting is Part A's: target 20 %, 10 proposals, the same gate and budgets, the same audit and seeds.
  * Dense is Part A's audit.
* **controller-check:** answered by **`gemini-3-flash-preview`** (the id the server reported).
  * It used 1,986 input, 478 output and 6,444 thinking tokens.
  * The projected cost of all 60 planned calls was $1.31, under the $10 limit.
* **Matched sparsity,** as in the previous addendum: each Gemini final checkpoint against arm E's accepted checkpoint
  nearest in MLP sparsity.
  * Three E checkpoints with identical masks were reused from that addendum; nine were scored.
  * Reproduction check: A-Gemini seed 0's final checkpoint rescored to its stored audit on all 8,428 items, and dense
    on 512 of 512.

**Per run** (as in §2; "largest loss" is the largest held-out category loss against dense, in points):

| arm | seed | MLP sparsity | largest loss (category) | MMLU loss | FreebaseQA (dense 0.209) | WikiText-2 (dense 16.72) | GPU s | wall s | MMLU questions | accept / reject | stop reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-Gemini (perplexity) | 0 | 19.87 % | +26.10 (Social Sciences) | +22.22 | 0.1131 | 21.70 | 326 | 430 | 0 | 6 / 1 | `target_reached` (7 proposals) |
| A-Gemini (perplexity) | 1 | 18.86 % | +27.67 (Social Sciences) | +23.29 | 0.1116 | 21.69 | 326 | 457 | 0 | 7 / 1 | **`agent_stop`** (9th proposal) |
| A-Gemini (perplexity) | 2 | 20.09 % | +27.45 (Social Sciences) | +22.47 | 0.1166 | 20.49 | 310 | 388 | 0 | 5 / 0 | `target_reached` (5 proposals) |
| B-Gemini (CAP gate) | 0 | 8.71 % | +3.86 (STEM) | +1.65 | 0.1507 | 19.66 | 554 | 932 | 27,066 | 5 / 5 | `max_iterations` |
| B-Gemini (CAP gate) | 1 | 3.61 % | +5.71 (STEM) | +2.12 | 0.1957 | 16.82 | 536 | 725 | 27,266 | 6 / 4 | `max_iterations` |
| B-Gemini (CAP gate) | 2 | 4.50 % | +4.39 (STEM) | +1.96 | 0.1899 | 16.88 | 537 | 777 | 30,327 | 6 / 4 | `max_iterations` |

Means over seeds, next to Part A's arms (§2):

| arm | MLP sparsity % | largest loss |
|---|---|---|
| A-Gemini | 19.61 | 27.07 |
| A, local LLM + perplexity | 3.25 | 5.11 |
| E, heuristic + perplexity | 20.21 | 34.84 |
| B-Gemini | 5.61 | 4.65 |
| B, local LLM + CAP gate | 1.22 | 2.14 |
| C, heuristic + CAP gate | 3.84 | 5.18 |

* **Gemini took large steps,** unlike the local model.
  * Under the perplexity rule: 9–26 units per proposal, adding 1.3–6.9 % of the eligible weights per accepted step.
    It reached the target in 5 or 7 proposals in seeds 0 and 2.
  * Under the gate: 3–19 units per proposal, adding 0.1–3.2 % per accepted step. It used all 10 proposals.
* **The early stop in seed 1 of A-Gemini.** Its 9th proposal named a final step and also set `stop_pruning: true`
  ("As the target is reached with this step, I am setting stop_pruning to true"). The loop stops on that flag without
  applying the step, as it did in Part A, so the run ended at 18.86 % instead of about 20 %.
* **The perplexity rule** rolled back one step in seeds 0 and 1 (+15.4 % perplexity each).
* **The gate's held-out loss was above 3 points in all three B-Gemini runs** (3.86, 5.71 and 4.39, STEM), as it was
  for C. This is the pool-to-held-out gap of §10.
* **FreebaseQA:** B-Gemini seed 0 lost 5.8 points (0.151 against 0.209). The gate covers MMLU only.
* **Controller:**
  * all 51 proposals were valid, with no unknown units, clamped increments or heuristic fallbacks;
  * every call was answered by `gemini-3-flash-preview`, and no HTTP error occurred;
  * in B-Gemini, thinking sometimes used up the 8,192-token allowance and cut the JSON short. Seed 0 needed three
    one-time repairs, and two replies (one in seed 0, one in seed 2) failed even after repair and were asked again.
* **Cost:** $0.79 as recorded for 55 requests (input 108,423 tokens, visible output 28,088, thinking 217,135).
  * The 4 requests of the two failed replies are not in the journals and add at most about $0.10.
  * So the total is under $0.90, against a projection of $1.31 and a limit of $10.
* **GPU:** 1.47 h on card 0, of the 3-hour budget: 1.03 h of runs and 0.44 h of matched scoring. No local controller
  card was needed.

**Matched sparsity: Gemini arm minus arm E's nearest checkpoint** (largest loss, points):

| comparison | seed | Gemini: MLP sparsity | Gemini: largest loss | E checkpoint | E: MLP sparsity | E: largest loss | difference [item bootstrap 95 %] |
|---|---|---|---|---|---|---|---|
| B-Gemini − E | 0 | 8.71 % | +3.86 (STEM) | it 5 | 8.74 % | +12.79 (STEM) | −8.93 [−11.21, −6.77] |
| B-Gemini − E | 1 | 3.61 % | +5.71 (STEM) | it 3 | 4.09 % | +1.90 (STEM) | +3.81 [+1.98, +5.39] |
| B-Gemini − E | 2 | 4.50 % | +4.39 (STEM) | it 3 | 4.09 % | +6.71 (STEM) | −2.33 [−4.45, −0.69] |
| B-Gemini − E | **mean [t 95 %]** | | | | B-Gemini less sparse by 0.04 points | | **−2.48** [−18.31, +13.34] |
| A-Gemini − E | 0 | 19.87 % | +26.10 (Social Sciences) | it 9 (E's final) | 20.09 % | +34.49 (Social Sciences) | −8.39 [−10.18, −4.54] |
| A-Gemini − E | 1 | 18.86 % | +27.67 (Social Sciences) | it 8 | 17.67 % | +28.42 (Social Sciences) | −0.76 [−4.13, +0.46] |
| A-Gemini − E | 2 | 20.09 % | +27.45 (Social Sciences) | it 9 (E's final) | 20.28 % | +34.75 (Other) | −7.30 [−10.90, −5.38] |
| A-Gemini − E | **mean [t 95 %]** | | | | A-Gemini sparser by 0.26 points | | **−5.48** [−15.74, +4.77] |

<details><summary>Secondary: E's checkpoints on either side of the Gemini arm's sparsity (description)</summary>

| comparison | seed | Gemini sparsity | lower: E sparsity, E largest loss, difference | upper: E sparsity, E largest loss, difference |
|---|---|---|---|---|
| B-Gemini − E | 0 | 8.71 % | it 4, 6.14 %, +8.30: **−4.44** [−6.29, −2.64] | it 5, 8.74 %, +12.79: **−8.93** [−11.15, −6.76] |
| B-Gemini − E | 1 | 3.61 % | it 2, 2.42 %, +0.91: **+4.80** [+2.62, +6.45] | it 3, 4.09 %, +1.90: **+3.81** [+1.96, +5.39] |
| B-Gemini − E | 2 | 4.50 % | it 3, 4.09 %, +6.71: **−2.33** [−4.28, −0.69] | it 4, 6.14 %, +9.30: **−4.92** [−6.87, −2.96] |
| A-Gemini − E | 0 | 19.87 % | it 8, 18.23 %, +32.16: **−6.06** [−7.74, −2.26] | it 9, 20.09 %, +34.49: **−8.39** [−10.26, −4.46] |
| A-Gemini − E | 1 | 18.86 % | it 8, 17.67 %, +28.42: **−0.76** [−4.12, +0.43] | it 9, 20.28 %, +35.30: **−7.63** [−9.92, −5.85] |
| A-Gemini − E | 2 | 20.09 % | it 8, 17.67 %, +26.26: **+1.19** [−0.65, +3.25] | it 9, 20.28 %, +34.75: **−7.30** [−10.93, −5.36] |

Over seeds (t 95 %):
* B-Gemini − E: lower −0.66 [−12.68, +11.37], upper −3.35 [−19.52, +12.83].
* A-Gemini − E: lower −1.88 [−11.20, +7.45], upper −7.77 [−9.17, −6.38].

</details>

**The advantage criteria, fixed in the plan** (point estimates, per seed):

| criterion | seed 0 | seed 1 | seed 2 | result |
|---|---|---|---|---|
| 1, A-Gemini: lower largest loss than E at matched sparsity | −8.39 | −0.76 | −7.30 | **holds** (3 of 3) |
| 1, B-Gemini: lower largest loss than E at matched sparsity | −8.93 | +3.81 | −2.33 | **holds** (2 of 3) |
| 2, B-Gemini against C: more sparsity at no higher largest loss | 8.71 % vs 3.72 %, 3.86 vs 5.18: met | 3.61 % vs 3.35 %, 5.71 vs 5.55: not met | 4.50 % vs 4.46 %, 4.39 vs 4.81: met | **holds** (2 of 3) |

**Plainly: both criteria hold.** Criterion 1 holds for both Gemini arms, and criterion 2 holds for B-Gemini. What the
criteria do not show:
* **Some of the margins are within item noise.**
  * A-Gemini seed 1 is −0.76, with an item interval that includes zero.
  * Criterion 2's seed 2 rests on 0.04 points more sparsity and 0.42 points less loss.
  * The criteria use point estimates, as fixed, and do not require any interval to exclude zero.
* **Over seeds, both t intervals include no difference:** B-Gemini −2.48 [−18.31, +13.34], A-Gemini −5.48
  [−15.74, +4.77]. The heuristic's own loss varies by seed: at 4.09 %, E lost 1.90 points in seed 1 against 6.71 in
  seed 2, and B-Gemini's one loss to E was against E's mildest seed.
* **A-Gemini's large margins in seeds 0 and 2 are against E's final step.** That step raised E's largest loss by 2.3
  and 8.5 points. Against E's previous checkpoint, 1.6–2.4 points less sparse, the differences are −6.06 and +1.19.
* **Gemini's controller gets no seed,** unlike Part A's local model, so a rerun would not reproduce its proposals.
* **The development model, with inspected held-out data, one model and three seeds.**

**What the addendum says about the proposal's question.** With the base paper's controller, the LLM's choice of what
to prune lost less than the heuristic's at matched sparsity, by point estimate: in all three seeds under the
perplexity rule and in two of three under the gate. Under the gate it also reached more sparsity than the heuristic
at no higher loss in two of three seeds, so both criteria fixed in advance hold. Several margins are within item noise
and the intervals over seeds include no difference, so this is a favourable exploratory signal on the development
model, not a confirmed advantage. The local 7B model of the previous addendum showed no such advantage.
