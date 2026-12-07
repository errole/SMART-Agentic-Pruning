# 2:4 generation check on Qwen3-8B: report (2026-12-07)

**EXPLORATORY.** Nothing here is certified, and no speed is measured.
* **The plan,** [`nm_generation_plan.md`](nm_generation_plan.md), was committed and pushed (`f67d505`) before any
  pruned model was scored on DEV.
* **The split,** [`nm_generation_split.json`](nm_generation_split.json), was committed (`312f389`) before any model
  was scored on it.
* **The reading rule** (plan §7) was fixed before scoring and was not changed.
* **Every pruned evaluation** ran at `f67d505` on a clean tree.
* **No number in [`nm_ladder_report.md`](nm_ladder_report.md) is changed.**

**Question.** Order D (deepest block first) kept every MMLU category within 2 points up to the 30 % level but raised
C4 perplexity by 26 %. Does it also hurt answers the model has to write?
* Measured with closed-book FreebaseQA: the model writes a short answer, scored by exact match.
* Items: DEV, 2,000 items of the repository's FreebaseQA eval file. Scorer: the repository's, unchanged. Each pruned
  model is paired with the dense model.

**Sources.** Every number below comes from a run file. Paths are relative to `~/cap-prune-runs/nm-generation/`:

| key | file |
|---|---|
| ⟨analysis⟩ | `analysis/analysis.json` (rendered as `analysis/analysis.md`) |
| ⟨eval⟩ | `evals/<id>/{result.json, fqa.json, mask.json, mmlu5.npz}` |
| ⟨dense⟩ | `dense/card-<uuid>.json`, `_fqa.json`, `_recheck.jsonl`; `dense5/card-<uuid>.json` |
| ⟨split⟩ | `split/split.json` (= the committed split file) |
| ⟨gpu⟩ | `gpu_time.jsonl` |

## Reading: DOES NOT HOLD

| | value |
|---|---|
| **FreebaseQA loss, Order D at the 30 % level** (seeds 0, 1, 2) | **+16.35, +17.35, +17.65 points** ⟨analysis⟩ |
| exact match, dense → pruned | 46.25 % → 29.90 %, 28.90 %, 28.60 % |
| items lost / gained (of 2,000) | 380 / 53, 392 / 45, 402 / 49 |
| one-sided 95 % bounds (description only) | lower ends +13.85, +14.88, +15.14 |
| HOLDS needs | at most 2 points in seed 0 and in two of three seeds: **met in none** |
| **joint reach** (Order D, seed 0: FreebaseQA and every MMLU category within 2 points) | **none.** The first level, 10 % (4.40 % of all parameters zeroed), already loses 7.40 points of FreebaseQA. |

* **What it says.** Order D hurts written answers badly, though MMLU letter choice barely moves.
  * Putting the deepest blocks under 2:4 costs about 16–18 points of FreebaseQA exact match at the 30 % level. That
    is over a third of the dense model's 46.25 %.
  * Even the 10 % level (blocks 33–35 and six of block 32's seven matrices) costs 7.40 points.
  * MMLU 0-shot lost at most 0.67 points at these levels, and 5-shot at most 1.40.
* **The nm-ladder's GO does not carry over to generation.** The perplexity rise flagged in the ladder report was a
  real signal. MMLU 0-shot did not see it.
* **Uniform unstructured Wanda does not have this problem.** At the same zeroed share (12.71 %, the 15 % level) it
  loses −0.10 points of FreebaseQA, and at 16.96 % it loses +0.50.

## The table

FreebaseQA on DEV (2,000 items), paired with dense; calibration seed 0 unless stated ⟨analysis⟩.
* **Loss** is (lost − gained) / 2,000 in points; positive means lost.
* **SE** is the standard error of the paired difference. The **bound** is the one-sided 95 % Clopper–Pearson union
  bound (description only).
* **The MMLU 0-shot column** is the worst category on the 9,927 feasibility items, from the recorded runs: the
  nm-ladder for 2:4, the unstructured feasibility run for Wanda.

| model | zeroed, share of all | FreebaseQA | loss (points) | lost / gained | SE | bound | WikiText-2 ppl (ratio) | C4 ppl (ratio) | MMLU 0-shot worst (recorded) |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 46.25 % | | | | | 9.727 | 16.056 | |
| 2:4 Order D 10 % | 4.40 % | 38.85 % | +7.40 | 219 / 71 | 0.84 | [+5.16, +9.62] | 12.120 (1.246) | 19.478 (1.213) | +0.49 |
| 2:4 Order D 20 % | 8.50 % | 31.15 % | +15.10 | 360 / 58 | 0.96 | [+12.61, +17.55] | 12.589 (1.294) | 19.953 (1.243) | +0.19 |
| 2:4 Order D 30 % | 12.96 % | 29.90 % | **+16.35** | 380 / 53 | 0.97 | [+13.85, +18.80] | 12.891 (1.325) | 20.268 (1.262) | +0.67 |
| 2:4 Order D 30 %, seed 1 | 12.96 % | 28.90 % | **+17.35** | 392 / 45 | 0.97 | [+14.88, +19.76] | 12.972 (1.334) | 20.241 (1.261) | +0.43 |
| 2:4 Order D 30 %, seed 2 | 12.96 % | 28.60 % | **+17.65** | 402 / 49 | 0.99 | [+15.14, +20.11] | 12.938 (1.330) | 20.264 (1.262) | +0.47 |
| 2:4 Order D 40 % | 17.05 % | 29.15 % | +17.10 | 393 / 51 | 0.98 | [+14.59, +19.56] | 13.104 (1.347) | 20.696 (1.289) | +2.87 |
| 2:4 Order S 10 % | 4.25 % | 44.40 % | +1.85 | 81 / 44 | 0.56 | [+0.29, +3.41] | 9.747 (1.002) | 16.518 (1.029) | +1.27 |
| 2:4 Order S 20 % | 8.50 % | 39.45 % | +6.80 | 201 / 65 | 0.80 | [+4.64, +8.93] | 10.252 (1.054) | 17.296 (1.077) | +3.27 |
| 2:4 Order S 30 % | 12.80 % | 37.00 % | +9.25 | 242 / 57 | 0.84 | [+7.03, +11.44] | 10.491 (1.079) | 17.656 (1.100) | not scored |
| uniform Wanda 5 % | 4.23 % | 45.90 % | +0.35 | 16 / 9 | 0.25 | [-0.39, +1.09] | 9.723 (1.000) | 16.055 (1.000) | +0.27 |
| uniform Wanda 10 % | 8.47 % | 46.45 % | -0.20 | 20 / 24 | 0.33 | [-1.17, +0.77] | 9.728 (1.000) | 16.064 (1.000) | +0.50 |
| uniform Wanda 15 % | 12.71 % | 46.35 % | -0.10 | 32 / 34 | 0.41 | [-1.27, +1.07] | 9.736 (1.001) | 16.075 (1.001) | +0.47 |
| uniform Wanda 20 % | 16.96 % | 45.75 % | +0.50 | 53 / 43 | 0.49 | [-0.89, +1.89] | 9.744 (1.002) | 16.145 (1.006) | +0.56 |

**At matched zeroed shares** (FreebaseQA loss, points; the level in brackets):

| zeroed, share of all | uniform Wanda | 2:4 Order S | 2:4 Order D |
|---|---|---|---|
| 4.23–4.40 % | +0.35 (5 %) | +1.85 (10 %) | +7.40 (10 %) |
| 8.47–8.50 % | -0.20 (10 %) | +6.80 (20 %) | +15.10 (20 %) |
| 12.71–12.96 % | -0.10 (15 %) | +9.25 (30 %) | +16.35 (30 %) |

* **Both 2:4 orders hurt FreebaseQA far more than uniform Wanda at the same share.** Order D is the worst, though it
  was the better order on MMLU.
* **The perplexities rank the three as FreebaseQA does:** WikiText-2 up 25–35 % for Order D, 0.2–8 % for Order S, at
  most 0.2 % for Wanda.
* **Order D's FreebaseQA loss flattens above 20 %:** +15.10, +16.35, +17.10. Most of the damage is done by the
  deepest blocks.
* **Order S at the 10 % level** is the only 2:4 model within 2 points on FreebaseQA (+1.85). Its MMLU 0-shot was
  within as well (+1.27).

## 5-shot MMLU, Order D at the 30 % level

On the 9,927 feasibility items, paired with one dense 5-shot pass on card 0 ⟨eval⟩ `mmlu5`, ⟨dense⟩ `dense5`. Each
cell gives the loss in points (items lost / gained), then the bound.

| | STEM | Humanities | Social Sciences | Other |
|---|---|---|---|---|
| dense 5-shot accuracy | 66.53 % | 66.00 % | 81.10 % | 72.50 % |
| seed 0: loss (lost / gained) [bound] | +1.20 (90/54) [+0.08, +2.32] | +1.00 (74/44) [-0.02, +2.02] | -0.24 (9/12) [-1.34, +0.86] | +0.60 (51/35) [-0.39, +1.59] |
| seed 1: loss (lost / gained) [bound] | +1.03 (90/59) [-0.11, +2.17] | +1.20 (81/45) [+0.15, +2.25] | -0.32 (10/14) [-1.48, +0.85] | +0.60 (50/34) [-0.38, +1.58] |
| seed 2: loss (lost / gained) [bound] | +1.40 (99/57) [+0.24, +2.56] | +1.13 (79/45) [+0.09, +2.18] | -0.32 (10/14) [-1.48, +0.85] | +0.52 (51/37) [-0.48, +1.52] |

* **5-shot MMLU stays within 2 points too** (worst +1.20, +1.20, +1.40), though it loses about twice as much as 0-shot
  (+0.67, +0.43, +0.47).
* **About the exemplars** (plan §5): 3,456 of the items (MMLU-CF subjects) get no exemplar, and 185 have exemplars
  cut to fit 2,048 tokens.

## What the lost answers are

**Descriptive, added after the results; not part of the reading.** For each model, against the dense answers on its
card ⟨eval⟩ `fqa.json`, ⟨dense⟩ `_fqa.json`:

| model | answers that changed | lost | of which the answer still contains a gold answer | mean words, pruned (dense 1.91) |
|---|---|---|---|---|
| 2:4 Order D 10 % | 1073 | 219 | 8 | 1.93 |
| 2:4 Order D 20 % | 1316 | 360 | 9 | 1.97 |
| 2:4 Order D 30 % | 1386 | 380 | 17 | 1.94 |
| 2:4 Order D 30 %, seed 1 | 1400 | 392 | 14 | 1.96 |
| 2:4 Order D 30 %, seed 2 | 1391 | 402 | 11 | 1.96 |
| 2:4 Order D 40 % | 1411 | 393 | 8 | 1.92 |
| 2:4 Order S 10 % | 525 | 81 | 7 | 1.90 |
| 2:4 Order S 20 % | 907 | 201 | 9 | 1.89 |
| 2:4 Order S 30 % | 991 | 242 | 9 | 1.93 |
| uniform Wanda 5 % | 107 | 16 | 1 | 1.91 |
| uniform Wanda 10 % | 195 | 20 | 0 | 1.91 |
| uniform Wanda 15 % | 308 | 32 | 3 | 1.92 |
| uniform Wanda 20 % | 456 | 53 | 3 | 1.89 |

* **The losses are wrong answers, not formatting.**
  * Few lost answers still contain the gold answer: 2–5 % for Order D, under 10 % for any model.
  * The answers are as short as the dense model's.
  * Order D writes a different entity: for example "vertigo" for *north by northwest*, "radius" for *ulna*, "joan
    didion" for *erica jong* (`evals/D-s0-L010/fqa.json`).
* **Even Order D 10 % changes over half of all answers** (1,073 of 2,000), against 107 for Wanda 5 % at the same
  share.

## Steps 1 and 2: the items and the scorer

**Step 1, the items** ⟨split⟩.
* **The file:** `fqa_final.jsonl`, the repository's FreebaseQA eval split: 3,996 items, SHA-256 `e0c42fe1…`.
* **Scored before? Yes, all 3,996 items,** in 8 earlier runs, all on Qwen3-1.7B: dense, exact match 20.87 %, and six
  pruned checkpoints (plan §2). None was on Qwen3-8B.
* The repository's FreebaseQA dev file (`fqa_dev.jsonl`, 3,994 items) has never been scored.
* **The split** (seed 20261207):
  * **DEV:** 2,000 items, hash `68bdc9031be7287e4e17fe718a7117614c6d635d6002d5b3a8448dbda1ddf962`.
  * **HELD:** 1,996 items, hash `cdeb97afeb1d6eac84bbae7f9669b1198dbffa6ed333a8e9b61a7a8309892f3a`.
  * HELD was not scored by anything in this run. Each worker loaded the DEV rows only. Both id lists are in the
    committed split file.

**Step 2, the scorer:** `eval/freebaseqa.py`, unchanged ⟨dense⟩.
* **Before the plan,** two dense runs on each card gave identical answers (text and correctness) on all 2,000 items.
  The two cards' answers were identical too. Dense exact match is 46.25 % (925 of 2,000).
* **At the start of the main phase,** each worker scored dense DEV once more in its own process. Again 0 of 2,000
  differed.
* **No batch size changed** in any run.

## Checks, deviations and cost

**Checks** ⟨eval⟩.
* **13 pruned models,** each scored once:
  * 12 masks equal their recorded hashes: the nm-ladder's for 2:4, the Study 2 freeze list's for Wanda.
  * S-s0-L030, which the ladder never made, is exact: every selected unit 2:4, every masked weight zero.
* **Every C4 perplexity equals the recorded value** (nm-ladder or unstructured feasibility) to four decimals.
* **None was regenerated after a restart.** Every answer file matches its recorded SHA-256. Commit `f67d505`, clean
  tree.
* **Before the plan,** two masks were regenerated against their hashes: Wanda 5 % on card 0, Order D 10 % on card 1.

**Deviations from the plan: none.** The run was never interrupted. Two things were added after the results, both
descriptive:
* the lost-answer breakdown above;
* this report's matched-share table.

**The resolution was coarser than the plan expected** (plan §7). The 2:4 models changed the correctness of 6–23 % of
items, not 4–7 %, so their SE is 0.56–0.99 points. Every Order D loss is still more than 6 standard errors above
2 points.

**GPU hours** ⟨gpu⟩, wall time of each card's worker with load included:

| card | UUID | check | main | total |
|---|---|---|---|---|
| 0 | `GPU-fd9a22de…` | 0.11 h | 0.96 h | **1.07 h** |
| 1 | `GPU-b71feb2f…` | 0.10 h | 0.78 h | **0.89 h** |
| both | | 0.21 h | 1.75 h | **1.96 h of 4** |

5-shot ran faster than estimated: 640 s per pass, not about 1,060 s.

## Limits

* **FreebaseQA answers are short:** one line, scored by strict exact match. This measures short factual recall, not
  long-form writing. The size of the effect leaves little doubt about its direction.
* **One calibration seed** for every model except Order D at 30 %. That one has three, and they agree within 1.3
  points.
* **DEV was scored before** on Qwen3-1.7B, only as aggregates in earlier reports, and nothing was chosen on it for
  Qwen3-8B. HELD has the same history (plan §10, decision 1).
* **The joint reach has no level.** The ladder's first FreebaseQA level for Order D, 10 %, already fails, and the
  run did not score below it.
* **No speed is measured.**
