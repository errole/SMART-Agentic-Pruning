# Study 2's certified levels on FreebaseQA: report (2026-12-07)

**EXPLORATORY, post hoc, descriptive.** Nothing here is certified.
* **[`study2_report.md`](study2_report.md) and every Study 2 record are unchanged.** No `sealed/` folder was opened,
  and nothing was written under `~/cap-prune-runs/study2/` or `confirmatory/`.
* **The plan,** [`study2_generation_plan.md`](study2_generation_plan.md), was committed and pushed (`5e3c91a`) before
  any model was scored.
* **The reading rule** (plan §6) was fixed before scoring and was not changed.
* **Every evaluation ran at `5e3c91a` on a clean tree.**
* **Only DEV was scored.** HELD and `fqa_dev.jsonl` were not.

**Question.** Study 2 certified MMLU accuracy only. Do the certified models also keep their factual-QA accuracy?
* **Measured with closed-book FreebaseQA:** the model writes a short answer, scored by exact match.
* **Items:** the nm-generation run's DEV split, 2,000 items. **Scorer:** the repository's, unchanged.
* **Models:** each of Study 2's 12 runs (4 models × 3 calibration seeds), at its certified level and at its first
  failing level. Each pruned model is paired with its own dense model on the same card.

**Sources.** Every number below comes from a run file. Paths are relative to `~/cap-prune-runs/study2-generation/`:

| key | file |
|---|---|
| ⟨analysis⟩ | `analysis/analysis.json` (rendered as `analysis/analysis.md`) |
| ⟨eval⟩ | `<model>/<model>_seed<s>_<level>/{result.json, fqa.json, mask.json}` |
| ⟨dense⟩ | `<model>/dense.json`, `dense_fqa.json` |
| ⟨gpu⟩ | `gpu_time.jsonl` |
| ⟨S2⟩ | [`study2_report.md`](study2_report.md): §1 (levels), §3 (MMLU bounds), S4 (C4), S5 (MMLU lost / gained) |

## Reading: kept in 0 of 12 runs

"Kept" means the FreebaseQA loss at the run's certified level is at most 2 points (point estimate) ⟨analysis⟩.

| model | seed 0 | seed 1 | seed 2 | kept |
|---|---|---|---|---|
| Qwen3-4B | +5.20 (32.5 %) | +5.30 (32.5 %) | +4.70 (30 %) | 0 of 3 |
| Qwen3-8B | +3.05 (32.5 %) | +2.95 (32.5 %) | +2.40 (30 %) | 0 of 3 |
| Qwen3-14B | +4.55 (35 %) | +5.20 (35 %) | +4.45 (35 %) | 0 of 3 |
| Granite-3.3-8B-Instruct | +4.30 (30 %) | +4.25 (30 %) | +2.95 (22.5 %) | 0 of 3 |
| **all** | | | | **0 of 12** |

Each cell is the loss in points of FreebaseQA exact match against dense, with the certified layer-sparsity level.

* **What it says.** At the levels where Study 2 certified MMLU, every run loses more than 2 points of FreebaseQA:
  * the losses range from +2.40 to +5.30 points;
  * Qwen3-4B loses 13–15 % of its dense accuracy (35.00 %), and the others 4–9 % of theirs.
* **Eight runs are clearly over the limit,** and four are close.
  * **Clearly over:** Qwen3-4B, Qwen3-14B and Granite seeds 0 and 1 (+4.25 to +5.30). Each is more than 2.8 SE above
    2 points, with the lower end of its bound above 2.
  * **Close:** the three Qwen3-8B runs (+3.05, +2.95, +2.40) and Granite seed 2 (+2.95). These are 0.6–1.6 SE above
    2 points. The reading counts them as not kept, but on other items some could read the other way.
* **FreebaseQA loses 2.5–5.9 times as much as MMLU** at the same level: Study 2's recorded MMLU net loss over its
  13,100 items is +0.50 to +1.21 points (see "Context"). So the MMLU certificate does not carry over to factual recall
  at these levels.
* **Study 2's own rule would pass none.** Study 2 requires the one-sided 95 % upper bound to be at most 3 points.
  Applied to FreebaseQA this is description only, not the reading. Here the smallest upper bound is +4.18 (Qwen3-8B
  seed 2).
* **One level further,** at the first failing level, every run loses more: +3.05 to +7.05 points.

## The tables

FreebaseQA on DEV (2,000 items), paired with each model's dense run on the same card ⟨analysis⟩ ⟨eval⟩.
* **Loss** is (lost − gained) / 2,000, in points; positive means lost.
* **SE** is the standard error of the paired difference, sqrt((q − d²) / n). The **bound** is the one-sided 95 %
  Clopper–Pearson union bound (description only).
* **Ratios** are perplexity relative to dense:
  * WikiText-2 test, in each model's own tokenization;
  * C4, the freeze's 32 × 2,048 validation tokens. Every C4 value equals the freeze's recorded value, so this column
    is ⟨S2⟩ S4.
* **Zeroed** is the share of all parameters zeroed, as in ⟨S2⟩ §1.

**At the certified level:**

| model | seed | level | zeroed, share of all | FreebaseQA, dense → pruned | loss (points) | lost / gained | SE | bound | WikiText-2 ratio | C4 ratio | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0 | 32.5 % | 29.35 % | 35.00 → 29.80 % | **+5.20** | 160 / 56 | 0.73 | [+3.23, +7.15] | 1.050 | 1.063 | not kept |
| Qwen3-4B | 1 | 32.5 % | 29.35 % | 35.00 → 29.70 % | **+5.30** | 160 / 54 | 0.72 | [+3.34, +7.24] | 1.059 | 1.067 | not kept |
| Qwen3-4B | 2 | 30 % | 27.09 % | 35.00 → 30.30 % | **+4.70** | 144 / 50 | 0.69 | [+2.82, +6.56] | 1.044 | 1.052 | not kept |
| Qwen3-8B | 0 | 32.5 % | 27.56 % | 46.25 → 43.20 % | **+3.05** | 123 / 62 | 0.68 | [+1.18, +4.91] | 1.022 | 1.029 | not kept |
| Qwen3-8B | 1 | 32.5 % | 27.56 % | 46.25 → 43.30 % | **+2.95** | 118 / 59 | 0.66 | [+1.12, +4.77] | 1.022 | 1.028 | not kept |
| Qwen3-8B | 2 | 30 % | 25.43 % | 46.25 → 43.85 % | **+2.40** | 107 / 59 | 0.64 | [+0.62, +4.18] | 1.017 | 1.022 | not kept |
| Qwen3-14B | 0 | 35 % | 31.31 % | 56.60 → 52.05 % | **+4.55** | 161 / 70 | 0.75 | [+2.49, +6.59] | 1.043 | 1.043 | not kept |
| Qwen3-14B | 1 | 35 % | 31.31 % | 56.60 → 51.40 % | **+5.20** | 172 / 68 | 0.77 | [+3.12, +7.27] | 1.045 | 1.043 | not kept |
| Qwen3-14B | 2 | 35 % | 31.31 % | 56.60 → 52.15 % | **+4.45** | 158 / 69 | 0.75 | [+2.41, +6.48] | 1.041 | 1.042 | not kept |
| Granite-3.3-8B-Instruct | 0 | 30 % | 29.25 % | 66.55 → 62.25 % | **+4.30** | 166 / 80 | 0.78 | [+2.17, +6.41] | 1.038 | 1.063 | not kept |
| Granite-3.3-8B-Instruct | 1 | 30 % | 29.25 % | 66.55 → 62.30 % | **+4.25** | 169 / 84 | 0.79 | [+2.09, +6.39] | 1.042 | 1.139 | not kept |
| Granite-3.3-8B-Instruct | 2 | 22.5 % | 21.93 % | 66.55 → 63.60 % | **+2.95** | 110 / 51 | 0.63 | [+1.20, +4.69] | 1.016 | 1.009 | not kept |

**At the first failing level** (description only):

| model | seed | level | zeroed, share of all | FreebaseQA, dense → pruned | loss (points) | lost / gained | SE | bound | WikiText-2 ratio | C4 ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0 | 35 % | 31.61 % | 35.00 → 28.45 % | +6.55 | 185 / 54 | 0.76 | [+4.51, +8.57] | 1.070 | 1.089 |
| Qwen3-4B | 1 | 35 % | 31.61 % | 35.00 → 28.15 % | +6.85 | 193 / 56 | 0.77 | [+4.77, +8.91] | 1.071 | 1.090 |
| Qwen3-4B | 2 | 32.5 % | 29.35 % | 35.00 → 30.00 % | +5.00 | 158 / 58 | 0.73 | [+3.02, +6.96] | 1.050 | 1.063 |
| Qwen3-8B | 0 | 35 % | 29.67 % | 46.25 → 42.60 % | +3.65 | 131 / 58 | 0.68 | [+1.77, +5.52] | 1.032 | 1.039 |
| Qwen3-8B | 1 | 35 % | 29.67 % | 46.25 → 42.45 % | +3.80 | 136 / 60 | 0.69 | [+1.89, +5.70] | 1.035 | 1.037 |
| Qwen3-8B | 2 | 32.5 % | 27.56 % | 46.25 → 43.20 % | +3.05 | 121 / 60 | 0.67 | [+1.20, +4.89] | 1.024 | 1.027 |
| Qwen3-14B | 0 | 40 % | 35.78 % | 56.60 → 50.45 % | +6.15 | 199 / 76 | 0.82 | [+3.94, +8.34] | 1.063 | 1.067 |
| Qwen3-14B | 1 | 40 % | 35.78 % | 56.60 → 49.55 % | +7.05 | 211 / 70 | 0.82 | [+4.84, +9.24] | 1.067 | 1.069 |
| Qwen3-14B | 2 | 40 % | 35.78 % | 56.60 → 50.15 % | +6.45 | 202 / 73 | 0.82 | [+4.25, +8.63] | 1.064 | 1.066 |
| Granite-3.3-8B-Instruct | 0 | 32.5 % | 31.69 % | 66.55 → 60.50 % | +6.05 | 197 / 76 | 0.81 | [+3.85, +8.24] | 1.059 | 1.041 |
| Granite-3.3-8B-Instruct | 1 | 32.5 % | 31.69 % | 66.55 → 60.45 % | +6.10 | 202 / 80 | 0.83 | [+3.86, +8.32] | 1.058 | 1.047 |
| Granite-3.3-8B-Instruct | 2 | 25 % | 24.38 % | 66.55 → 63.50 % | +3.05 | 120 / 59 | 0.67 | [+1.21, +4.88] | 1.017 | 1.022 |

* **In every run the loss is larger at the first failing level than at the claim.** So is the WikiText-2 ratio.
* **Granite seeds 0 and 1 keep their known C4 non-monotonicity:** C4 perplexity is lower at 32.5 % than at 30 % (⟨S2⟩
  S4). FreebaseQA and WikiText-2 do not share it; both rise with the level.
* **The same level gives about the same loss in every seed.** For example, Qwen3-8B at 32.5 %: +3.05, +2.95, and
  +3.05 (seed 2's first failure). Qwen3-4B at 32.5 %: +5.20, +5.30, +5.00.

## Dense

Two FreebaseQA runs per model, in one process on its card ⟨dense⟩:

| model | card | FreebaseQA exact match (both runs identical) | WikiText-2 ppl | C4 ppl (equals the freeze) | load and dense, s |
|---|---|---|---|---|---|
| Qwen3-4B | 0 | 35.00 % (yes, 0 of 2,000 differ) | 13.665 | 20.903 (yes) | 217 |
| Qwen3-8B | 1 | 46.25 % (yes, 0 of 2,000 differ) | 9.727 | 16.056 (yes) | 307 |
| Qwen3-14B | 0 | 56.60 % (yes, 0 of 2,000 differ) | 8.648 | 14.367 (yes) | 401 |
| Granite-3.3-8B-Instruct | 1 | 66.55 % (yes, 0 of 2,000 differ) | 6.560 | 8.905 (yes) | 289 |

* **Qwen3-8B's dense answers are identical, item by item, to the nm-generation run's** on both cards
  (`~/cap-prune-runs/nm-generation/dense/card-<uuid>_fqa.json`).
* **No batch size changed** after an out-of-memory error, in FreebaseQA or WikiText-2.

## Context (added after the results; descriptive, not part of the reading)

**MMLU at the same levels, as Study 2 recorded it** ⟨S2⟩ S5 and §3. MMLU there is 0-shot on 13,100 sealed items. The
net loss sums S5's four categories:

| model | seed | level | FreebaseQA loss (share of dense accuracy) | MMLU net loss, all items (lost / gained) | MMLU worst-category upper bound |
|---|---|---|---|---|---|
| Qwen3-4B | 0 | 32.5 % | +5.20 (14.9 %) | +1.15 (716 / 565) | 2.930 |
| Qwen3-4B | 1 | 32.5 % | +5.30 (15.1 %) | +1.05 (702 / 565) | 2.998 |
| Qwen3-4B | 2 | 30 % | +4.70 (13.4 %) | +0.83 (611 / 502) | 2.540 |
| Qwen3-8B | 0 | 32.5 % | +3.05 (6.6 %) | +1.21 (597 / 438) | 2.910 |
| Qwen3-8B | 1 | 32.5 % | +2.95 (6.4 %) | +1.14 (602 / 453) | 2.830 |
| Qwen3-8B | 2 | 30 % | +2.40 (5.2 %) | +0.73 (497 / 401) | 2.410 |
| Qwen3-14B | 0 | 35 % | +4.55 (8.0 %) | +0.95 (540 / 415) | 2.690 |
| Qwen3-14B | 1 | 35 % | +5.20 (9.2 %) | +0.96 (541 / 415) | 2.520 |
| Qwen3-14B | 2 | 35 % | +4.45 (7.9 %) | +0.87 (528 / 414) | 2.760 |
| Granite-3.3-8B-Instruct | 0 | 30 % | +4.30 (6.5 %) | +1.02 (829 / 696) | 2.960 |
| Granite-3.3-8B-Instruct | 1 | 30 % | +4.25 (6.4 %) | +0.95 (827 / 702) | 2.930 |
| Granite-3.3-8B-Instruct | 2 | 22.5 % | +2.95 (4.4 %) | +0.50 (561 / 496) | 2.140 |

The two benchmarks differ in items, format (5-shot generation against 0-shot letter choice) and base accuracy. The
ratio is a description, not a calibrated comparison.

**Qwen3-8B seed 0 across both runs.** These are the same frozen seed-0 masks from the freeze list. The nm-generation
run scored 5–20 % (each mask equal to its frozen hash), and this run scored 32.5 % and 35 %:

| level | zeroed, share of all | FreebaseQA loss | lost / gained | WikiText-2 ratio | run |
|---|---|---|---|---|---|
| 5 % | 4.23 % | +0.35 | 16 / 9 | 1.000 | nm-generation |
| 10 % | 8.47 % | −0.20 | 20 / 24 | 1.000 | nm-generation |
| 15 % | 12.71 % | −0.10 | 32 / 34 | 1.001 | nm-generation |
| 20 % | 16.96 % | +0.50 | 53 / 43 | 1.002 | nm-generation |
| 32.5 % (claim) | 27.56 % | +3.05 | 123 / 62 | 1.022 | this run |
| 35 % (first failure) | 29.67 % | +3.65 | 131 / 58 | 1.032 | this run |

* FreebaseQA holds within 0.5 points up to 20 % and has lost 3 points by 32.5 %.
* 22.5–30 % were not scored for seed 0, so where the loss crosses 2 points is not known. Seed 2's mask at 30 % loses
  +2.40.

**What the lost answers are** ⟨eval⟩ `fqa.json`, ⟨dense⟩ `dense_fqa.json`, at the certified level:

| model | seed | level | answers that changed | lost | of which the answer still contains a gold answer | empty answers | mean words, pruned (dense) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0 | 32.5 % | 1048 | 160 | 8 | 0 | 2.02 (1.96) |
| Qwen3-4B | 1 | 32.5 % | 1042 | 160 | 5 | 0 | 2.00 (1.96) |
| Qwen3-4B | 2 | 30 % | 988 | 144 | 4 | 0 | 2.01 (1.96) |
| Qwen3-8B | 0 | 32.5 % | 772 | 123 | 3 | 0 | 1.90 (1.91) |
| Qwen3-8B | 1 | 32.5 % | 758 | 118 | 3 | 0 | 1.90 (1.91) |
| Qwen3-8B | 2 | 30 % | 714 | 107 | 3 | 0 | 1.91 (1.91) |
| Qwen3-14B | 0 | 35 % | 660 | 161 | 8 | 0 | 1.88 (1.86) |
| Qwen3-14B | 1 | 35 % | 674 | 172 | 11 | 0 | 1.87 (1.86) |
| Qwen3-14B | 2 | 35 % | 661 | 158 | 7 | 0 | 1.88 (1.86) |
| Granite-3.3-8B-Instruct | 0 | 30 % | 709 | 166 | 12 | 0 | 1.91 (1.92) |
| Granite-3.3-8B-Instruct | 1 | 30 % | 737 | 169 | 12 | 0 | 1.92 (1.92) |
| Granite-3.3-8B-Instruct | 2 | 22.5 % | 501 | 110 | 14 | 0 | 1.92 (1.92) |

* **The losses are mostly wrong answers, not formatting.**
  * No answer is empty, and the answers are as short as dense's.
  * At most 14 of 107–172 lost answers still contain a gold answer.
  * Most lost answers name a different entity. Examples from Qwen3-14B seed 0 at 35 %: "tom hanks" for *steve
    carell*, "michael b jordan" for *morgan freeman*, "the phantom of the opera" for *the woman in white*.
  * Some are near misses that strict exact match counts as wrong: "lakers" for *los angeles lakers*, "jon voigt" for
    *jon voight*.
* **The seeds lose largely the same items.** 81 (Qwen3-8B), 118 (Qwen3-4B) and 126 (Qwen3-14B) items are lost in all
  three seeds' claims. For Granite, whose seed 2 claim is lower, the figure is 65.

## Checks, deviations and cost

**Checks** ⟨eval⟩ ⟨dense⟩. The worker stops on any failure; none occurred.
* **The configured levels equal every run's `claim.json`.** The weight files and calibration records equal the freeze
  list (SHA-256 `3600b644…`).
* **24 regenerated masks:**
  * each is the per-row sparsity, with every masked weight zero;
  * each equals its frozen hash.
* **Every C4 perplexity equals the freeze's value** for that level (24 of 24) and for dense (4 of 4).
* **Dense:** two FreebaseQA runs gave identical answers for all four models.
* **No worker restarted.** Nothing was rechecked or regenerated after a restart. Every answer file matches its
  recorded SHA-256.
* **Commit `5e3c91a`, clean tree,** for every record.
* **Card 0** ran Qwen3-14B then Qwen3-4B; **card 1** ran Qwen3-8B then Granite. Each model was loaded on one card only.

**Deviations from the plan: none.** The run was not interrupted. The "Context" section was added after the results and
is descriptive.

**The resolution was a little coarser than the plan expected** (plan §6).
* At the certified levels 8.05–12.65 % of items changed correctness, not 4–10 %, so the SE is 0.63–0.79 points.
* The plan's reading of resolution still holds. Eight losses are above 3.4 points; the other four lie 0.6–1.6 SE
  above 2.

**GPU hours** ⟨gpu⟩, wall time of each worker with load included:

| card | UUID | models | hours |
|---|---|---|---|
| 0 | `GPU-fd9a22de…` | Qwen3-14B 0.83 h, Qwen3-4B 0.44 h | **1.27 h** |
| 1 | `GPU-b71feb2f…` | Qwen3-8B 0.57 h, Granite 0.64 h | **1.21 h** |
| both | | | **2.48 h of 6** |

The plan estimated about 2.3 hours. Qwen3-4B and Granite were slower per evaluation than scaled (about 230 s and 335 s,
not 190 s and 285 s).

## Limits

* **Post hoc.** The certified levels were known before this run, and FreebaseQA is a metric Study 2 did not certify.
  This is a description, not a test, and Study 2's claims are unchanged.
* **A 2-point screen on a point estimate.**
  * Four runs lie within 1.6 SE of the limit (the three Qwen3-8B runs and Granite seed 2).
  * The count of 0 of 12 is robust for the other eight. For those four, the direction is clear but the margin is not.
* **DEV was scored before on Qwen3-8B** (the nm-generation run). Nothing was chosen on it for this run, and the levels
  come from Study 2's records.
* **FreebaseQA answers are short:** one line, scored by strict exact match. This measures short factual recall, not
  long-form writing, and a few losses are near misses.
* **The seeds share the items** and differ only in calibration windows. The three seeds are not independent samples of
  items.
* **Prompts are plain text with no chat template,** Granite-Instruct's included, as in the nm-generation run.
  * Granite's tokenizer logged a transformers notice: it ignores `clean_up_tokenization_spaces` when decoding.
  * The notice applies to dense and pruned alike, and the scorer normalises punctuation and spacing.
* **No speed is measured.**
