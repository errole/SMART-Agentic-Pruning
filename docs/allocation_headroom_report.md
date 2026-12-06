# Allocation headroom: report (2026-12-06)

**EXPLORATORY.** Nothing here is certified.
* **The plan,** [`allocation_headroom_plan.md`](allocation_headroom_plan.md), was committed and pushed (`f2f2eb6`) before
  any search trial and any Part D step.
* **The selection,** [`allocation_headroom_selection.json`](allocation_headroom_selection.json) (SHA-256
  `b42b003e…`), was committed and pushed (`4250ea6`) before any model output on the GATE half existed.
* **The verdict rule** was fixed before the search and was not changed.

**Question.** With the same number of weights zeroed as uniform 35 %, can a non-uniform spread of unstructured Wanda
across layers and matrix types lose less accuracy in the worst MMLU category than Study 2's uniform spread
(Qwen3-4B)? If not, the controller idea (an agent that sets per-layer ratios) is dropped. Part D, separately: how far
does gradient-ranked MLP-channel removal keep every category within 2 points on Qwen3-8B?

**Sources.** Every number below comes from a run file. Paths are relative to `~/cap-prune-runs/allocation-headroom/`:

| key | file |
|---|---|
| ⟨analysis⟩ | `analysis/analysis.json` (rendered as `analysis/analysis.md`) |
| ⟨attain⟩ | `attainability/attainability.json` (A3, A4) |
| ⟨check⟩ | `check/check.json` and `check/card-*/s*.json` (A2, rule 8a) |
| ⟨split⟩ | `split/split.json` |
| ⟨eval⟩ | `evals/<half>/<id>/{result.json, mask.json, items.npz}` |
| ⟨sel⟩ | `selection/selection.json` (= the committed selection file) |
| ⟨partd⟩ | `partd/partd.json`, `partd/reference_order.json`, `partd/eval/steps/T##.json` |
| ⟨gpu⟩ | `gpu_time.jsonl`, `partd/gpu_time.jsonl` |

## Verdict: INCONCLUSIVE

| | value |
|---|---|
| **D** (uniform 35 % minus the selection at 35 %, worst-category loss, right/wrong, GATE, seeds 0–2) | **+0.41 points** ⟨analysis⟩ |
| 95 % interval (paired bootstrap, 10,000 resamples, items resampled within category) | **[−0.64, +1.72]** |
| D per seed (0, 1, 2) | **+0.41, +0.78, +0.34** |
| SE of D | 0.59 points |
| worst category | Humanities for both: uniform 35 % +2.72, the selection +2.31 |
| GO needs | D ≥ 1.0, D > 0 in each seed, the interval's lower end > 0: **not met** (D = 0.41; lower end −0.64) |
| NO-GO needs | the interval's upper end < 1.0: **not met** (+1.72) |

* **What it says.** The selected allocation lost less than uniform on GATE, in the worst category of every seed and in
  every category's three-seed mean, but by about half a point, not the 1 point GO asks for. The interval reaches from a 0.6-point loss to a 1.7-point gain,
  so the experiment neither confirms the headroom nor rules out a 1-point gain.
* **The controller idea.** The rule set for this experiment does not drop it (that needs NO-GO) and does not support
  it (that needs GO). The decision is the user's.

## The selection in plain words

Trial 73 of the search ⟨sel⟩, ⟨eval⟩ `T073`. It zeroes as many weights as uniform 35 % (1,271,531,520 targeted;
1,024 fewer achieved, within the 0.01 % tolerance). No matrix reached the 5 % or 65 % bounds; the matrices range from
15.7 % to 47.9 %.

* **By depth (all seven matrices of a block together):**
  * **Shallow end:** about 43 % at layer 0, falling steadily to about 25 % at layer 14.
  * **Middle peak:** rising again to about 43 % at layer 21.
  * **Deep end:** easing to about 33 % for layers 28–35.
  * Averages: layers 0–6 39 %, layers 7–17 30 %, layers 18–24 40 %, layers 25–35 34 %.
* **By matrix type:**

  | q | k | v | o | gate | up | down |
  |---|---|---|---|---|---|---|
  | 28.5 % | 39.2 % | 25.4 % | 29.5 % | 39.6 % | 35.5 % | 35.6 % |

  Attention's q, v and o are pruned less; k and the MLP's gate are pruned more.
* **The settings** (before the shift to the uniform count):
  * depth knots at layers 0, 7, 14, 21, 28, 35: +7.6, −0.9, −10.1, +7.9, −2.1, −2.5 points;
  * type offsets: q −4.9, k +5.9, v −7.9, o −3.8, gate +6.3, up +2.1, down +2.3 points.

## Part C: the GATE half (read once)

Losses in points, right/wrong accuracy, each category averaged over seeds 0, 1, 2 ⟨analysis⟩. GATE: 6,165 items.

| model | STEM | Humanities | Social Sciences | Other | worst | worst (soft) | 4-category mean | perplexity (seeds) |
|---|---|---|---|---|---|---|---|---|
| uniform 30 % | +1.56 | +1.82 | +1.01 | +1.02 | +1.82 (Hum.) | +1.36 | +1.35 | 22.01, 22.16, 21.99 |
| uniform 32.5 % | +2.44 | +2.46 | +1.54 | +1.40 | +2.46 (Hum.) | +1.70 | +1.96 | 22.22, 22.31, 22.23 |
| **uniform 35 %** | +2.68 | **+2.72** | +2.45 | +1.85 | **+2.72** (Hum.) | +2.15 | +2.42 | 22.76, 22.79, 22.76 |
| uniform 37.5 % | +2.90 | +2.75 | +3.24 | +1.77 | +3.24 (Soc.) | +2.95 | +2.67 | 23.08, 22.97, 22.87 |
| **selection at 35 %** | +2.12 | **+2.31** | +1.75 | +1.17 | **+2.31** (Hum.) | +1.67 | +1.84 | 22.96, 22.90, 22.91 |
| selection at 37.5 % | +2.83 | +2.43 | +3.51 | +1.97 | +3.51 (Soc.) | +2.54 | +2.68 | 23.15, 23.22, 23.09 |
| ramp_up_10 at 35 % (best fixed) | +1.46 | +2.55 | +0.48 | +1.57 | +2.55 (Hum.) | +1.82 | +1.51 | 23.24, 23.26, 23.20 |

**Reported alongside, with no verdict attached** (D > 0 favours the second model of each pair) ⟨analysis⟩:

| comparison | D | 95 % interval | per seed |
|---|---|---|---|
| soft D (uniform 35 % vs selection) | +0.49 | [−0.39, +1.21] | +0.36, +0.41, +0.55 |
| 4-category mean, right/wrong | +0.58 | [−0.10, +1.29] | +0.37, +0.62, +0.76 |
| 4-category mean, soft | +0.42 | [+0.00, +0.84] | +0.36, +0.34, +0.55 |
| selection at 35 % vs uniform 32.5 % | +0.15 | [−1.18, +1.10] | +0.05, +0.33, +0.12 |
| selection vs the best fixed candidate (ramp_up_10) | +0.24 | [−1.64, +1.03] | +0.21, +0.02, +0.31 |
| 37.5 % transfer vs uniform 37.5 %, right/wrong | −0.27 | [−1.65, +1.20] | +0.23, −0.48, −0.64 |
| 37.5 % transfer vs uniform 37.5 %, soft | +0.42 | [−0.50, +1.30] | +0.50, +0.16, +0.58 |
| ramp_up_10 vs uniform 35 % | +0.17 | [−0.45, +2.17] | +0.21, +0.76, +0.03 |

* **Every category improves, modestly.** The selection's losses are below uniform 35 %'s in all four categories:
  STEM −0.56, Humanities −0.41, Social Sciences −0.70, Other −0.68 points. The worst category gains the least.
* **About 2.5 points of sparsity.** At 35 % the selection loses about what uniform loses at 32.5 % (D +0.15).
* **No gain over the simple ramp.** The selection is not distinguishable from ramp_up_10 in the worst category.
  ramp_up_10 is less pruning at the first layers rising to more at the last, a one-parameter allocation.
* **The transfer to 37.5 % does not hold** on right/wrong accuracy (−0.27); on soft loss it does (+0.42). Neither
  interval excludes 0.
* **Perplexity is slightly worse** for every non-uniform allocation than for uniform at the same count: 22.90–22.96
  against 22.76–22.79. The search optimised worst-category accuracy, not perplexity.
* **Ridge from the 13 settings to soft loss** (120 search trials, seed 0, SEARCH half; 5-fold, penalty chosen
  inside each fold):

  | target | out-of-fold R² | Spearman | sd (points) | rmse (points) |
  |---|---|---|---|---|
  | STEM | 0.66 | 0.74 | 0.68 | 0.40 |
  | Humanities | 0.46 | 0.57 | 0.44 | 0.33 |
  | Social Sciences | 0.32 | 0.54 | 0.71 | 0.59 |
  | Other | 0.05 | 0.38 | 0.39 | 0.38 |
  | worst | 0.64 | 0.73 | 0.65 | 0.39 |

  A predictor has something to learn about which settings hurt STEM and the worst category on the half it was
  trained on. The GATE result shows how little of the search's apparent gain carried over.
* **The gain shrank from SEARCH to GATE.** On SEARCH, over three seeds, the selection's worst-category right/wrong
  loss was 1.57 against uniform's 2.99, a 1.42-point gap ⟨sel⟩. On GATE the gap is 0.41.
  * Part of the shrinkage is selection: the best of 120 trials on one seed.
  * Part is that the worst category changed. STEM was clearly worst on SEARCH and the search pushed it down; on GATE,
    Humanities, STEM and Social Sciences are close, and Humanities is worst.

## What the test could and could not detect

* **The plan's calibration (A4)** used uniform 32.5 % against 35 % on SEARCH as the proxy.
  * It gave an SE of D of 0.44 points: GO from about D ≥ 1.00, NO-GO below 0.13.
  * **The SE on GATE was 0.59.** On GATE, uniform 35 %'s three worst categories lie within 0.3 points of each other,
    so the worst-category maximum moves more under resampling than on SEARCH, where STEM was clearly worst.
* **With an SE of 0.59:**
  * GO needs the observed D ≥ 1.0, each seed positive, and the lower end above 0, which with this SE means an
    observed D of about 1.16 or more. A true gain of 1 point would reach GO less than half the time.
  * NO-GO needs the upper end below 1.0, about D < 1.0 − 1.96 × 0.59 = −0.16. **NO-GO was out of reach for any
    allocation at least as good as uniform.**
  * So the test could confirm an observed gain of about 1.2 points or more. It could not rule out a 1-point gain
    unless the selection had looked worse than uniform.
* **A test that could decide** needs a smaller SE. With these items the GATE half cannot shrink it. The SE falls
  roughly as one over the square root of the items per category, so halving it needs about four times as many items
  per category, more than the screening pool holds.
* **Fixed by the task, known in advance:**
  * one family of 13 settings, not per-matrix freedom;
  * one model and one level;
  * soft loss for the search, right/wrong for the verdict;
  * a 120-trial random search.

## Part B: fixed candidates, search and rescoring (SEARCH half)

**B2: fixed candidates,** seed 0, worst-category loss in points ⟨eval⟩ `fix-*-s0`, `ref-u35.0-s0`:

| candidate | soft (objective) | right/wrong |
|---|---|---|
| uniform | 2.50 | 2.78 |
| OWL (λ 0.08, M 5) | 2.87 | 3.35 |
| ramp_up_5 | 2.43 | 3.00 |
| ramp_down_5 | 2.82 | 3.13 |
| **ramp_up_10** | **1.93** | **1.94** |
| ramp_down_10 | 3.49 | 4.02 |
| attn_up_5 | 2.64 | 2.82 |
| attn_down_5 | 2.46 | 3.18 |

* **The ramps agree in direction:** less pruning at the first layers and more at the last helps; the reverse hurts.
* **OWL** gave its most outlier-heavy blocks (layers 1–4) the least pruning (22–31 %), a better perplexity (22.68
  against 22.76) and a worse worst category.

**B3: the search.**
* **Trials:** 120 on seed 0. The Latin hypercube (trials 1–20) found 1.89 at trial 3. The evolution strategy then
  improved in steps: trial 22 1.77, 45 1.62, 52 1.50, 67 1.45, 73 1.13, 120 1.11.
* **Step size:** σ fell from 3 points to its 0.5-point floor by batch 56. Trial 73 was the parent of every batch from
  41 to 60; trial 120 is a close neighbour of it.
* **Proposals:** every proposal was written before its evaluation, and every recomputation on restart equalled the
  written one.

**B4: rescoring and selection,** worst-category soft loss with each category averaged over seeds 0, 1, 2 ⟨sel⟩:

| setting | soft, three seeds | per seed (0, 1, 2) | right/wrong, three seeds |
|---|---|---|---|
| uniform | 2.45 (STEM) | 2.50, 2.40, 2.43 | 2.99 |
| ramp_up_10 | 1.95 (STEM) | 1.93, 2.12, 1.79 | 2.02 |
| **trial 73 (selected)** | **1.24** (STEM) | 1.13, 1.40, 1.19 | 1.57 |
| trial 120 | 1.29 (STEM) | 1.11, 1.51, 1.26 | 1.71 |
| trial 109 | 1.29 (Other) | 1.18, 1.37, 1.40 | 1.38 |
| trial 118 | 1.35 (STEM) | 1.18, 1.73, 1.25 | 1.75 |
| trial 102 | 1.42 (Other) | 1.18, 1.66, 1.42 | 1.59 |

## Part A (recorded in the plan)

* **A1:** SEARCH 6,167 items (qid hash `b713c264…`), GATE 6,165 (`3c9f0ffa…`), stratified by category, source and
  subject ⟨split⟩. Qwen3-4B's sealed items were excluded by the registration's ID-set hashes; no `sealed/` folder was
  opened.
* **A2 and rule 8a:**
  * **Masks:** both cards regenerated the 35 % masks of seeds 0, 1, 2 with the frozen Study 2 hashes, exact per row
    ⟨check⟩.
  * **Dense answers:** identical on the two cards on SEARCH and, in Part C, on GATE: every item's correctness,
    letter and log-probabilities. **The largest soft-probability difference is 0.0 on both halves.**
  * **Both cards passed.**
* **A3:** uniform worst-category loss on SEARCH: 1.10 / 2.10 / 2.99 / 3.50 / 4.97 points at 30 / 32.5 / 35 / 37.5 /
  40 %. All 12 masks at levels Study 2 froze match their frozen hashes ⟨attain⟩.
* **A4:** see above (SE 0.44; GO from 1.00; the stop rule did not trigger).

## Part D: MLP-channel removal on Qwen3-8B

**Reach: 18 steps = 8.99 % of all parameters (736,100,352 of 8,190,735,360). Reading: modest** (8 % to < 12.7 %)
⟨partd⟩.

| step | removed | share of all | STEM | Humanities | Social Sciences | Other | worst | C4 perplexity |
|---|---|---|---|---|---|---|---|---|
| 1 | 40.9 M | 0.50 % | +0.03 | +0.03 | +0.00 | −0.15 | +0.03 | 16.09 |
| 5 | 204.5 M | 2.50 % | +0.17 | +0.23 | −0.40 | +0.00 | +0.23 | 16.69 |
| 10 | 408.9 M | 4.99 % | +0.60 | +0.43 | +0.08 | +0.15 | +0.60 | 17.15 |
| 15 | 613.4 M | 7.49 % | +1.17 | +0.57 | +0.00 | +0.34 | +1.17 | 17.56 |
| 16 | 654.3 M | 7.99 % | +1.53 | +0.77 | +0.08 | +0.71 | +1.53 | 17.69 |
| 17 | 695.2 M | 8.49 % | +1.70 | +0.93 | +1.36 | +0.94 | +1.70 | 17.79 |
| **18** | **736.1 M** | **8.99 %** | +1.83 | +1.03 | +1.83 | +1.38 | **+1.83** | 17.92 |
| 19 | 777.0 M | 9.49 % | **+2.23** | +1.77 | +1.75 | +1.61 | **+2.23** | 18.03 |
| 20 | 817.9 M | 9.99 % | +3.03 | +2.57 | +2.55 | +2.32 | +3.03 | 18.22 |

* **References:**
  * Qwen3-1.7B channel removal reached 5.94 % (compensation feasibility).
  * Uniform unstructured Wanda on Qwen3-8B reached 25.43 % (unstructured feasibility).
  * On Qwen3-8B, channel removal reaches about a third as far as unstructured Wanda, but further than on the 1.7B
    model.
* **Step 19 is the first over 2 points** (STEM +2.23). Scoring stopped at step 20, two steps past the reach.
* **Where the cuts went:** within the reach, the gradient ranker removed channels only in layers 0–4 and 20–33. It
  never touched layers 5–19.
* **Setup:**
  * 3,328 channels per step (4 units × 13 blocks × 64; 0.752 % of the MLP channels), 40,894,464 parameters, the user's
    decision of 2026-12-06.
  * No gate (perplexity screen at τ = 1e9).
  * Each step scored materialized and paired with the dense model on identical batches, on the unstructured
    feasibility experiment's 9,927 Qwen3-8B items.
* **Checks:**
  * The dense answers equal that experiment's dense answers on every item.
  * Every materialized model's size equals dense minus the step's removed parameters.
  * Every mask file matched its journal hash.
* **Cost:** the trajectory took 16 minutes for 30 steps; scoring took about 4 minutes per step.

## Deviations and incidents

* **A display-driver reset on card 1** (12:18, Windows `nvlddmkm` event 153, three entries) ended Part D's scoring
  during step 20.
  * Card 1 is the card that drives the display.
  * Steps 1–19 were written before it; step 19's record and outcome file match their hashes.
  * The score phase was restarted as designed. It replayed steps 1–19 from their records and finished step 20 with the
    batches already persisted. The reach was fixed by step 19 before the reset.
  * The search on card 0 was not affected.
* **The search started on card 0 alone** while Part D held card 1.
  * When Part D finished, the card-0 launch was stopped between trials with the STOP file (after trial 26) and
    relaunched on both cards.
  * The sequence continued at trial 27. No trial was repeated or reordered, and each evaluation records its card.
* **The A4 SE underestimated GATE's** (0.44 against 0.59), for the reason above. It changes what the test could
  detect, not the verdict.
* **Records:**
  * The split was written from the working tree before the branch's first commit; its code is unchanged in
    `eef8c51`.
  * Four of the two-card check's record files say the tree was not clean (files were edited while it ran; the code it
    ran is `eef8c51`).
  * Records now carry the commit, tree state and code hashes at each process's start.
  * The attainability record was rewritten from the clean plan commit with identical numbers; the earlier file is
    kept (`attainability.pre-commit.json`).
* **The dense model's perplexity** was not computed for Qwen3-4B; perplexity is descriptive only.
* **A first full test run with no GPU visible failed** (17 failed, 37 errors) for an environment reason. With
  `CUDA_VISIBLE_DEVICES=""`, torch reports CUDA available with no device, and the runner's run record asks for the
  device name. The suite was rerun in the normal environment; its result is in the PR description.

## GPU hours (wall time of each card's process, load and idle time included) ⟨gpu⟩

| | card 0 (`GPU-fd9a22de…`) | card 1 (`GPU-b71feb2f…`) | total | budget |
|---|---|---|---|---|
| Parts A–C | 6.55 | 4.72 | **11.27** | 16 |
| Part D | — | 1.77 (trajectory 0.27, scoring 1.50) | **1.77** | 6 |
| **all** | 6.55 | 6.48 | **13.03** | 22 |

* **Parts A–C by phase:** two-card check 0.26, uniform reference 0.91, fixed candidates 0.40, search 7.53,
  rescoring 0.78, GATE 1.38.
* **Per evaluation:** card 0 takes about 197 s and card 1 about 231 s. Card 1 drives the display and is about 17 %
  slower.

## Which unread data remain

* **Qwen3-4B:** none. Study 2 has read its sealed set. This experiment read the SEARCH half many times and the GATE
  half once (two reads in one launch, one per card's dense pass, logged in `gate/reads.jsonl`).
* **Qwen3-8B:** Part D used only the feasibility evaluation set, scored before. Study 2's confirmation of Qwen3-8B
  has run (`docs/study2_handoff.md` on `research/study2-confirm`), reading its sealed set.
* **Unread in the project: Granite-3.3-8B's Study 2 sealed set.** Its confirmation has not been started; this
  experiment did not touch it.
