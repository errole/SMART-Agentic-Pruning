# Allocation headroom plan (2026-12-06)

**Status: EXPLORATORY.** Nothing here is certified. The experiment decides one thing: whether a non-uniform spread of
the same number of pruned weights across layers and matrix types can lose less per-category accuracy than Study 2's
uniform spread. If it cannot, the controller idea (an agent that sets per-layer pruning ratios) is dropped.

This plan is committed and pushed **before any search trial and before any Part D step**. What is already done before
it: the SEARCH/GATE split (A1), the mask regeneration and two-card check (A2), the uniform reference on SEARCH (A3) and
the attainability calculation (A4). Their results are written into this plan (§3, §4). **No model output on the GATE
half exists, and none is computed before the selection is committed (§8).** The decision rule (§9) is not changed after
the search starts.

**Standing rules:**
* **Study 2 is untouched.** No commit to, rebase of or PR for `research/study2-confirm`; nothing is written under
  `~/cap-prune-runs/study2/` or `~/cap-prune-runs/confirmatory/` (both are only read). Granite is not started. The code
  refuses a card that holds any Python process. Study 2's own preflight refuses to start while any Python process holds
  a GPU, so **Granite cannot start while these runs hold a card.**
* **No `sealed/` folder is opened.** Qwen3-4B's sealed items are excluded by ID through its registration (§2). Part D
  uses only Qwen3-8B's existing feasibility evaluation set, which was drawn from its screening pool.
* **The Study 2 environment is not changed.** The runs use the Study 2 Python environment (`.venv` in the OneDrive
  project folder; Python 3.12.10, torch 2.11.0+cu128, transformers 5.23.0). Nothing is installed, upgraded or removed;
  the search and the statistics are written by hand in numpy.
* **Code:** a fresh clone at `C:\Users\elbas\cap-prune-alloc`, branch `research/allocation-headroom` from `origin/main`
  (`e046a28`). Nothing needed exists only on `research/study2-confirm`. No worktrees.
* **Outputs:** `~/cap-prune-runs/allocation-headroom/` only.
* **Resumable.** Each evaluation is written when it finishes, keyed by its id (search trials by trial number). A
  restart continues the same fixed sequence without repeating or reordering a finished trial. An evaluation cut off by
  a shutdown is recomputed from the start, and its mask must equal the mask recorded before scoring (`mask.json`).
  While `~/cap-prune-runs/allocation-headroom/STOP` exists, the driver hands out no new task and stops when the tasks in
  flight are written.
* **Two GPUs, used side by side.** One process per card, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
  `CUDA_VISIBLE_DEVICES`. A model never spans both cards. Every evaluation records its card's index and UUID.

## 1. Question and definitions

With the same number of weights zeroed as uniform 35 %, can a non-uniform allocation across layers and matrix types
lose less accuracy in the worst MMLU category than uniform?

* **Loss in a category:** dense accuracy minus pruned accuracy, in points, 0-shot, in Study 2's prompt format, on the
  same items with identical batches.
* **Soft loss:** the same, using the probability on the correct letter renormalised over the four letters.
* **Worst-category loss:** the largest of the four category losses, after averaging each category's loss over the seeds
  in use.
* **D** = worst-category loss of uniform 35 % minus that of the selected allocation at 35 %; right/wrong accuracy, GATE
  half, seeds 0, 1, 2. **Positive means the selection is better.**

## 2. Model, items and scoring

* **Model:** Qwen3-4B pinned as in Study 2: `Qwen/Qwen3-4B` @ `1cfa9a7208912126459214e8b04321603b3df60c`, bfloat16,
  SDPA. 4,022,468,096 parameters. Each worker re-hashes the three weight files against the frozen Study 2 freeze list
  (`~/cap-prune-runs/study2/freeze_list.json`, SHA-256 `3600b644…`, read only) before loading.
* **Items: Qwen3-4B's screening pool, 12,332 items.** The registration
  (`~/cap-prune-runs/confirmatory/qwen3-4b/registration.json`, SHA-256 `fdc4a931…`, outside `sealed/`) gives the pool
  file's hash and the ID-set hashes of its three registered parts (gate, probe, hold-out). Those parts were checked
  disjoint from the sealed IDs when the set was sealed. Here:
  * the pool file must match its registered hash (`26ebfe01…`);
  * the existing split (`gradient_live.screening_split`, run without its sealed-ID overlap step, which would read
    `sealed/confirmation_qids.json`) must reproduce the three registered ID-set hashes;
  * the three parts together must make up the whole pool.

  All three held (`split/split.json`: `parts_verified: true`, `sealed_folder_opened: false`). This is the user's
  decision of 2026-12-06 ("registration only").
* **Scoring (Study 2's):** `LogprobScorer`, 0-shot. Per category, the items are ordered by
  `question_order(sorted qids, 2026, category)` and scored in batches of 100 with a 32,768-token budget. A pruned
  model is scored at the dense model's budget; a smaller budget on the pruned side stops the evaluation. The soft
  probability is the softmax of the four letters' log-probabilities at the answer position. Dense and pruned answers
  come from the same card.
* **Calibration:** Study 2's windows, `study2.load_calibration` (read only): seeds 0, 1, 2 are disjoint sets of 128
  windows × 2,048 tokens of C4 train; Wanda batch size 4.
* **Perplexity:** C4 validation, 32 × 2,048 tokens, at every evaluation (descriptive only).

## 3. Part A: done before this plan

### A1. SEARCH and GATE halves

* **Rule:** per (category, source, subject) cell, the items are sorted by qid and permuted with
  `default_rng([2026120601, crc32("category|source|subject")])`; the first half goes to SEARCH, the next to GATE. An
  odd cell's last item goes alternately to SEARCH and GATE, cell by cell in sorted order within each category (SEARCH
  first). 128 cells, 72 of them odd.

| half | items | STEM | Humanities | Social Sciences | Other | qid-set SHA-256 |
|---|---|---|---|---|---|---|
| SEARCH | 6,167 | 2,266 | 1,937 | 627 | 1,337 | `b713c264b69bc446ba7665f02a21f1f4f98adf7b7a8ef1e75cdc6489d6da56fc` |
| GATE | 6,165 | 2,265 | 1,937 | 627 | 1,336 | `3c9f0ffa97cb595afc56484a6926caf52b70baed3578b49cbc528e699d4143e4` |

* **Sources:** SEARCH has 2,503 MMLU-CF validation, 3,308 MMLU test and 356 MMLU validation items. GATE has 2,502,
  3,307 and 356. Each half covers 69 subjects.
* **Files:** `split/search_items.jsonl` (SHA-256 `f6b12edb…`) and `split/gate_items.jsonl` (`b94b5cc9…`). The code
  refuses the GATE file except in the gate phase, after the selection is committed.
* **Caveat:** the split was written from the working tree before the branch's first commit (its record says
  `e046a28`, tree not clean). The split code is unchanged in `eef8c51`.

### A2. Mask regeneration and the two-card check (rule 8a)

Both cards (card 0 `GPU-fd9a22de…`, card 1 `GPU-b71feb2f…`, both RTX PRO 6000 Blackwell Max-Q) did the following
through this experiment's allocation path, set to uniform:
* regenerated the 35 % masks for seeds 0, 1, 2;
* scored the dense model on SEARCH.

| check | card 0 | card 1 |
|---|---|---|
| seed 0 at 35 %: frozen `15015186a8d6…` | equal, exact per row | equal, exact per row |
| seed 1 at 35 %: frozen `809baab09ce4…` | equal, exact per row | equal, exact per row |
| seed 2 at 35 %: frozen `18eaec2bf0a7…` | equal, exact per row | equal, exact per row |
| dense SEARCH pass | 91 s | 112 s |

* **Dense SEARCH answers:** identical on the two cards for every item. Correctness, predicted letter and all four
  log-probabilities are bitwise equal. **The largest soft-probability difference is 0.0.**
* **Dense SEARCH accuracy:** STEM 62.00 %, Humanities 57.98 %, Social Sciences 75.76 %, Other 65.37 %.
* **Both cards pass.** Record: `check/check.json`.
* **Caveat:** the check ran code `eef8c51`. Four of its record files say the tree was not clean, because files were
  edited while it ran; a running process does not reload its code. Records now give the commit and tree state at the
  process's start, plus the state at writing.

### A3. Uniform reference on SEARCH

Uniform Wanda at five levels, seeds 0, 1, 2, SEARCH half. Losses are in points: right/wrong accuracy, each category's
loss averaged over the three seeds. "Zeroed" is the share of all 4,022,468,096 parameters.

| level | zeroed | STEM | Humanities | Social Sciences | Other | worst | worst (soft) | worst per seed | perplexity |
|---|---|---|---|---|---|---|---|---|---|
| 30 % | 27.09 % | +0.91 | **+1.10** | +0.00 | +0.87 | **+1.10** (Hum.) | +1.11 (STEM) | 1.05, 1.03, 1.29 | 22.01–22.16 |
| 32.5 % | 29.35 % | **+2.10** | +1.72 | −0.37 | +0.25 | **+2.10** (STEM) | +1.83 (STEM) | 1.85, 2.38, 2.07 | 22.22–22.31 |
| 35 % | 31.61 % | **+2.99** | +1.91 | +0.69 | +0.72 | **+2.99** (STEM) | +2.45 (STEM) | 2.78, 3.00, 3.18 | 22.76–22.79 |
| 37.5 % | 33.87 % | **+3.50** | +1.88 | +3.08 | +1.72 | **+3.50** (STEM) | +3.27 (STEM) | 3.27, 4.24, 3.03 | 22.87–23.08 |
| 40 % | 36.13 % | **+4.97** | +2.44 | +2.76 | +2.24 | **+4.97** (STEM) | +4.40 (STEM) | 4.59, 5.47, 4.85 | 23.21–23.35 |

* **Study 2's frozen masks:** every mask at a level Study 2 froze (30, 32.5, 35 and 40 %; 12 masks) equals its
  frozen hash. 37.5 % has no frozen mask.
* **Time per evaluation:** 192–237 s, mean 212 s. Card 0 takes about 197 s and card 1 about 231 s. Each evaluation is
  about 86–105 s of pruning, 93–113 s of scoring and 11–13 s of perplexity.
* The dense model's perplexity is not computed in this experiment. Perplexity is descriptive only.
* **Record:** `attainability/attainability.json`; the evaluations are in `evals/search/ref-u*`.

### A4. What the test can detect

* **Proxy:** uniform 32.5 % in place of the selected allocation. It has 2.5 points less sparsity, the kind of gain a
  better allocation would have to match.
* **Method:** the same paired bootstrap as the verdict: SEARCH half, seeds 0, 1, 2, items resampled within category,
  10,000 resamples, `default_rng(2026120603)`. GATE has the same size per category (within one item), so the SE
  carries over.

| | value |
|---|---|
| D (uniform 35 % minus uniform 32.5 %) | **+0.88 points**, 95 % interval [−0.16, +1.59] |
| D per seed | +0.93, +0.62, +1.10 |
| **SE of D** | **0.44 points** |

**Which observed D gives each verdict.** With SE = 0.44, the interval's lower end is above 0 at about D > 1.96 × SE =
0.87 points, so the 1.0-point floor is the binding condition.

| observed D on GATE | verdict |
|---|---|
| **≥ 1.00 point**, D > 0 in each seed, and the interval's lower end above 0 (with this SE, from about 0.87) | **GO** |
| **< 0.13 points** (the upper end, about D + 1.96 × SE, below 1.0) | **NO-GO** |
| from 0.13 to 1.00 point, or ≥ 1.00 with a seed at or below 0 | **INCONCLUSIVE** |

The verdict itself is computed from the GATE bootstrap (§9), not from this table. The table shows its scale.

* **The stop rule** ("if GO would need an observed D above 3.0 points, stop") does not trigger: GO needs 1.00.
* **The proxy itself would be INCONCLUSIVE:** an allocation that bought 2.5 points of sparsity at equal worst-category
  loss would sit just below the GO line.
* **What the test can tell apart:** a gain of about 1 point or more in the worst category can come out GO. NO-GO
  needs an observed D below 0.13 points, which rules out a true gain of 1 point. A true gain between those mostly
  comes out INCONCLUSIVE.

## 4. Budget

* **Limits:** 16 GPU hours for Parts A–C and 6 for Part D, each summed over both cards.
* **What counts:** the wall time of each card's worker, model load and idle time included (`gpu_time.jsonl`).
* **Enforced in code:** the driver hands out no new task once the recorded time reaches the limit, then stops and
  reports. Part D starts no new step past its limit.
* **Spent before this plan:** 1.18 GPU hours (two-card check 0.26, uniform reference 0.91).

| work left (Parts B–C) | evaluations |
|---|---|
| B2 fixed candidates (OWL, four ramps, two attention), seed 0 | 7 |
| B3 search | 120 |
| B4 rescoring (5 trials + the best fixed candidate, seeds 1, 2) | 12 |
| C on GATE | 21, plus a dense pass on each card |
| **total** | **160** |

* **Cost per evaluation:** in a two-card batch the faster card waits for the slower one, so each evaluation costs up
  to card 1's 231 s.
* **Projection:** 160 × 231 s ≈ 10.3 h, plus loads, dense passes and OWL statistics ≈ 0.4 h. With the 1.18 h already
  spent, Parts A–C come to about **11.9 GPU hours of 16**. **The 120-trial search is affordable** (the floor is 60).
  The trial count is fixed at 120. If the budget guard stops the run, the work stops and is reported; the search is
  not shortened mid-way.
* **Part D:** expected about 2 GPU hours of 6 (§10).

## 5. The allocation family (B1)

* **Matrices:** every linear of every block, 36 blocks × 7 types (q, k, v, o, gate, up, down) = 252 matrices, as in
  Study 2.
* **Ratio of matrix (layer l, type k):** r = 35 % + depth(l) + type(k) + c.
  * **depth(l):** six knot values at layers 0, 7, 14, 21, 28, 35, linearly interpolated.
  * **type(k):** one offset per type.
  * **Canonical form:** a constant added to every knot, or to every type offset, is absorbed by c, so the knots are
    centred and the type offsets are centred (unweighted means). That leaves **13 settings with 11 free directions.**
  * **Bounds:** each matrix's r is kept within 5 %–65 % before the per-row floor.
* **Exact count:** Wanda zeroes int(cols × r) weights per output row (the published floor, as in Study 2).
  * The shift c makes the total zeroed count equal uniform 35 %'s (rows × int(cols × 0.35), summed): c = 0 if that is
    already exact.
  * Otherwise c is the largest shift whose total does not exceed the target (bisection, 200 halvings). Then the
    matrices that rise at the next step of c get one more weight per row, in layer-then-type order, while that brings
    the total closer.
  * The result must be within 0.01 % of prunable weights of the target, or the evaluation refuses.
  * Wanda receives (k + 0.5) / cols for a matrix with k per row, which gives exactly k per row. Every mask is checked
    per row.
* **Within each matrix, Wanda selects exactly as in Study 2:** score |W| × ‖x‖ per input column, per output row, the
  published floor count, the sequential block-by-block pass with the cached block inputs. The uniform setting
  reproduces Study 2's frozen masks bit for bit (A2).

## 6. Fixed candidates (B2), evaluated first, SEARCH, seed 0

| candidate | setting |
|---|---|
| uniform | all offsets 0 (A3's `ref-u35.0-s0`) |
| OWL | Yin et al. (arXiv 2310.05175), the official code `luuyin/OWL`, `lib/prune_all.py::prune_wanda_outlier` (details below) |
| ramp_up_5, ramp_down_5 | depth offset linear from −5 points at the first layer to +5 at the last (`up`: more pruning deeper), and the reverse |
| ramp_up_10, ramp_down_10 | the same with ±10 points |
| attn_up_5, attn_down_5 | q, k, v, o at +5 points (`up`) or −5 points (`down`) against the MLP matrices at 0 |

* The ramps and the attention candidates are the user's reading of 2026-12-06 ("offsets at the ends"). Each goes
  through the same canonical form and exact count.
* **OWL, as in the official code:**
  * **Outlier ratio:** per block, the metric |W| × sqrt(Σ x²) over all seven linears, concatenated. The activations
    are those of the dense model on the seed's own calibration windows. The ratio is the percentage of entries above
    M × the block mean, with M = 5 (the README's unstructured `wanda_owl` command; the argparse default is 3, the paper
    uses 5 or 7).
  * **Layer sparsity:** the official formula with λ = 0.08 (the argparse default and the README's command):
    a = (o − min) × 2λ / (max − min); a = a − mean(a) + (1 − S); sparsity = 1 − a, set to 0.01 if ≤ 0.
  * **Count:** each block's offset is its OWL sparsity minus 35 %, then the same bounds and exact count as the
    family.
  * OWL is computed per calibration seed and cached in `owl/seed{s}.json`. It is not in the 13-setting family, so it
    is never a parent of the search.

## 7. The search (B3)

* **120 trials** (60 batches of two), seed 0, SEARCH half.
* **Objective, to minimise:** worst-category soft loss on SEARCH, seed 0.
* **Trials 1–20 (batches 1–10):** a Latin hypercube in [−10, +10] points on each of the 13 settings, drawn once with
  `default_rng([2026120602, 0])`, then put in canonical form.
* **Trials 21–120 (batches 11–60):** a (1+2) evolution strategy with mirrored sampling.
  * **Parent:** the best setting so far, by lowest objective, over the family's fixed candidates (uniform, the four
    ramps, the two attention candidates) and every completed trial. Ties go to the earlier one: fixed candidates in
    the order above, then trials by number.
  * **Proposals:** z ~ N(0, I) from `default_rng([2026120602, batch])`, canonical. The two trials are
    canonical(clip(parent ± σ z, −15, +15 points)).
  * **σ:** starts at 3 points. After each batch it is multiplied by 1.5 if either trial beat the parent, else by
    1.5^(−1/4), and kept within [0.5, 10] points.
* **Batches of two:** both trials of a batch are proposed from the results of all earlier complete batches, never from
  a half-finished one. The sequence therefore does not depend on which card finishes first. Each proposal is written
  to `search/proposals/T###.json` the first time it is made; a recomputation must equal it exactly, or the run stops.
* **No new package:** numpy only.
* Per-item results (correctness, predicted letter, the four log-probabilities, the soft probability) are saved for
  every evaluation.

## 8. Rescoring and the selection (B4, B5)

* **Rescored with seeds 1 and 2 on SEARCH:**
  * the 5 best trials (seed-0 objective; ties to the lower trial number);
  * the best fixed candidate other than uniform (seed-0 objective; ties in the order of §6);
  * uniform, whose seed-1 and seed-2 35 % evaluations already exist in A3 and are reused, since they are the same
    evaluation.
* **Selection:** the lowest three-seed worst-category soft loss (each category's soft loss averaged over seeds 0, 1,
  2, then the largest). Ties go to uniform, then the fixed candidate, then the lower trial.
* **Freezing:** the selection is written to `docs/allocation_headroom_selection.json`, committed and pushed, and its
  SHA-256 cited, **before Part C**. The gate phase refuses unless that file is committed unchanged and equals the
  run's `selection/selection.json`.
* **B5:** if the selection is uniform, the verdict is **NO-GO**, the GATE half stays unread and Part C is skipped.

## 9. Part C: one read of GATE and the verdict

* **One launch with a fixed work list,** split across both cards. Each card scores the dense model on GATE once, plus
  the following, each with seeds 0, 1, 2:
  * uniform 30, 32.5, 35 and 37.5 %;
  * the selected allocation at 35 %;
  * the selected offsets unchanged at 37.5 %, shifted to uniform 37.5 %'s count. For OWL, its offsets do not depend
    on the target.
  * the best fixed candidate at 35 %.

  That is 21 evaluations plus the two dense passes. Every read of the GATE file is logged (`gate/reads.jsonl`).
* **The verdict:** D on GATE, seeds 0, 1, 2, right/wrong accuracy. Paired bootstrap: items resampled with replacement
  within each category, the same draw for every model and seed, 10,000 resamples, `default_rng(2026120603)`, 95 %
  percentile interval.

  | verdict | rule (checked in this order) |
  |---|---|
  | **GO** | D ≥ 1.0 point, D > 0 in each seed, and the interval's lower end > 0 |
  | **NO-GO** | the interval's upper end < 1.0 point |
  | **INCONCLUSIVE** | anything else |

  The verdict is not reopened for caveats known in advance (§12).
* **Reported alongside, with no verdict attached:**
  * the per-category table;
  * soft D;
  * the four-category average comparison (right/wrong and soft);
  * selected at 35 % against uniform 32.5 %;
  * selected against the best fixed candidate;
  * the 37.5 % transfer against uniform 37.5 % (right/wrong and soft);
  * the best fixed candidate against uniform 35 %;
  * perplexity;
  * **a ridge model** predicting per-category soft loss (and the worst) from the 13 settings, over the 120 search
    trials (seed 0, SEARCH). Cross-validated in 5 folds (`default_rng(2026120604)`), with the penalty chosen inside
    each training fold by an inner 4-fold split from {0.001, 0.01, 0.1, 1, 10, 100, 1000}. Reported as out-of-fold R²
    and Spearman correlation: does a predictor have anything to learn?

## 10. Part D: the channel check on Qwen3-8B (separate, one card)

* **What:** the no-refit (mask-only) arm of the compensation feasibility experiment, moved to Qwen3-8B
  (`Qwen/Qwen3-8B` @ `b968826d…`; weight files re-hashed against `configs/confirmatory_qwen3_8b.yaml`; 8,190,735,360
  parameters). Code: `capprune/allocation_partd.py`; config: `configs/allocation_partd_qwen3_8b.yaml`.
* **Same step rule as that experiment:**
  * gradient top-1 structured MLP-channel removal;
  * no gate: a perplexity screen with τ = 1e9 accepts every proposal and records C4 validation perplexity;
  * the same candidate generator, profiling protocol (profile seed 0, 16 activation and 8 gradient windows) and
    0.875 per-unit cap;
  * every mask kept.
* **Step size (the user's decision, 2026-12-06):** 4 units × 13 blocks × 64 = 3,328 channels, 0.752 % of Qwen3-8B's
  MLP channels. This is the geometry fixed in `configs/confirmatory_qwen3_8b.yaml`, with window starts 0, 4, …, 32.
  * Each step removes 40,894,464 parameters, **0.499 % of all parameters**.
  * At most 30 steps (14.98 %).
* **Data:**
  * The trajectory scores no MMLU item. It loads Qwen3-8B's prepared pool, which the registration (`f96e8ef2…`,
    outside `sealed/`) shows is its registered screening pool (`e16a14af…`, 12,332 items). No sealed ID list is read.
  * Scoring uses the unstructured feasibility experiment's Qwen3-8B evaluation set, read only: 9,927 items
    (`items.jsonl`, SHA-256 `50115837…`), all checked to lie in that screening pool.
  * Its batches are identical to that experiment's: 0-shot, batches of 100 by `question_order(…, 2026, category)`,
    32,768-token budget.
  * Each step is scored materialized (channels physically removed), paired with the dense model.
  * The dense answers are cross-checked against that experiment's `dense.npz`.
* **Reach:** the largest step t at which every category is within 2.0 points of dense (point estimate) at t and at
  every earlier step. Scoring stops two steps past the reach, or at step 30.
* **Reading,** as a share of all parameters:

  | reach | reading |
  |---|---|
  | < 8 % (≤ 16 steps) | the route stays closed |
  | 8 % to < 12.7 % (17–25 steps) | modest |
  | ≥ 12.7 % (≥ 26 steps) | worth a study |

  References: Qwen3-1.7B channel reach 5.94 % (compensation feasibility); Qwen3-8B uniform Wanda reach 25.43 %
  (unstructured feasibility).
* **Order of work:**
  1. Generate the trajectory (30 steps, `capprune allocation-partd trajectory --card 1`).
  2. Freeze its step order (mask files hash-checked against the journal).
  3. Score step by step (`… score --card 1`).

  Part D runs on card 1 after this plan is committed. While it runs, Parts B–C use card 0 alone; afterwards they use
  both cards again (a clean stop with the STOP file and a new launch, which continues the same sequence).
* **Budget:** 6 GPU hours. Expected about 2: the trajectory at about 1 minute per step, and scoring at about 3 minutes
  per step.

## 11. Outputs and records

`~/cap-prune-runs/allocation-headroom/`:
* `split/`, `check/`, `dense/<half>/card-<uuid>.{json,npz}`;
* `evals/<half>/<id>/{mask.json, result.json, items.npz}`;
* `owl/`, `search/proposals/`, `attainability/`, `selection/`, `gate/reads.jsonl`, `analysis/`;
* `gpu_time.jsonl`: each worker's wall time, load included, per launch and card;
* `logs/`;
* `partd/`: the trajectory's run folder, `reference_order.json`, `eval/steps/T##.{json,npz}`, `partd.json` and its own
  `gpu_time.jsonl`.

Every result records the commit, the tree state and the code hashes at its process's start, the card and the GPU.

## 12. Known in advance (the verdict is not reopened for these)

* **Single family.** The search covers one 13-setting family (depth knots and type offsets), not per-matrix freedom.
  It can miss a better allocation outside the family.
* **One model, one level.** Qwen3-4B, 35 %; the 37.5 % transfer is descriptive only.
* **The items have been seen on Qwen before.** MMLU and MMLU-CF items of the screening pool were used in earlier
  development, though not with Qwen3-4B's pruned models on GATE. GATE is read once.
* **Selection on SEARCH, test on GATE.** The halves are disjoint but drawn from the same pool. D on GATE is therefore
  free of selection bias, but says nothing about other item sources.
* **A search objective on soft loss, a verdict on right/wrong.** As the task fixes them.
* **A random search of 120 trials** may not find the best setting in the family. A NO-GO is a NO-GO for this search.
* **GPU hours are wall time** of each card's worker, load included. They are not utilisation; an abrupt shutdown
  loses the time since the last finished task.

## 13. Decisions recorded

* **2026-12-06, the user:**
  * Qwen3-4B's sealed items are excluded by the registration's ID-set hashes only (`sealed/` not opened).
  * Part D's step is scaled to 3,328 channels.
  * The ramps are read as offsets at the ends: −A at the first layer to +A at the last, both directions; attention
    ±5 against MLP at 0.
