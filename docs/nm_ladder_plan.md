# Partial 2:4 ladder on Qwen3-8B: plan (2026-12-07)

**Status: EXPLORATORY, screening level.** Nothing here is certified, and no speed is measured.

**Committed and pushed before any ladder evaluation.** Part A is done and its results are written below (§4–§7):
- the operator was read;
- the known-data checks were run on both cards;
- Order S was computed;
- the ladder was fixed.

No ladder level has been scored. The reading rule (§8) is fixed now, and it is not changed after the ladder starts.

## Standing rules

**Sealed data.**
- No `sealed/` folder is opened.
- Every item scored is in Qwen3-8B's existing feasibility evaluation set: the 9,927 items used by the unstructured feasibility experiment and by allocation Part D.
  - Read only: `~/cap-prune-runs/unstructured-feasibility/qwen3-8b/eval/items.jsonl`, SHA-256 `50115837…`.
  - Item set hash `38b7865f…`.
  - Part D checked that every one of these items lies in Qwen3-8B's registered screening pool. This experiment does not read the registration.

**Read only.**
- Nothing is written under `~/cap-prune-runs/study2/` or `~/cap-prune-runs/confirmatory/`.
- Two Study 2 records are read:
  - the calibration record and its extended pool (`study2/qwen3-8b/calibration/`);
  - the freeze list (SHA-256 `3600b644…`), for the weight-file and calibration hashes.
- PR #16 and `research/study2-confirm` are not touched.

**Environment.** No package is installed, upgraded or removed. The run uses the Study 2 environment: `.venv` in the OneDrive project folder, Python 3.12.10, torch 2.11.0+cu128, transformers 5.23.0.

**Code.**
- The existing clone `C:\Users\elbas\cap-prune-alloc`, branch `research/nm-ladder` from `origin/main` at `3184250`. No git worktrees.
- Code: `capprune/nm_ladder.py`, `configs/nm_ladder_qwen3_8b.yaml` and `tests/test_nm_ladder.py` (12 CPU tests).
- Outputs: `~/cap-prune-runs/nm-ladder/` only.

**Resumable.**
- Each evaluation is written when it finishes, keyed by its id. A restart continues the same fixed work.
- An evaluation cut off by a shutdown is redone from the dense weights. Its 2:4 mask must equal the mask recorded before scoring (`evals/<id>/mask.json`).
- While `~/cap-prune-runs/nm-ladder/STOP` exists, no new evaluation is handed out.

**Two GPUs.**
- One process per card, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES`.
- A model never spans both cards.
- A card that holds any Python process is refused.
- Every evaluation records its card's index and UUID.

**Budget.**
- 10 GPU hours, summed over both cards: the wall time of each card's worker, with model load and idle time included (`gpu_time.jsonl`).
- Once that is reached, no new evaluation is handed out, and the run stops and is reported.

**Stop conditions (stop and report):**
- a card fails the known-data check;
- a 2:4 mask is not exact, is not applied, or differs from its persisted hash;
- a batch shrinks below the dense model's budget;
- the budget is reached;
- any deviation from this plan is needed.

## 1. Question

NVIDIA's sparse tensor cores accelerate the 2:4 pattern: 2 zeros in every 4 consecutive weights. Full 2:4 is 50 % sparsity, far past what certifies.

**How large a share of the model can be put under 2:4, with the rest left dense, before any MMLU category loses more than 2 points?**

## 2. Model, items and scoring

- **Model:** Qwen3-8B as in Study 2.
  - `Qwen/Qwen3-8B` @ `b968826d…`, bfloat16, SDPA.
  - 8,190,735,360 parameters, of which 6,945,767,424 (84.80 %) are in the prunable linears.
  - Each worker re-hashes the five weight files against the Study 2 freeze list before loading.
- **Items:** the 9,927 feasibility items: STEM 3,000, Humanities 3,000, Social Sciences 1,254, Other 2,673.
- **Scoring:** 0-shot letter log-probabilities (`LogprobScorer`), exactly as that experiment and Part D scored them.
  - Per category, items are ordered by `question_order(sorted qids, 2026, category)`.
  - Batches of 100, with a 32,768-token budget.
  - Each level is scored paired with the dense model on the same card, in identical batches. A smaller budget on the pruned side stops the run.
- **Calibration:** Study 2's windows for Qwen3-8B (`study2.load_calibration`, read only).
  - Seeds 0, 1 and 2 are disjoint sets of 128 windows × 2,048 C4-train tokens.
  - Seed 0 is the feasibility experiment's windows.
  - Wanda batch size 4.
- **Perplexity:** C4 validation, 32 × 2,048 tokens, at every level. Descriptive only.

## 3. The operator: the existing N:M mode (A1)

Read from `capprune/pruning/wanda.py` (`nm_mask`, `raise_unit`, `_nm_selection`, `sequential_wanda`), `capprune/runner.py` (`_stage_prune_wanda`), `capprune/pruning/profile.py` (`collect_act_sqnorm`, `sensitivity`, `zscores`), `capprune/model.py` (`build_units`) and `configs/qwen3_1.7b_nm.yaml`.

**What a unit is.** One linear of one transformer block: q, k, v, o, gate, up or down.
- Qwen3-8B has 36 × 7 = **252 units**.
- Unit sizes:
  - q and o: 16,777,216 weights each (0.242 % of prunable weights);
  - k and v: 4,194,304 each (0.060 %);
  - gate, up and down: 50,331,648 each (0.725 %).
- Embeddings, the output head and the norms are not units and are never touched.
- A unit is whole: it is either entirely under 2:4 or entirely dense.

**How units are ordered (Order S).** This is the runner's one-shot N:M baseline (`_stage_prune_wanda`):
1. The squared activation norm of every input column of every unit is collected over the calibration windows, on the dense model (`collect_act_sqnorm`).
2. Each unit's sensitivity is the 10th percentile of its Wanda scores |W_ij| · ‖X_j‖₂ over all its weights (`sensitivity`, default percentile 10).
3. The sensitivities are z-scored across units, and the units are sorted ascending (least sensitive first), ties by name.
4. **Selection** (`_nm_selection`): units are taken in that order until the share of zeroed weights reaches the target, so the smallest prefix that reaches it.

**How the 2 kept weights of each group of 4 are chosen** (`nm_mask`). In a selected unit:
- The score of each weight is |W_ij| · ‖X_j‖₂.
- **The groups run along the input dimension.** In every output row, input columns 4g, 4g+1, 4g+2 and 4g+3 form a group: the columns of W in y = x Wᵀ, the dimension NVIDIA's 2:4 pattern runs along.
- In each group the 2 lowest scores are zeroed and the 2 highest kept. With a stable sort, on a tie the lower column is zeroed first.
- Every Qwen3-8B input dimension (4,096 and 12,288) is divisible by 4.
- No weight is updated.

**How statistics are gathered** (`sequential_wanda`).
- Block by block: each block's statistics are gathered with every earlier block already pruned, and that block's selected units are then converted.
- This experiment uses the cached-block-inputs path, as Study 2 did. The existing runner uses the original path.
- The two compute the same statistics with the same layer calls. A CPU test checks that they give identical 2:4 masks (`test_the_cached_path_gives_the_original_paths_2_of_4_masks`).

**How this experiment passes a selection.** It passes the chosen units themselves as the `order`, with the whole-pattern target 0.5. Exactly those units are converted; tested.

**What is not used.** `configs/qwen3_1.7b_nm.yaml` describes a search in which every candidate is materialised with `torch.sparse` semi-structured kernels and must not be slower than its parent. That search, the materialisation and any timing are not used here. Only the one-shot path is used.

## 4. Known-data checks (A2): done, both cards passed

Run on 2026-12-07 at `571220c` (clean tree) on card 0 (`GPU-fd9a22de…`) and card 1 (`GPU-b71feb2f…`), both RTX PRO 6000 Blackwell Max-Q. Records: `check/card-*/`, `dense/card-*.json`, summary `orders/orders.json` (`check`).

| check | card 0 | card 1 |
|---|---|---|
| dense answers equal the feasibility experiment's (`unstructured-feasibility/qwen3-8b/dense.npz`), every item | yes (0 of 9,927 differ) | yes (0 differ) |
| dense accuracy: STEM / Humanities / Social Sciences / Other | 65.50 / 63.90 / 79.90 / 71.79 % | same |
| dense C4 perplexity | 16.056 (= the feasibility experiment's) | 16.056 |
| **no unit selected:** the pruning path leaves every prunable weight bit-identical to dense | yes | yes |
| **no unit selected:** correctness, letter and all four log-probabilities equal the dense pass on every item | yes | yes |
| one 2:4 mask (Order D, seed 0, the 5 % level, 14 units): every group of 4 in every selected unit has exactly 2 zeros; no other unit has a zero; every masked weight is zero in the model | yes: 192,937,984 zeroed, as computed | yes |
| that mask's hash | `a6297e1b903688b1…` | the same |
| Order S, seeds 0, 1, 2 | computed | identical to card 0 for every seed |
| batches shrunk | 0 | 0 |

- **Between the cards,** dense correctness, letters and log-probabilities are bitwise identical (largest log-probability difference 0.0).
- **The test added** (`tests/test_nm_ladder.py`), on a toy Qwen3 with an untied output head:
  - for a selected unit, every group of 4 has exactly 2 zeros, and the kept weights equal the dense ones;
  - unselected units, the embeddings, the output head and the norms are bit-identical to the model before pruning;
  - with no unit selected, every weight and every logit is unchanged;
  - in layer 0, the kept weights are exactly the 2 highest |W| · ‖X‖ scores of each group of 4 input columns.
- **Timings,** both cards: dense scoring 232–238 s, pruning 104–105 s, perplexity 13 s, peak GPU memory 24.4 GB.
- **GPU time spent on Part A:** 0.58 hours (0.29 per card).

## 5. The ladder (A3)

**A level** is the share of prunable weights placed under 2:4: **5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80 and 100 %.**
- Each level is pruned from the dense weights.
- Units are whole, so a level takes the **smallest prefix of the order that reaches it**. The share actually achieved is recorded.
- The zeroed weights are exactly half of the weights under 2:4.

Achieved, each cell giving units / share of prunable weights under 2:4 / **zeroed share of all parameters**:

| level | Order S, seeds 0, 1 and 2 | Order D (every seed) |
|---|---|---|
| 5 % | 7 / 5.07 % / **2.15 %** | 14 / 5.56 % / **2.36 %** |
| 10 % | 24 / 10.02 % / **4.25 %** | 27 / 10.39 % / **4.40 %** |
| 15 % | 45 / 15.10 % / **6.40 %** | 40 / 15.22 % / **6.45 %** |
| 20 % | 62 / 20.05 % / **8.50 %** | 53 / 20.05 % / **8.50 %** |
| 25 % | 72 / 25.00 % / **10.60 %** | 63 / 25.00 % / **10.60 %** |
| 30 % | 88 / 30.19 % / **12.80 %** | 77 / 30.56 % / **12.96 %** |
| 40 % | 120 / 40.10 % / **17.00 %** | 103 / 40.22 % / **17.05 %** |
| 50 % | 136 / 50.54 % / **21.43 %** | 126 / 50.00 % / **21.20 %** |
| 60 % | 152 / 60.33 % / **25.58 %** | 153 / 60.39 % / **25.60 %** |
| 70 % | 173 / 70.17 % / **29.75 %** | 179 / 70.05 % / **29.70 %** |
| 80 % | 197 / 80.68 % / **34.21 %** | 203 / 80.56 % / **34.16 %** |
| 100 % | 252 / 100 % / **42.40 %** | 252 / 100 % / **42.40 %** |

- Source: `docs/nm_ladder_orders.json` (`orders.<order>.<seed>.levels`).
- **Order S's three seeds reach each level with the same number of units.** Their unit sets are identical at every level except 25 % and 50 %, where they differ by one or two units of the same size.

## 6. The two orders (A4)

Both orders are fixed before any level is scored. There is no search.

**Order S:** the existing N:M mode's order (§3), computed per calibration seed with that seed's windows (decision 1, §10).
- **It begins at the shallow end:**
  - the first units are the down and gate projections of blocks 1–4;
  - then the attention matrices of blocks 0–2;
  - up to the 30 % level, it uses only blocks 0–19.
- **Its last units** are the attention q and v matrices of blocks 32–35.

**Order D:** deepest block first.
- All seven matrices of a block go together, in the order q, k, v, o, gate, up, down (decision 2, §10), moving toward the first block.
- It does not depend on the seed.
- At 20 % it covers blocks 35–28, at 50 % blocks 35–18.

**The two orders are nearly disjoint at the low levels.** Order S (seed 0) and Order D share no unit up to the 30 % level, 2 units at 40 % and 18 at 50 %.

**The orders are frozen** in `docs/nm_ladder_orders.json`, SHA-256 `dbd2feeb454e9bab613cb236e3efc42bd92a0ae1e38615f018f4657b28df34fe` as written.
- It holds the A2 summary, every order and each level's achieved counts.
- It is committed with this plan.
- The ladder refuses to run unless the plan and this file are committed unchanged, and the file's content equals the run's `orders/orders.json`.

## 7. Attainability (A5)

**The reach** is the highest ladder level at which every category's paired loss is within 2.0 points of dense (point estimate), with every lower level also within 2.0 points. If the 5 % level is already over, the reach is 0.

| reading (by the reach level, §8) | ladder levels | zeroed share of all parameters, Order S / Order D |
|---|---|---|
| **GO:** reach at or above the 20 % level in at least two of three seeds | 20 % and above | from 8.50 % / 8.50 % (10.02 % of prunable weights zeroed) |
| **NO-GO:** reach below the 10 % level in at least two of three seeds | none, or 5 % | at most 2.15 % / 2.36 % |
| **MODEST:** anything else | 10 % or 15 % | 4.25–6.40 % / 4.40–6.45 % |

- **No rounding is needed.** Both thresholds, 20 % and 10 %, are levels on the ladder. "About 10 % of prunable weights zeroed" is the 20 % level: 10.02 % for either order.
- **All three readings are attainable.** The highest possible reach is the 100 % level, 42.40 % of all parameters.
- **With three seeds the reading is the median's.** "At or above the 20 % level in at least two of three seeds" is exactly "median reach ≥ 20 %", and "below the 10 % level in two of three" is "median < 10 %".
- **The references,** on the same 9,927 items:
  - uniform unstructured Wanda reached **25.43 %** of all parameters zeroed (unstructured feasibility);
  - MLP-channel removal reached **8.99 %** (allocation Part D).
  - On this ladder, 25.43 % lies between the 50 % and 60 % levels; matching it needs the 60 % level (25.58 % / 25.60 %).
  - 8.99 % lies between the 20 % and 25 % levels.
  - **So the GO line (8.50 %) is slightly below channel removal's reach.** A GO here means 2:4 is at least about as far-reaching as channel removal, not that it matches unstructured Wanda.

## 8. Part B: the ladder and the reading

**Runs:** Order S and Order D, each with calibration seeds 0, 1 and 2: six runs.
- Each level is scored 0-shot on the 9,927 items, paired with dense.
- **Stop rule:** each run is scored in ladder order until two levels past its reach.
  - Once a level exceeds 2 points, the run stops at reach + 2.
  - With a reach of 0, levels 5 % and 10 % are scored.
- **Run two levels of a run at once.** Under the stop rule the next two levels past the finished ones are always needed, so the two cards may score both concurrently. No level that the rule might not ask for is scored.
- **For description:** the 100 % level of seed 0 is always scored.
- **Shared evaluations:** the 100 % level selects every unit in either order, so for a seed it is one evaluation (`all-s<seed>-L100`), used by both orders (decision 3, §10).

**Recorded per level** (`evals/<id>/result.json`, `mask.json`, `items.npz`):
- the selected units and the achieved shares;
- the mask hash, with the 2:4 exactness and application checks;
- per category: the paired loss (lost − gained) / n, the items lost and gained, and the one-sided 95 % Clopper–Pearson union bounds (`population_bounds` at α = 0.05 each side, as the confirmation rule computes them; **description only, not a certificate**);
- dense and pruned accuracy;
- the worst category;
- C4 perplexity and its ratio to dense;
- the timings;
- the card;
- the commit, tree state and code hashes at the process's start.

**The reading, fixed now,** for the better order:
- **The better order** is the one with the higher median reach over the three seeds. If the medians tie, both orders give the same reading, because the reading depends only on the median.

| reading | rule |
|---|---|
| **GO** to a certified study on a fresh model | reach at or above the 20 % level in at least two of three seeds |
| **NO-GO** | reach below the 10 % level in at least two of three seeds |
| **MODEST** | anything else; noted only |

**Reported alongside, with no reading attached:**
- the other order's reaches;
- the per-category table for every scored level;
- which units each order selected at its reach;
- the comparison with the two reference points (§7);
- the 100 % level;
- perplexity;
- GPU hours per card.

**Budget.**
- An evaluation takes about 365 s of card time (prune 105 s, check about 5 s, score 237 s, perplexity 13 s, restore about 6 s).
- At most 69 evaluations can be asked for (six runs × 12 levels, less the 100 % level shared across orders): about 7.0 card-hours.
- With Part A's 0.58 hours and model loads, **the worst case is about 8 hours of 10.** Expected less, since each run stops two levels past its reach.

## 9. Outputs

All under `~/cap-prune-runs/nm-ladder/`:
- `dense/card-<uuid>.{json,npz}`;
- `check/card-<uuid>/` (`empty.json`, `orderS-s<seed>.json`, `mask.json`);
- `orders/orders.json`;
- `evals/<id>/{mask.json, result.json, items.npz}`;
- `analysis/analysis.{json,md}`;
- `gpu_time.jsonl`;
- `logs/`.

The report is `docs/nm_ladder_report.md`, marked EXPLORATORY at the top.

## 10. Decisions made without the user

The user's instruction of 2026-12-07: a question unanswered within 10 minutes is settled by the recommended option and recorded here. None of these touches sealed data or a recorded result. They were settled directly, without asking, because each was a choice the task left open rather than a disagreement.

1. **Order S is computed per seed,** with that seed's calibration windows, since the existing mode computes its order on its own calibration data. In the event the three seeds' orders differ only slightly (§5).
2. **Order D's order within a block** is q, k, v, o, gate, up, down, the order the code builds units in. It matters only for the block a level ends in.
3. **The 100 % level is one evaluation per seed,** shared by both orders, since both select every unit and the mask is then the same.
4. **The per-category bound** is `population_bounds` at α = 0.05 on each side, the one-sided 95 % Clopper–Pearson union bound of Study 2 and the confirmation rule.
5. **Two levels of one run may run at once** on the two cards, only when the stop rule certainly asks for both (§8).

## 11. Known in advance (the reading is not reopened for these)

- **The items are screening-pool items,** used before by the feasibility experiment and Part D. The reach is a point-estimate screen, not a certificate.
- **Social Sciences has only 1,254 items,** about 0.6–0.85 points of standard error on its paired loss. It is the likeliest category to cross 2 points by chance (as in the feasibility plan).
- **Two fixed orders, no search.** A better order may exist. The levels are coarse above 30 %.
- **Accuracy only.** No speed is measured, and no 2:4 kernel is run.
- **The GO line is low:** 8.50 % of all parameters zeroed, slightly below channel removal's 8.99 % reach (§7).
- **GPU hours are wall time** of each card's worker, load and idle time included. An abrupt shutdown loses up to 5 minutes of accounting.
