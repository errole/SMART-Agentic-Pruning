# Study 2 plan (registered 2026-11-28)

**Status: REGISTERED.**
* This file is committed with every model's registration hash (§1):
  * before any new model is scored on anything (its admissibility test included);
  * before any sealed item of any model is read.
* It was drafted as `docs/study2_plan_DRAFT.md` (PR #13, groundwork in [`study2_groundwork.md`](study2_groundwork.md)).
* The decisions of 2026-11-28 (§12) are applied.
* **Any change after this commit is a dated amendment** (§11).

**Question.** How much training-free unstructured pruning survives per-domain certification? How does that depend on
model size, and on how sparsity is allocated across layers?

**Zeroed weights give no memory or speed gain on standard hardware.** They are still stored and multiplied. Every
"share" below is a count of zeroed weights, not a saving.

**Code.**
* `capprune/study2.py`, for the phases before confirmation (calibration, tokens, cost, freeze, freeze list) and the
  registered rules (arm A's matched checkpoints, H1 and H4).
* `capprune/pruning/wanda.py` (cached path), `capprune/pruning/reload.py`, `capprune/bounds.py` (exact test v2), and
  `capprune/study2_groundwork.py::bias_shift` (S7).
* Confirmation and the analysis are implemented after the freeze, to this plan, before any sealed item is read.

**Configs:** `configs/study2.yaml`, and one `configs/confirmatory_<model>.yaml` per model.

**Run files:** `~/cap-prune-runs/study2/` and `~/cap-prune-runs/confirmatory/<model>/`.

## 1. Models and registrations

| role | key | model | revision | split seed | registration (first 16 hex of SHA-256) |
|---|---|---|---|---|---|
| size ladder | `qwen3-4b` | Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` | 2026112801 | `fdc4a931532179be` (sealed 2026-11-28 at `3f26f64`) |
| size ladder | `qwen3-8b` | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | 2026112701 | `f96e8ef2739c316c` (sealed 2026-11-27; admissible) |
| size ladder | `qwen3-14b` | Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` | 2026112802 | `ce1acbf8cb59000b` (sealed 2026-11-28 at `3f26f64`) |
| second family | `granite-3.3-8b` | ibm-granite/granite-3.3-8b-instruct | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` | 2026112803 | `d3afea99366336ee` (sealed 2026-11-28 at `3f26f64`) |

**Full registration hashes (SHA-256 of `~/cap-prune-runs/confirmatory/<key>/registration.json`):**
* `qwen3-4b`: `fdc4a931532179beec5b9e914b41f17ba6d07f869bebfa9472378759090b82a9`
* `qwen3-8b`: `f96e8ef2739c316cba0c16626043d4f612e4d77106ac5074d32b8a68e4820a48`
* `qwen3-14b`: `ce1acbf8cb59000b1581c66c891a40bd4488f08e6ad1121d59655fa0785bdf06`
* `granite-3.3-8b`: `d3afea99366336ee245c72ef6358f7bfc3da33f0ab9077ca90d788a5419b6754`

**The sealed sets.** Each model has 13,100 confirmation items (STEM 3,600, Humanities 3,000, Social Sciences 3,000,
Other 3,500), with no shortfall. Its gate pool has 11,132 items, its probe 400 and its hold-out 800. Each model's sets
are drawn with its own split seed, so the sets differ between models.

**Pins and licences.**
* Weight files are pinned by SHA-256 in each model's confirmatory config. Every run verifies them.
* All four are post-trained releases, as Qwen3-8B is.
* All four are Apache-2.0 and not gated. Granite's snapshot has no LICENSE file; its model card declares Apache-2.0.
* Qwen3-4B and Qwen3-14B have tokenizer files identical to Qwen3-8B's, so their C4 windows are token-identical.

**Excluded from every claim:** Qwen3-1.7B, the development model, is exploratory only, because its items are seen.

**Admissibility, each model's first scoring.**
* Dense 0-shot accuracy on its gate pool must be ≥ 40 % overall and ≥ 30 % in every category.
* For the three new models it runs only after this file is committed. Qwen3-8B passed on 2026-11-27 (67.6 % overall).
* **A model that fails is replaced by amendment** before any of its runs.

**An additional model** may be added only by a dated amendment made before that model is scored on anything. It is
reported separately from H1–H3 and does not enter them.

**Memory.** One resident copy of the model, with the dense weights restored from disk between levels and a bit
checksum ([`study2_groundwork.md`](study2_groundwork.md) P2).

## 2. Data

Carried over from paper A unchanged:
* **Sources:** MMLU test and validation, and MMLU-CF validation, pinned by revision and SHA-256.
* **Deduplication:** 25,432 items.
* **Per-model confirmation sets:** STEM 3,600, Humanities 3,000, Social Sciences 3,000, Other 3,500 (13,100),
  stratified and seeded.
* **Sealing rules:** the confirmation rows live only in `sealed/`, and only the confirmation step reads them.
  * It refuses unless this file is committed with the model's registration hash and the freeze list (§3) verifies.

**Disclosure on Qwen3-8B (kept).** Its sealed set has never been read. But its screening pool was scored in the
EXPLORATORY feasibility study, dense and pruned at 11 levels on 9,927 items. That informed this design: the level grid
and the power estimates of §8. The design is not blind to that model.

## 3. Arm U: uniform one-shot Wanda (every model)

**Operator:** Wanda, unstructured, as published.
* |W| × ‖X‖₂, per output row.
* int(columns × s) weights pruned per row (`unstructured_count: floor`).
* Every linear of every block (q, k, v, o, gate, up, down); embeddings and the output head are not pruned.
* Sequential, no weight update.
* The cached-block-input path: its masks are identical to the original path's (checked by hash, groundwork P1, and
  again at the freeze).

**Levels:** 5, 10, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35 and 40 % layer sparsity, in this order.
* Each level is pruned from the dense weights.
* There is no screening: the order is fixed by the grid.
* **Level names use one decimal:** `s05.0`, `s17.5`, …, `s40.0`.

**Calibration seeds 0, 1 and 2** (change C), each 128 windows of 2,048 C4 train tokens.
* **Pool:** each model's prepared 256-window pool is continued with the same generator to 384 windows. The continued
  pool's first 256 windows must be byte-identical to the prepared pool; `study2 calibration` checks this.
* **Seed 0** keeps the feasibility windows: `calibration_indices(0, 128)` over the first 256.
* **Seeds 1 and 2:** the 256 windows outside seed 0, permuted with `default_rng([2026112810, 7919])`. Seed 1 takes the
  first 128 and seed 2 the next 128.
* **The three seeds' windows are disjoint.**
* If a model's continued pool did not reproduce its first 256 windows, that model would keep the earlier scheme
  (`calibration_indices(seed, 128)` over the 256-window pool, so the seeds overlap), and this would be reported.
* **Checked on 2026-11-28, before this registration,** for all four models: the continued pool reproduces the first
  256 windows byte for byte, the three seeds are disjoint, and Qwen3-8B's seed 0 equals the feasibility windows.
  (`~/cap-prune-runs/study2/<key>/calibration/calibration.json`.)
* The 384-window pools are the same for the three Qwen models (pool SHA-256 `6cbcd28ea60040c4…`; Granite
  `c00b68a126c7f86e…`).
* **Consequence for Qwen3-8B:** seed 0 must reproduce the feasibility run's mask hashes at the shared levels (5, 10,
  15, 20, 25, 30, 35 and 40 %). This is checked at the freeze.

**The seeds are not independent replications** (change D). Within a model they share the sealed set. They differ only
in their calibration windows.

**Freeze.** Before any sealed item is read:
* every level of every seed of every model is pruned;
* its mask hash, zeroed count, achieved layer sparsity and share of all parameters, and its C4 validation perplexity,
  are written;
* the freeze list of all models is written and hashed (`study2 freeze` and `study2 freeze-list`).

Also at the freeze:
* one level per model (seed 0, 5 %) is generated twice, and the hashes must agree;
* at confirmation, every regenerated mask must equal its frozen hash, or the level is not scored.

**Stored per scored item:** dense and pruned correctness, and **the four answer-letter log-probabilities** of both.

## 4. Arm A: agent-allocated sparsity (Qwen3-8B only; CONDITIONAL)

**Condition.** Arm A runs after the core study, and only if the user has supplied a paid API key for
`gemini-3-flash-preview` before the core confirmation starts.
* Otherwise it is recorded as **"not run"**, and H4 as **"not evaluated"**.
* If the controller model is unavailable or changes during the arm, the arm stops and is reported **incomplete**. "Changes"
  means the model version string of any response differs from the first. **No other controller is substituted.**

**Before arm A starts:**
* every controller request and response is logged, verbatim with token counts and the model version string;
* the API cost is estimated from the token counts of the registered prompt format;
* the user approves a **spend cap**, and the arm stops before a request would exceed it.

**The loop:** the base paper's loop as implemented by `paper_agent` ([`study2_groundwork.md`](study2_groundwork.md) P7).
* Per-linear increments δ ∈ [0.01, 0.15], chosen by the controller at temperature 0.5 from z-scored Wanda and gradient
  profiles.
* Activations every iteration (16 windows); gradients every third iteration (8 windows).
* Per-row Wanda, cumulative masks, with the floor count.
* A perplexity rollback against the parent at τ = 0.15 on C4 validation (32 × 2,048).
* History window 1.
* A 50 % target, the agent's stop flag, at most 40 iterations, patience 10.
* Seeds 0, 1 and 2 use the calibration windows of §3. The controller is sampled.

**Freeze.** Each seed's accepted checkpoints, with their mask hashes and shares, are frozen before any sealed item is
read.

**Matched testing** (change A).
* **Uniform shares.** u_k is the zeroed share of all parameters of grid level k under uniform pruning on Qwen3-8B (§7
  table).
* **Matched checkpoint.** For seed s and grid position k, arm A's matched checkpoint is its accepted checkpoint with the
  largest share ≤ u_k. On equal shares the earlier checkpoint is taken. A position with no such checkpoint has none.
* **Collapsing duplicates.** A checkpoint that is the match of several positions is tested once and carries the
  **lowest** of those positions. So a checkpoint at position k has a share in (u_{k−1}, u_k]: more than uniform pruning
  at the position below (`study2.matched_checkpoints`).
* **The fixed sequence** runs over the distinct matched checkpoints in ascending order, with the §5 rule. Arm A's claim
  is the grid position of the last passing checkpoint (0 if none).
* **Description only:** every other accepted checkpoint is scored, and enters no claim.

## 5. Confirmation: paper A's rule, unchanged

**Per run, a fixed sequence** (arm U: the 12 levels in ascending order; arm A: its matched checkpoints in ascending
order).
* **Each test:** the pruned model against the dense model on the sealed 13,100 items. It is 0-shot, in identical
  batches (100 per batch, question order seed 2026, a 32,768-token budget, any out-of-memory shrink applied to both).
* **Bound:** per category, the Clopper–Pearson union bound on the lost and gained counts, with no finite-pool
  correction.
* **Decision:** the IUT across the four categories at α = 0.05. It passes only if every category's one-sided 95 % upper
  bound is ≤ 3 points.
* **Stop:** at the first failure. The claim is the last passing level, or the last passing matched checkpoint.

**Every level and checkpoint is also scored, for description only.** Simultaneous Bonferroni bounds are reported for
every tested one.

**Reading the sealed set.** Each model's sealed set is read once, by one confirmation invocation, after its freeze
list verifies.

**Multiplicity.** Each run's claim has a family-wise error ≤ 0.05 within its own sequence. Runs, seeds, models and arms
are not corrected against each other. H1–H4 are support criteria over those claims, not further tests.

## 6. Endpoints

**Primary:** the **certified zeroed share of all parameters** per run. That is the zeroed weights of the claimed level
or checkpoint divided by all model parameters (embeddings and head included); 0 if nothing is claimed.

**Registered secondaries:**
* **S1, the fixed exact test's claim.**
  * The exact score test with grid v2 ([`bound_development_plan.md`](bound_development_plan.md) §8, note of
    2026-11-27; size proved ≤ 0.05) replaces the CP union bound in the same IUT and fixed sequence.
  * Labelled "secondary bound; method development".
* **S2, the claim at a 2-point limit** (CP union).
* **S3, 5-shot MMLU accuracy** of the dense model and of each run's claimed level, on all 13,100 sealed items, with
  the scorer's 5-shot prompt.
  * Each item gets up to 5 exemplars from MMLU dev of its own subject. There are fewer only when the prompt would exceed
    2,048 tokens.
  * **Most MMLU-CF items get none:** MMLU-CF's subject names (biology, business, …) match no MMLU dev subject. On
    Qwen3-8B's screening pool, 4,538 of its 5,005 MMLU-CF items have 0 exemplars and 467 have 5.
  * So S3 is 5-shot for MMLU items and mostly 0-shot for MMLU-CF items. It is reported overall and separately for the
    MMLU and the MMLU-CF items.
* **S4, C4 validation perplexity relative to dense,** at the claimed level and at the first failing level. It is
  measured at every level at the freeze.
* **S5, paired disagreement per level:** lost + gained, per category.
* **S6, certified share against confirmation sample size:** the claim recomputed on seeded subsamples of each sealed
  set at 0.5× and 0.25× the category sizes, 50 draws each, as in paper A's S4.
* **S7, letter-preference decomposition** (change B; descriptive).
  * At every level of every run, each category's paired loss is split into two parts:
    * the part explained by a shift in answer-letter preference;
    * the remainder.
  * **Method (groundwork P5):**
    * a constant letter bias (b_D = 0) is added to the dense model's stored four letter log-probabilities;
    * it is fitted by least squares, weighted by n, to the pruned model's accuracy on the items of each correct
      letter in that category (grid 0.25 on [−3, 3], refined to 0.05; `study2_groundwork.bias_shift`);
    * the explained part is that bias-only model's paired loss, and the remainder is the observed loss minus it.
  * The pruned model's own predicted-letter distribution, now stored, is reported beside it.

## 7. Hypotheses, support criteria and best attainable outcomes

**Accounting.** The zeroed share of all parameters at each level, from the pinned configs (meta device, no weights;
groundwork ⟨`accounting.json`⟩):

| level | Qwen3-4B | Qwen3-8B (u_k) | Qwen3-14B | Granite-3.3-8B-Instruct |
|---|---|---|---|---|
| (prunable share) | 0.9033 | 0.8480 | 0.8946 | 0.9753 |
| 5 % | 4.51 % | 4.23 % | 4.47 % | 4.86 % |
| 10 % | 9.03 % | 8.47 % | 8.95 % | 9.74 % |
| 15 % | 13.55 % | 12.71 % | 13.42 % | 14.62 % |
| 17.5 % | 15.80 % | 14.83 % | 15.66 % | 17.05 % |
| 20 % | 18.06 % | 16.96 % | 17.89 % | 19.50 % |
| 22.5 % | 20.32 % | 19.07 % | 20.13 % | 21.93 % |
| 25 % | 22.58 % | 21.20 % | 22.37 % | 24.38 % |
| 27.5 % | 24.84 % | 23.31 % | 24.60 % | 26.81 % |
| 30 % | 27.09 % | 25.43 % | 26.84 % | 29.25 % |
| 32.5 % | 29.35 % | 27.56 % | 29.07 % | 31.69 % |
| 35 % | 31.61 % | 29.67 % | 31.31 % | 34.13 % |
| 40 % | 36.13 % | 33.91 % | 35.78 % | 39.01 % |

The claimed level of a run is its last passing grid level (0 if none).

| | hypothesis | support criterion | best attainable outcome |
|---|---|---|---|
| **H1** size (levels) | the certified layer-sparsity level grows with size | in **every** seed s: level₄(s) ≤ level₈(s) ≤ level₁₄(s) and level₁₄(s) > level₄(s) | **attainable**: for example 4B at 35 %, 8B and 14B at 40 % in every seed. It cannot be supported if 4B claims the top level (40 %) in any seed, since 14B cannot then be strictly higher. Shares stay the reported primary endpoint. |
| **H2** replication check | Qwen3-8B certifies at least the 20 % level in all three seeds. **This replicates, on sealed data, a result already seen on that model's screening pool** (§2): it checks the feasibility result, it is not a new finding. | every seed's claim ≥ 20 % | attainable; the best is 40 % (33.91 %) in every seed |
| **H3** transfer | the second-family model (Granite-3.3-8B-Instruct) certifies at least the 15 % level in all three seeds | every seed's claim ≥ 15 % | attainable; the best is 40 % (39.01 %). The 15 % level is 14.62 % of all its parameters. |
| **H4** allocation (only if arm A runs) | arm A's claimed grid position is strictly higher than arm U's for the same seed | in at least 2 of the 3 seeds: position_A(s) > position_U(s) | **attainable** if arm U claims below position 12 (40 %) in at least two seeds, and arm A then certifies a matched checkpoint at a higher position. The best is position 12 for arm A in every seed, which needs an accepted checkpoint with a share in (29.67 %, 33.91 %]. **It cannot be supported in a seed where arm U claims position 12**, or where arm A has no accepted checkpoint above u at arm U's position. **Not evaluated** if arm A does not run. |

## 8. Expected power, from the feasibility estimates

These are planning numbers, not claims (⟨`~/cap-prune-runs/study2-groundwork/power.json`⟩).
* **Method:** the EXPLORATORY feasibility per-item outcomes are resampled to the confirmation sizes, and the §5 rule is
  applied (4,000 replicates).
* **Plug-in:** the feasibility estimates are treated as true rates, so the numbers are optimistic near the boundary.
* **Missing levels:** levels the feasibility study did not run (17.5, 22.5, 27.5, 32.5 %) lie between their
  neighbours.

**Qwen3-8B.** P(certified through the level) for one seed:

| bound | 5 % | 10 % | 15 % | 20 % | 25 % | 30 % | 35 % | 40 % |
|---|---|---|---|---|---|---|---|---|
| CP union (primary) | 1.000 | 1.000 | 1.000 | 1.000 | 0.786 | 0.183 | 0.011 | 0.000 |
| exact score v2 (S1) | 1.000 | 1.000 | 1.000 | 1.000 | 0.970 | 0.671 | 0.238 | 0.002 |

* The likeliest primary claim is 25 % (21.2 % of all parameters). H2's plug-in probability is about 1 in every seed.
* The seeds share the sealed set, so their outcomes are positively dependent. Their joint probability lies between P³
  and P.

**Qwen3-1.7B** (exploratory; a bracket for small models): P(through 10 %) = 1.000 and P(through 15 %) ≈ 0.

**Qwen3-4B, Qwen3-14B and Granite: no data.** H1 and H3 have no power estimate.

## 9. GPU time (core study; arm A separately)

**S3 runs on all 13,100 items.** Its tokens were counted first, without scoring:
* with the scorer's own encoding;
* on each model's screening and gate pools;
* the sealed totals come from the registered per-category, per-source composition (`study2 tokens`; the sealed set is
  not read).

**The cap.** If the core study's total exceeds 45 GPU hours (`study2 cost`), the study stops and the user decides.

**Counted on 2026-11-28 before this registration** (`~/cap-prune-runs/study2/tokens.json`, `cost.json`):
* mean prompt length about 105 tokens at 0-shot and about 460 at 5-shot (Qwen tokenizer);
* about 123 and 526 tokens with Granite's.

**How the time is estimated.** Scoring time is tokens × seconds per token.
* The rate is the identical-batch scorer's on Qwen3-8B in the feasibility run: 232 µs per token, 0-shot.
* Other models are scaled by prunable parameters until their admissibility test measures their speed.
* Pruning, restore and perplexity times are the groundwork's until the freeze measures them.

| model | sealed tokens, 0-shot | sealed tokens, 5-shot (S3) | dense 0-shot | 3 seeds × 12 levels | S3 (dense + 3 claims) | total |
|---|---|---|---|---|---|---|
| Qwen3-4B | 1.30 M | 5.73 M | 3 min | 2.3 h | 0.8 h | **3.2 h** |
| Qwen3-8B | 1.30 M | 5.76 M | 5 min | 4.3 h | 1.5 h | **5.9 h** |
| Qwen3-14B | 1.30 M | 5.75 M | 10 min | 8.2 h | 2.8 h | **11.3 h** |
| Granite-3.3-8B-Instruct | 1.52 M | 6.60 M | 7 min | 5.5 h | 2.0 h | **7.7 h** |
| **core study** | | | | | | **≈ 28 h, within the 45-hour cap** |

**The estimate is redone** with the measured admissibility rates and freeze times, and reported before confirmation.
If it exceeds 45 hours, the study stops and the user decides.

**Arm A** (Qwen3-8B, 3 seeds): about 7.5–12 h of GPU, plus 1–3 h of controller waiting and the API cost under the
approved cap. The API cost is estimated from token counts before arm A starts (§4).

## 10. Carried over from paper A unchanged

* **Data:** the sources, revisions, file hashes, deduplication, the confirmation-set sizes and stratification, and the
  sealing code and rules.
* **Admissibility:** the test and its thresholds.
* **Plan order:** the plan is committed with every registration hash before a new model is scored and before any
  sealed item is read.
* **Scoring:** 0-shot letter log-probabilities, identical dense and candidate batches, and the score cache.
* **The confirmation rule:** the CP union bound, the per-category IUT, 3 points, α = 0.05, the fixed sequence, and
  freeze-before-read.
* **Description:** every level or checkpoint scored; simultaneous Bonferroni bounds.
* **The perplexity gate of arm A:** C4 validation, 32 × 2,048, τ = 0.15 against the parent (paper A's arm (a)).

## 11. Deviations that require a dated amendment

* **Any change to:**
  * a model, a revision or a weight hash;
  * a split seed, a sealed set or a registration;
  * the confirmation sizes;
  * the admissibility thresholds.
* **Replacing a model** that fails admissibility or cannot be loaded (stop and ask), or **adding a model** (§1).
* **The operator:** the count rule, the eligible linears, the per-row Wanda definition, sequential order, the
  calibration pools, windows or seeds. Also the cached path producing a mask that differs from the original path's.
* **The level grid or its order.** Regenerating a level whose mask hash differs from the freeze list is refused, not
  amended.
* **The confirmation rule:** bound, limit, α, IUT, fixed sequence, or reading sealed items before the freeze list
  verifies.
* **The primary endpoint,** its denominator, a hypothesis, or a support criterion.
* **Arm A:**
  * its condition (§4), the controller model or its settings, the prompt, the target, the iteration cap or the
    rollback rule;
  * the matched-testing rule;
  * substituting a controller;
  * running it without the key or the approved cap.
* **Scoring:** shots, prompt format, batch layout, budget, or dropping the stored log-probabilities.
* **Running a secondary on a subset.**
* **Moving to other hardware or library versions** without first reproducing the freeze list's mask hashes.

## 12. Decisions recorded 2026-11-28 (the user, on the draft's §12)

1. **H1 is stated on the certified layer-sparsity level:** level(4B) ≤ level(8B) ≤ level(14B) and level(14B) >
   level(4B), in all three seeds. Shares stay the reported primary endpoint.
2. **Second family:** Granite-3.3-8B-Instruct at the revision checked in groundwork P6. Further models only by a dated
   amendment before they are scored, and reported separately from H1–H3.
3. **Arm A is CONDITIONAL** on a paid API key supplied before the core confirmation starts. Otherwise it is "not run"
   and H4 "not evaluated".
   * A controller that becomes unavailable or changes stops the arm, which is then reported incomplete. There is no
     substitute.
   * All requests and responses are logged.
   * The cost is estimated from token counts, under a spend cap the user approves.
4. **S3 runs on all 13,100 items.** Tokens are counted first without scoring. Above 45 GPU hours for the core study,
   stop and ask.
5. **The Qwen3-8B disclosure is kept.** H2 is relabelled a replication check of a result already seen on that model's
   screening pool.
6. **Level names use one decimal.**

Also:
* H3 reads "the second-family model certifies at least the 15 % level in all three seeds".
* **Design changes:**
  * A: arm A's matched testing (§4);
  * B: S7 (§6);
  * C: calibration seeds (§3);
  * D: the seeds share each model's sealed set and are not independent replications (§3).

## 13. What this is not

* It is not a claim about any model until confirmation has run.
* The exploratory feasibility results it uses (§2, §8) are not confirmatory.
* Zeroed weights give no memory or speed gain on standard hardware.
