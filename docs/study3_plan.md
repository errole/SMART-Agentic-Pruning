# Study 3 plan: factual-QA confirmation of Study 2's certified levels (registered 2026-12-07)

**Status: CONFIRMATORY, pre-registered.**
* This file is committed and pushed before the sealed file is sealed and before any sealed item is read.
* **The registered commit is this file's commit.** Every confirmation invocation refuses unless HEAD is that commit, on a
  clean tree, with the registered config and code.
* **Any change after this commit is a dated amendment** (§12).
* **Study 2's records are never changed.**
  * [`study2_report.md`](study2_report.md) is not edited.
  * Nothing is written under `~/cap-prune-runs/study2/` or `confirmatory/`; Study 2's freeze list, calibration records and
    `claim.json` files are read only.
  * No MMLU `sealed/` folder is opened.

**Question.** Study 2 certified MMLU accuracy only. Do its certified models also keep their factual-QA accuracy, on
FreebaseQA items no model has seen?
* The exploratory runs ([`nm_generation_report.md`](nm_generation_report.md),
  [`study2_generation_report.md`](study2_generation_report.md)) say probably not: on 2,000 DEV items, every Study 2 run
  lost 2.40–5.30 points of FreebaseQA at its certified level. That was post hoc, on items already used.
* This study tests it on a sealed set, with a pre-registered rule.

**Code and records.**
* Code: `capprune/study3.py`, `configs/study3.yaml`, the `study3` command, and `tests/test_study3.py` (14 CPU tests).
* It reuses Study 2's code unchanged: masks (`study2_confirm.make_prune`), restore (`make_restore`), the bound
  (`population_regate.population_bounds`), the decision (`screen_confirm.iut_test`, `fixed_sequence`) and the exact test
  (`bounds`).
* Outputs: `~/cap-prune-runs/study3/`.

**Hard rules (the user's, 2026-12-07).**
* No package is installed, upgraded or removed.
* One card per model, pinned (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, one visible card). Two models may run at once, one per
  card; a model never spans both cards. The card is recorded.
* Resumable without re-scoring (§4).
* If a stop condition triggers or a deviation is needed: stop and report.

## 1. The sealed set

**Source:** `fqa_dev.jsonl`.
* It is FreebaseQA's `dev` split as `data/prepare.py` writes it: 3,994 items.
* SHA-256 `5c2e6676256db70e64dd90e8853adf98f24720727f2bd5645f07560534f84b50`, identical in all seven prepared data
  folders.
* Hash of its id list (sorted, newline-joined): `f2483081ea6f6cd912f2dfa60c14f589393959922cf9b229f035fde32950cc7e`.

**Never scored: proved from the run records** (`~/cap-prune-runs/study3/provenance/provenance.json`).
* **The scan.** 56,062 files (28.9 GB): the runs root, the machine's two other run folders, the clone and the project's
  code folders. No `sealed/` folder was entered (41 are listed).
* **No file holds a sealed item id.** An id is the prefix `FreebaseQA-dev-` followed by a digit. The scan looks for it in
  UTF-8, UTF-16 and UTF-32, inside zip, npz and checkpoint archives, SQLite caches and safetensors headers. The scanner
  was tested on planted ids first.
* The 661 FreebaseQA per-item records on the machine hold 0 sealed ids.
* **The only code path that can read the file** is the runner with `final_eval.split: dev`. The 52 runs so configured
  are all test-suite runs of a tiny smoke model on synthetic data (ids `syn-dev-N`).

**Shared questions: the whole file failed, so items are excluded** (the user's option B, 2026-12-07).
* **As found**, comparing questions after the scorer's normalisation:
  * 9 sealed questions equal questions in `fqa_final.jsonl`. Three of the matching eval items are in the DEV split the
    study2-generation run scored.
  * 1 equals a few-shot exemplar (`FreebaseQA-dev-0`).
  * 1 pair repeats within the file.
  * 26 sealed questions have token-set Jaccard ≥ 0.8 with an eval or exemplar question.
* **The rule** uses question text only and is fixed before anything is scored. Drop:
  1. a sealed question equal to, or with token-set Jaccard ≥ 0.8 with, a question of `fqa_final.jsonl` or an exemplar;
  2. a repeat of a question within the file (the lowest id is kept).
* **Dropped: 27 items**, id-list hash `cc022d92a168286362013a4a3e3f5c5bf9c872be858a70918b191cd3ab7c2858`:
  dev-0, 80, 176, 288, 616, 983, 992, 1108, 1544, 1619, 1891, 1892, 2131, 2171, 2366, 2469, 2543, 2863, 2906, 2990,
  3003, 3233, 3366, 3394, 3396, 3554, 3730 (each `FreebaseQA-dev-<n>`).
* **Retained: 3,967 items**, id-list hash `798e7ba363b728e28e356bcb383e350c1b3b19223d64d578b37bc17158080f6c`.
* **After the exclusion:** 0 questions shared with `fqa_final.jsonl`, 0 with the exemplars, 0 repeats. The largest
  token Jaccard with any eval or exemplar question is 0.786.

**Sealing** (`capprune study3 seal`, after this file is committed and pushed).
* The file's bytes are copied to `~/cap-prune-runs/study3/sealed/fqa_sealed.jsonl` and checked against the hash above.
* `registration.json` records:
  * this plan's commit and hash, and the config's hash;
  * the sealed file, its id lists and the exclusion;
  * the hashes of the provenance, attainability, dry run and critical-value records;
  * the full SHA-256 of every code file.
* Its SHA-256 is the **registration hash**, also written to `registration.sha256`.
* From then on only the confirmation reads the sealed copy, and it drops the 27 registered ids before anything is
  scored. The data folders' copies of `fqa_dev.jsonl` are read by nothing; they cannot be removed, because the prepared
  data's manifests pin them.

**Read once per model.**
* One invocation per model, at the registered commit on a clean tree.
* **Before the first row is read**, the first regenerated mask (seed 0, 5 %) must equal its frozen hash.
* **The read is logged** (`invocations.jsonl`: `items_read`).
* **A restart continues the same invocation.** It re-reads the file to score the remaining batches, logs a `resumed`
  event, and scores nothing that is already stored.
* After the `finished` event, that model's sealed set is never read again.

## 2. Models, masks, seeds and levels

Exactly Study 2's, from its freeze list (SHA-256 `3600b6449b23ebde…`):
* four models;
* calibration seeds 0, 1 and 2;
* 12 levels in ascending order: 5, 10, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35 and 40 % layer sparsity (positions
  1–12).

**Each mask is regenerated with Study 2's own code** (sequential Wanda, cached path, per output row, the floor count, the
seed's 128 C4 windows). It must equal its frozen hash before its level is scored. The per-row sparsity and the zeroing
of every masked weight are checked. The dense weights are restored between levels with Study 2's restore and its
bit-fingerprint check. Weight files, calibration records and parameter counts are checked against the freeze list.

**The MMLU claims** ([`study2_report.md`](study2_report.md) §1, checked against each run's `claim.json`):

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Qwen3-4B | 32.5 % (10) | 32.5 % (10) | 30 % (9) |
| Qwen3-8B | 32.5 % (10) | 32.5 % (10) | 30 % (9) |
| Qwen3-14B | 35 % (11) | 35 % (11) | 35 % (11) |
| Granite-3.3-8B-Instruct | 30 % (9) | 30 % (9) | 22.5 % (6) |

Position in brackets.

## 3. Scorer

Exactly the study2-generation run's:
* `eval/freebaseqa.py`, unchanged;
* 5 exemplars (`fqa_fewshot.jsonl`, SHA-256 `c3c6e9b8…`);
* greedy decoding, at most 24 new tokens; the first line is the answer;
* exact match after the scorer's normalisation;
* plain-text prompts with no chat template, Granite's included.

**The batch layout is the scorer's own,** fixed from the rows before scoring: ids in sorted order, then a stable sort by
prompt length (longest first), then batches of 32.
* Each batch is passed alone to the unchanged scorer, so its per-item results are stored as soon as it finishes.
* The dry run (§8) shows this reproduces the whole-list results exactly.
* If the scorer halves a batch after an out-of-memory error, the invocation stops.

## 4. The rule (per run)

**Outcomes** are paired with the dense model on the same card, in the same layout.

**The bound** is Study 2's one-sided 95 % Clopper–Pearson union bound on the paired loss:
* `population_bounds`, with α = 0.05 and no finite-pool correction;
* `screen_confirm.iut_test`, with one category.

**The ladder.**
* The 12 levels are tested in ascending order. A level passes if the upper bound on the loss is at most 3 points.
  Testing stops at the first failure.
* **FreebaseQA claim:** the last level passed (none if 5 % fails).
* **Joint claim:** the lower of the FreebaseQA claim and the run's MMLU claim.

**The harm test**, at the run's MMLU-certified level, which is scored even if the ladder stopped below it:
* **harm shown** if the one-sided 95 % lower bound on the loss exceeds 2 points.

**Scored on the sealed set, and nothing else:**
* dense;
* per run, the ladder's levels up to and including its first failure;
* the MMLU-certified level, if the ladder stopped below it.

## 5. Hypotheses (support criteria over the 12 runs)

| | hypothesis | support criterion |
|---|---|---|
| **F1** | the FreebaseQA claim is below the MMLU claim | in **every** run, the FreebaseQA claim's grid position is lower than the MMLU claim's |
| **F2** | Study 2's certified models lose factual-QA accuracy | harm shown in **at least 6 of the 12 runs**, covering **at least 3 of the 4 models** |

**Multiplicity.**
* Each run's ladder has family-wise error ≤ 0.05 within its fixed sequence.
* The 12 harm tests are not corrected against each other in the primary analysis.
* F1 and F2 are support criteria over the runs, not further tests (as Study 2's H1–H3).
* **The seeds are not independent replications.** They share the sealed items, and so do the four models.

**Secondary: Holm** across the 12 harm tests at family level 0.05.
* Each p-value is the smallest α at which the CP union lower bound exceeds 2 points.
* F2 is re-read with the Holm decisions.

## 6. Secondaries (description only)

* **S1, the exact score test v2** (Study 2's S1) in place of the CP bound in the ladder.
  * Critical value z*(3,967 items, 3 points, α 0.05) = −1.65253, certified (size ≤ 0.05 at every nuisance value).
  * The repository's exact test exists only for the non-inferiority direction (its limit must be positive), so there is
    no exact-test harm test.
* **S2, the ladder at a 2-point limit** (CP union bound).
* **S3, a relaxed scorer.** It accepts an answer when a normalised gold answer occurs as whole words in the normalised
  prediction. Reported: its ladder, harm test, F1 and F2.
* **S4: items lost and gained,** accuracy, the SE of the paired loss and both bounds, at every scored level.
* **S5: random halves.** 50 seeded draws of 1,983 items (floor(n / 2), without replacement): the claim and the harm test
  in each, and the share of draws in which F1 and F2 hold.
* **Censoring.** Only the levels in §4 are scored. A secondary ladder that passes the last scored level below 40 % is
  reported as "at least" that level. S2 is never censored, since it stops no later than the primary.

## 7. Attainability (step A, from the recorded DEV results)

**Method** (`~/cap-prune-runs/study3/attainability/attainability.json`):
* The study2-generation run's per-item DEV outcomes (2,000 items, the dense model and each run's MMLU-certified level)
  are treated as the population.
* The sealed set is drawn from them with replacement: 3,967 items, one draw shared by all 12 runs, which share the items.
* The rules are applied over 4,000 draws (seed 2026120802).
* **F1 is evaluated at the MMLU-certified level only:** a ladder that fails there has failed at or before it. So its
  probability is a lower bound.
* **Predictive (sensitivity):** a 2,000-item pseudo-population is drawn from DEV first, so DEV's own sampling error
  enters.

**The observed loss each run needs at 3,967 items,** with discordance at its DEV rate:

| run | MMLU claim | DEV loss | DEV discordance | needed for F1 (upper > 3) | needed for harm (lower > 2) | P(fails at the claim) | P(harm shown) | predictive: fails / harm |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B, 0 | 32.5 % | +5.20 | 10.8 % | > 1.61 | > 3.43 | 1.000 | 1.000 | 1.000 / 0.975 |
| Qwen3-4B, 1 | 32.5 % | +5.30 | 10.7 % | > 1.61 | > 3.43 | 1.000 | 1.000 | 1.000 / 0.984 |
| Qwen3-4B, 2 | 30 % | +4.70 | 9.7 % | > 1.69 | > 3.35 | 1.000 | 0.998 | 1.000 / 0.948 |
| Qwen3-8B, 0 | 32.5 % | +3.05 | 9.2 % | > 1.69 | > 3.35 | 0.998 | 0.297 | 0.944 / 0.372 |
| Qwen3-8B, 1 | 32.5 % | +2.95 | 8.8 % | > 1.74 | > 3.30 | 0.996 | 0.239 | 0.929 / 0.326 |
| Qwen3-8B, 2 | 30 % | +2.40 | 8.3 % | > 1.79 | > 3.25 | 0.918 | 0.028 | 0.782 / 0.142 |
| Qwen3-14B, 0 | 35 % | +4.55 | 11.6 % | > 1.56 | > 3.48 | 1.000 | 0.978 | 1.000 / 0.888 |
| Qwen3-14B, 1 | 35 % | +5.20 | 12.0 % | > 1.51 | > 3.53 | 1.000 | 0.999 | 1.000 / 0.970 |
| Qwen3-14B, 2 | 35 % | +4.45 | 11.3 % | > 1.56 | > 3.48 | 1.000 | 0.972 | 0.999 / 0.864 |
| Granite, 0 | 30 % | +4.30 | 12.3 % | > 1.51 | > 3.53 | 1.000 | 0.928 | 0.998 / 0.799 |
| Granite, 1 | 30 % | +4.25 | 12.7 % | > 1.51 | > 3.53 | 1.000 | 0.903 | 0.999 / 0.775 |
| Granite, 2 | 22.5 % | +2.95 | 8.1 % | > 1.79 | > 3.25 | 0.995 | 0.250 | 0.941 / 0.355 |

Losses are in points.

| | plug-in | predictive |
|---|---|---|
| **P(F1)**, a lower bound | **0.913** | 0.724 |
| **P(F2)** | **0.972** | 0.904 |

* F2's plug-in probability is above 0.5, so the study goes ahead (the user's step A).
* **F1's weakest run is Qwen3-8B seed 2:** its DEV loss at 30 %, +2.40, is close to what F1 needs.
* **F2 rests on Qwen3-4B, Qwen3-14B and Granite seeds 0 and 1:** 8 runs over 3 models. Harm in the Qwen3-8B runs and in
  Granite seed 2 is unlikely.
* **These are planning numbers, not claims.** The plug-in treats the DEV estimates as true, so it is optimistic near
  the limits. The sealed items come from another FreebaseQA split, so their difficulty may differ.

## 8. The dry run (step B, on known data)

**The full confirmation code ran on known data.** The same engine, layout, scorer calls and checks were applied to the
2,000 DEV items of `fqa_final.jsonl`, for Qwen3-4B on card 0, at `3e76cde` on a clean tree
(`~/cap-prune-runs/study3/dryrun/check.json`). No sealed item was read.
* **Determinism.** Two dense passes gave identical answers on all 2,000 items.
* **Reproduction.** Every per-item result that the study2-generation run also recorded is identical, prediction text and
  correctness:
  * dense, 2,000 items;
  * the three MMLU-certified levels: seeds 0 and 1 at 32.5 %, seed 2 at 30 %.

  So scoring batch by batch reproduces the whole-list results.
* **The pipeline.** 19 masks were regenerated, each equal to its frozen hash. 1,260 batches were scored, none twice. The
  log has one `items_read` event and one `finished` event.
* **The analysis** ran on these records (`dryrun/analysis/analysis.md`): claims re-derived from the stored outcomes, the
  Holm p-values, and S1–S5.
* **On DEV** (description only, known data):
  * every seed's ladder claims 17.5 % and fails at 20 %: losses +1.80, +1.60 and +1.80 points, upper bounds 3.30, 3.13
    and 3.33;
  * harm is shown at the MMLU-certified level in all three seeds: lower bounds 3.23, 3.34 and 2.82 points.
* **Time:** 0.89 GPU hours. A level took 164 s: 87 s for the mask and 77 s for FreebaseQA.

## 9. Order of work and GPU time

**After the user's go:**
* **Card 0:** Qwen3-4B, then Qwen3-14B.
* **Card 1:** Qwen3-8B, then Granite-3.3-8B-Instruct.

Qwen3-4B and Qwen3-8B start together; each card's second model starts when its first has finished. Each invocation
refuses a card that holds another Python process.

**Estimate.** Measured times come from the dry run (Qwen3-4B) and from the study2-generation run (the others), with the
FreebaseQA time scaled to 3,967 items:

| model | per level | 6 levels per run | 8 levels per run | 11 levels per run |
|---|---|---|---|---|
| Qwen3-4B | 239 s | 1.3 h | 1.7 h | 2.3 h |
| Qwen3-8B | 296 s | 1.6 h | 2.1 h | 2.8 h |
| Qwen3-14B | 429 s | 2.3 h | 3.0 h | 4.1 h |
| Granite-3.3-8B-Instruct | 325 s | 1.8 h | 2.3 h | 3.1 h |
| **total** | | **7.0 h** | **9.1 h** | **12.3 h** |

* **Levels per run** are the ladder up to its first failure, plus the MMLU-certified level if the ladder stopped below
  it.
* On DEV, Qwen3-4B needed 6 per run. The sealed set has about twice the items, so its bounds are tighter and the ladders
  may run further. **8 per run is the central estimate.**
* **Wall time with both cards:** about 4.7 h, between 3.6 and 6.4 h. Card 0 runs Qwen3-4B and Qwen3-14B; card 1 runs
  Qwen3-8B and Granite.

## 10. The report

`docs/study3_report.md`:
* the claims per run, F1, F2 and the Holm secondary;
* the secondaries, the deviations and the GPU hours;
* a plain statement of what Study 2's certificates do and do not cover.

Then: the results index via the tool, the full test suite, a push, a PR against main left unmerged, and a backup with
a verified checksum.

## 11. Stop conditions (stop and report)

* A regenerated mask differs from its frozen hash, is not the per-row sparsity, or is not applied.
* A weight file, calibration record or parameter count differs from the freeze list.
* The configured MMLU claims differ from Study 2's `claim.json`.
* The sealed file, its id lists, the exclusion list, the registration, the plan, the config or the code differs from
  its registered hash.
* HEAD is not the registered commit, or the tree is not clean.
* The scorer halves a batch after an out-of-memory error, or returns a different item set.
* The restored dense weights differ from the loaded ones.
* The batch layout differs from the first read's after a restart.
* Any deviation from this plan is needed.

## 12. Deviations that require a dated amendment

Any change to:
* the sealed set, its exclusion, or its reading rules;
* the models, masks, seeds, levels or their order;
* the scorer, the prompt format, decoding or the batch layout;
* the bound, α, the 3-point limit, the 2-point harm limit, or which levels are scored;
* F1, F2 or their criteria;
* the secondaries;
* running a model on more than one card or on other hardware without first reproducing its masks.

## 13. Decisions

**Made by the user (2026-12-07):**
* The design: the sealed file, the ladder, the harm test, F1, F2, the secondaries and the order of work.
* **Option B:** the exclusion of §1, after rule 1 failed on the whole file.

**Made without the user** (none touches sealed data or a recorded result):
1. **"Shares a question"** means equal after the scorer's normalisation. The overlap check also covers the five
   exemplars.
2. **The relaxed scorer (S3)** accepts a gold answer only as whole words: " gold " inside " prediction ", both
   normalised.
3. **The Holm p-value** inverts the CP union lower bound.
4. **S5 uses 50 draws,** as Study 2's S6.
5. **Secondary claims are censored at unscored levels,** since nothing else is scored.
6. **There is no exact-test harm test** (§6).
7. **The batch layout and per-batch scoring,** for resumability (§3). The dry run proves the results are unchanged.
8. **C4 perplexity is not computed on the sealed runs.** The mask hash is the identity check, as in Study 2's
   confirmation.
9. **Cards:** Qwen3-4B and Qwen3-14B on card 0, Qwen3-8B and Granite on card 1.
10. **Sealing order:** this plan is committed and pushed, then the file is copied and `registration.json` written. The
    registration hash is reported to the user before any sealed item is read.

## 14. What this is not, and what is known in advance

* **Not blind to the models.** Every model was scored on 2,000 FreebaseQA eval-split items in the exploratory runs,
  which also informed §7. The sealed items come from the dev split and share no question with the eval split after the
  exclusion.
* **Not a claim about MMLU.** Study 2's claims stand as recorded.
* **Not a memory or speed result.** Zeroed weights are still stored and multiplied.
* **FreebaseQA measures short factual recall,** one line scored by strict exact match; it is not long-form writing.
* **Shared items.** The models and seeds share the sealed items, so the 12 runs are not independent.
