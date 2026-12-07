# Study 3: factual-QA confirmation of Study 2's certified levels: report (2026-12-07)

**Status: CONFIRMATORY, pre-registered. F1 and F2 are both supported.**
* **Plan:** [`study3_plan.md`](study3_plan.md), registered at `4e94b8d` (2026-12-07) and unchanged. Registration
  SHA-256 `2225ce0e74416d3d3854f3e9c809cfef1f822628c43430522ea6afed3c4dc69e`.
* **Sealed set:** FreebaseQA `fqa_dev.jsonl`, 3,967 items after the registered exclusion (plan §1). Each model read it
  once, in one invocation, on a clean tree at `4e94b8d`.
* **Study 2's records are unchanged.** [`study2_report.md`](study2_report.md) was not edited. No MMLU `sealed/` folder
  was opened, and nothing was written under `~/cap-prune-runs/study2/` or `confirmatory/`.
* **No deviation from the plan, and no amendment.** No worker restarted.
* **Zeroed weights give no memory or speed gain on standard hardware.** Every "share" below is a count of zeroed
  weights.

**Question.** Study 2 certified MMLU accuracy. Do its certified models keep their accuracy on closed-book factual
questions, where the model writes the answer? Study 3 runs Study 2's own rule on FreebaseQA:
* **Models, masks, seeds and levels:** Study 2's four models, three calibration seeds each, and the 12 frozen masks
  per run. Every regenerated mask equalled its frozen hash before it was scored.
* **Scorer:** the repository's FreebaseQA scorer, unchanged. Plain-text prompts with the fixed few-shot exemplars,
  greedy decoding, at most 24 new tokens, exact match after normalisation.
* **Bound:** Study 2's one-sided 95 % Clopper–Pearson union bound on the paired loss against dense.
* **Ladder:** the 12 levels in ascending order, each passing if the upper bound is at most 3 points, stopping at the
  first failure. **FreebaseQA claim** = the last level passed. **Joint claim** = the lower of that and the MMLU claim.
* **Harm test:** at the run's MMLU-certified level, "harm shown" if the lower bound on the loss exceeds 2 points.

**Sources.** Paths are relative to `~/cap-prune-runs/study3/`:

| key | file |
|---|---|
| ⟨analysis⟩ | `analysis/analysis.json` (rendered as `analysis/analysis.md`) |
| ⟨level⟩ | `confirm/<model>/runs/seed<s>/<level>/result.json`, `outcomes.json` |
| ⟨claim⟩ | `confirm/<model>/runs/seed<s>/claim.json` |
| ⟨model⟩ | `confirm/<model>/{confirm.json, dense.json, invocations.jsonl, process_time.jsonl}` |
| ⟨driver⟩ | `confirm/driver.log`, `confirm/<model>.log` |
| ⟨reg⟩ | `registration.json`, `registration.sha256`, `provenance/provenance.json` |
| ⟨S2⟩ | [`study2_report.md`](study2_report.md) §1 (MMLU claims and shares) |

* `analysis/analysis.json` was written by `capprune study3 analyze` at `4e94b8d` on a clean tree (2026-12-07 17:40).
  SHA-256 `e2f47115…`; `analysis.md` `2ff0299d…`.
* The analysis re-derives every claim and harm test from the stored per-item outcomes, and stops if any differs from
  the recorded one. All 12 claims and all 12 harm tests were reproduced.

## 1. Claims per run

The claimed layer-sparsity level, with its share of all parameters in brackets ⟨analysis⟩ ⟨S2⟩:

| model | seed | FreebaseQA claim | first failure (upper bound) | MMLU claim | joint claim | positions below MMLU |
|---|---|---|---|---|---|---|
| Qwen3-4B | 0 | **22.5 %** (20.32 %) | 25 % (+3.93) | 32.5 % (29.35 %) | 22.5 % | 4 |
| Qwen3-4B | 1 | **20 %** (18.06 %) | 22.5 % (+3.005) | 32.5 % (29.35 %) | 20 % | 5 |
| Qwen3-4B | 2 | **20 %** (18.06 %) | 22.5 % (+3.10) | 30 % (27.09 %) | 20 % | 4 |
| Qwen3-8B | 0 | **25 %** (21.20 %) | 27.5 % (+3.56) | 32.5 % (27.56 %) | 25 % | 3 |
| Qwen3-8B | 1 | **25 %** (21.20 %) | 27.5 % (+3.44) | 32.5 % (27.56 %) | 25 % | 3 |
| Qwen3-8B | 2 | **25 %** (21.20 %) | 27.5 % (+3.81) | 30 % (25.43 %) | 25 % | 2 |
| Qwen3-14B | 0 | **22.5 %** (20.13 %) | 25 % (+3.50) | 35 % (31.31 %) | 22.5 % | 5 |
| Qwen3-14B | 1 | **22.5 %** (20.13 %) | 25 % (+3.25) | 35 % (31.31 %) | 22.5 % | 5 |
| Qwen3-14B | 2 | **22.5 %** (20.13 %) | 25 % (+3.17) | 35 % (31.31 %) | 22.5 % | 5 |
| Granite-3.3-8B-Instruct | 0 | **20 %** (19.50 %) | 22.5 % (+3.42) | 30 % (29.25 %) | 20 % | 4 |
| Granite-3.3-8B-Instruct | 1 | **20 %** (19.50 %) | 22.5 % (+3.66) | 30 % (29.25 %) | 20 % | 4 |
| Granite-3.3-8B-Instruct | 2 | **20 %** (19.50 %) | 22.5 % (+3.56) | 22.5 % (21.93 %) | 20 % | 1 |

* **Every joint claim is the FreebaseQA claim:** 20–25 % layer sparsity, 18.06–21.20 % of all parameters. The MMLU
  claims are 22.5–35 %, 21.93–31.31 % of all parameters.
* **Every first failure is a clear failure but one.** Qwen3-4B seed 1 failed at 22.5 % with an upper bound of 3.005
  points (161 lost, 85 gained of 3,967). Every other first failure is at +3.10 or above.
* **The last passed level's upper bound** is +2.17 to +2.95 points ⟨analysis⟩ (§S4).
* **The positions column** counts grid levels between the two claims. Granite seed 2 is the closest: its FreebaseQA claim
  is one level below its MMLU claim, and its MMLU-certified level (22.5 %) is its FreebaseQA first failure.

**Simultaneous coverage of the joint claim.** Each claim has its own error bound of 5 %: the MMLU ladder controls its
own, and the FreebaseQA ladder controls its own. The statement that both hold at the joint level therefore has
confidence at least 90 % (the union bound), not 95 %. The plan defines the joint claim and does not state its
coverage; this note is added here, and changes no result.

## 2. Harm at the MMLU-certified level

The paired FreebaseQA loss in points at the run's MMLU-certified level, with its one-sided 95 % CP union bounds
⟨analysis⟩ ⟨level⟩:

| model | seed | level | loss | lost / gained | changed | lower | upper | harm shown | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0 | 32.5 % | +4.84 | 306 / 114 | 10.59 % | +3.46 | +6.21 | **yes** | 4.9e-05 | 3.4e-04 |
| Qwen3-4B | 1 | 32.5 % | +5.19 | 326 / 120 | 11.24 % | +3.78 | +6.60 | **yes** | 8.9e-06 | 8.0e-05 |
| Qwen3-4B | 2 | 30 % | +4.74 | 284 / 96 | 9.58 % | +3.43 | +6.04 | **yes** | 3.7e-05 | 3.0e-04 |
| Qwen3-8B | 0 | 32.5 % | +3.50 | 255 / 116 | 9.35 % | +2.19 | +4.81 | **yes** | 0.025 | 0.074 |
| Qwen3-8B | 1 | 32.5 % | +4.03 | 279 / 119 | 10.03 % | +2.68 | +5.38 | **yes** | 0.0031 | 0.016 |
| Qwen3-8B | 2 | 30 % | +3.15 | 228 / 103 | 8.34 % | +1.90 | +4.39 | no | 0.071 | 0.14 |
| Qwen3-14B | 0 | 35 % | +5.67 | 334 / 109 | 11.17 % | +4.27 | +7.07 | **yes** | 2.5e-07 | 2.5e-06 |
| Qwen3-14B | 1 | 35 % | +5.97 | 349 / 112 | 11.62 % | +4.55 | +7.39 | **yes** | 4.1e-08 | 4.9e-07 |
| Qwen3-14B | 2 | 35 % | +5.80 | 340 / 110 | 11.34 % | +4.39 | +7.20 | **yes** | 1.2e-07 | 1.3e-06 |
| Granite-3.3-8B-Instruct | 0 | 30 % | +4.06 | 309 / 148 | 11.52 % | +2.61 | +5.50 | **yes** | 0.0053 | 0.021 |
| Granite-3.3-8B-Instruct | 1 | 30 % | +4.56 | 332 / 151 | 12.18 % | +3.08 | +6.04 | **yes** | 6.8e-04 | 0.0041 |
| Granite-3.3-8B-Instruct | 2 | 22.5 % | +2.34 | 202 / 109 | 7.84 % | +1.12 | +3.56 | no | 0.60 | 0.60 |

* **"Changed"** is the share of the 3,967 items whose correctness differs from dense.
* **p** is the smallest α at which the lower bound exceeds 2 points. **Holm p** is Holm's adjustment across the 12 tests.
* **The two runs without harm shown** have the lowest MMLU claims of their models (Qwen3-8B seed 2 at 30 %, Granite
  seed 2 at 22.5 %). Their losses are still positive: the 95 % intervals are +1.90 to +4.39 and +1.12 to +3.56 points.
* **Granite seed 2's harm level is a ladder level.** Its MMLU-certified level, 22.5 %, is the ladder's first failure, so
  it was scored once and used for both.

## 3. Hypotheses

| | support criterion | result | count |
|---|---|---|---|
| **F1** | in every run, the FreebaseQA claim is below the MMLU claim | **supported** | 12 of 12 runs |
| **F2** | harm shown in at least 6 of 12 runs, covering at least 3 of 4 models | **supported** | 10 runs; all 4 models |
| Holm (secondary) | F2 re-read with the Holm decisions at family level 0.05 | supported | 9 runs; all 4 models |

* **F1.** The FreebaseQA claim is 1 to 5 grid levels below the MMLU claim, and 2 or more in 11 of 12 runs.
* **F2.** Harm is shown in all 3 Qwen3-4B and Qwen3-14B runs, 2 Qwen3-8B runs and 2 Granite runs.
* **Holm.** Qwen3-8B seed 0 (Holm p 0.074) is no longer rejected. Nine runs over all four models remain, so F2 still
  holds.
* **The 12 runs are not independent.** They share the sealed items, and the seeds differ only in calibration windows
  (plan §5).

## 4. Secondaries (description only)

**S1, the exact score test v2** in place of the CP bound in the ladder (z* = −1.65253 at 3,967 items, certified). Only
the primary's levels were scored, so a v2 ladder that passes the last scored level is censored and reported as "at
least" that level (plan §6).

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Qwen3-4B | 22.5 % | ≥ 22.5 % | ≥ 22.5 % |
| Qwen3-8B | 25 % | ≥ 27.5 % | 25 % |
| Qwen3-14B | 22.5 % | ≥ 25 % | ≥ 25 % |
| Granite-3.3-8B-Instruct | ≥ 22.5 % | 20 % | 20 % |

* **v2 is never below the CP claim.** In the 6 uncensored runs it equals the CP claim. In the other 6 it also passes
  the CP ladder's first failure, the last scored level, so it is at least one level higher and censored there.
* **F1 under S1:** the six uncensored runs are below their MMLU claim. The six censored runs are undetermined, because
  no level above the CP ladder's first failure was scored.

**S2, a 2-point ladder limit** (CP union bound). Claims are 15 % (Qwen3-4B seeds 0 and 1; Granite all seeds), 17.5 %
(Qwen3-4B seed 2; Qwen3-14B seeds 0 and 2), 20 % (Qwen3-8B seed 2; Qwen3-14B seed 1) and 22.5 % (Qwen3-8B seeds 0 and
1). Every S2 claim is below the MMLU claim.

**S3, a relaxed scorer** that accepts an answer containing a normalised gold answer as whole words. Dense accuracy
rises by 1.06–1.79 points (§5).
* **Ladder:** the relaxed claims are 20 % (Qwen3-4B seeds 1 and 2; Granite all seeds), 22.5 % (Qwen3-4B seed 0;
  Qwen3-8B seeds 0 and 2; all Qwen3-14B) and 25 % (Qwen3-8B seed 1). F1 holds: 12 of 12.
* **Harm:** shown in 11 of 12 runs, all four models. Qwen3-8B seed 2 is now shown (lower bound +2.17). Granite seed 2
  is not (+1.20). F2 holds.

**S4, items lost and gained** at every scored level, with accuracy, the SE of the paired loss and both bounds, are in
`analysis/analysis.md` ("Every scored level") and `analysis.json` (`models.<model>.runs.<s>.levels`). In brief:
* At the last passed level, 5.2–7.0 % of items changed correctness; at the MMLU-certified level, 7.8–12.2 %.
* Up to 15 %, every run loses less than 1 point (−0.23 to +0.81); the loss then rises with the level.
* The SE of the paired loss is 0.12–0.55 points.

**S5, random halves:** 50 seeded draws of 1,983 items each, the rule re-applied in each.
* **F1 held in 49 of 50 draws (98 %), F2 in 45 (90 %).**
* Per run, harm was shown in: Qwen3-14B 50 of 50 (each seed); Qwen3-4B 47, 49, 49; Granite 26, 40, 0; Qwen3-8B 9,
  28, 5.

## 5. Dense

FreebaseQA exact match of each dense model on the 3,967 sealed items ⟨model⟩:

| model | exact match | relaxed | card |
|---|---|---|---|
| Qwen3-4B | 35.87 % | 37.03 % | 0 |
| Qwen3-8B | 47.69 % | 48.98 % | 1 |
| Qwen3-14B | 57.83 % | 58.89 % | 0 |
| Granite-3.3-8B-Instruct | 68.26 % | 70.05 % | 1 |

Dense was scored once per model on the sealed set. The two-dense-run determinism check ran in the dry run, on DEV
(plan §8): identical answers on 2,000 items.

## 6. Context (descriptive, added after the results)

**The exploratory DEV run gave the same picture** ([`study2_generation_report.md`](study2_generation_report.md), 2,000
items of the eval split, point estimates). The loss in points at each run's certified level:

| model | DEV, seeds 0 / 1 / 2 | sealed, seeds 0 / 1 / 2 |
|---|---|---|
| Qwen3-4B | +5.20 / +5.30 / +4.70 | +4.84 / +5.19 / +4.74 |
| Qwen3-8B | +3.05 / +2.95 / +2.40 | +3.50 / +4.03 / +3.15 |
| Qwen3-14B | +4.55 / +5.20 / +4.45 | +5.67 / +5.97 / +5.80 |
| Granite-3.3-8B-Instruct | +4.30 / +4.25 / +2.95 | +4.06 / +4.56 / +2.34 |

* That report called the three Qwen3-8B runs and Granite seed 2 "close". Two of them are the two runs without harm
  shown here.
* **Attainability** (plan §7, from the DEV results) gave plug-in probabilities P(F1) ≥ 0.913 and P(F2) = 0.972, and
  predictive ones ≥ 0.724 and 0.904. Both hypotheses were supported.
* **The dry run** (plan §8) claimed 17.5 % for Qwen3-4B in every seed on DEV. The sealed set has about twice the items,
  so its bounds are tighter, and its claims are one or two levels higher (20–22.5 %).

## 7. Checks, deviations and cost

**Checks** ⟨analysis⟩ ⟨model⟩ ⟨level⟩ ⟨reg⟩. Each invocation stops on any failure; none occurred.
* **Before any item was read,** every invocation passed the preflight and setup checks:
  * the registration unchanged since sealing; HEAD `4e94b8d`, a clean tree, and code, plan and config bytes equal to
    the registered ones;
  * the sealed file equal to its registered hash (its id lists and the exclusion list are verified when it is read);
  * the configured MMLU claims equal to Study 2's `claim.json`;
  * the weight files, calibration records and parameter counts equal to the freeze list (SHA-256 `3600b644…`), and the
    few-shot file equal to its pinned hash;
  * seed 0's 5 % mask equal to its frozen hash.
* **All 93 scored levels used Study 2's frozen masks:** each recorded mask hash equals its frozen hash (checked again
  after the run, against the freeze list).
* **One read per model.** Each `invocations.jsonl` holds one `items_read` and one `finished` event, with no `resumed`
  event.

  | model | card | `items_read` | `finished` | invocation |
  |---|---|---|---|---|
  | Qwen3-4B | 0 | 12:55:50 | 14:27:50 | `87b6d5cb…` |
  | Qwen3-8B | 1 | 12:56:31 | 15:26:28 | `d4b12585…` |
  | Qwen3-14B | 0 | 14:31:57 | 17:39:53 | `7eb3b35a…` |
  | Granite-3.3-8B-Instruct | 1 | 15:29:24 | 17:28:19 | `86802e02…` |

* **The same items for every model:** n = 3,967, id-list SHA-256 `798e7ba3…`, in 124 batches. The batch layout is
  `6b5b8e1f…` for the three Qwen models and `e6756df8…` for Granite: the layout sorts by prompt length under each
  model's own tokenizer (plan §3).
* **Nothing scored twice, nothing extra.** Each model scored 124 batches per pass (dense plus its levels: 23, 28, 25 and
  21 passes), with 0 batches already stored. Its prunes equal its restores. No batch was halved after an out-of-memory
  error.
* **Scored levels are exactly the registered ones:** per run, the ladder up to its first failure and the MMLU-certified
  level if the ladder stopped below it; 93 levels in all.
* **Cards** (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, one card per process): card 0 `GPU-fd9a22de…` ran Qwen3-4B then
  Qwen3-14B; card 1 `GPU-b71feb2f…` ran Qwen3-8B then Granite, as registered. No model ran on two cards. The cards
  need not be Study 2's: what carries over is the mask, and every mask equals its frozen hash.
* **The registration hashes** are of the working-copy bytes at `4e94b8d` (CRLF on this machine).
* **Provenance of the sealed set** (plan §1, ⟨reg⟩): before sealing, a scan of 56,062 run files (28.9 GB) found no
  sealed id in any earlier record. After the exclusion the set shares no question with `fqa_final.jsonl` or the few-shot
  exemplars (largest token Jaccard 0.786).

**Deviations from the plan: none. Amendments: none.** No worker died, no card reset, and the resume rule was not used.
The note on the joint claim's coverage (§1) and the "Context" section (§6) were added after the results; they change
no result.

**GPU hours** ⟨model⟩, wall time of each invocation with model load included:

| card | models | hours |
|---|---|---|
| 0 | Qwen3-4B 1.56 h, Qwen3-14B 3.20 h | **4.76 h** |
| 1 | Qwen3-8B 2.54 h, Granite 2.03 h | **4.57 h** |
| both | | **9.33 h** (wall 12:54–17:40, 4.8 h) |

* The plan's central estimate was 9.1 h (7.0–12.3 h), at 8 levels per run. The runs needed 7.75 on average.
* Per level, Qwen3-4B took about 243 s (estimate 239 s), Qwen3-8B 322 s (296 s), Qwen3-14B 458 s (429 s) and Granite
  346 s (325 s).
* Peak memory per level: 14.1 GiB (Qwen3-4B), 22.7 GiB (Qwen3-8B and Granite), 36.9 GiB (Qwen3-14B).

## 8. What Study 2's certificates do and do not cover

**They cover** MMLU multiple-choice accuracy, 0-shot, of each of the 12 runs with its own frozen mask at its claimed
level. In each of MMLU's four categories, the loss against the dense model is at most 3 points, at one-sided 95 %
confidence for the claim as a whole (fixed-sequence IUT on each model's sealed MMLU items).

**They do not cover factual recall where the model writes the answer.** At the MMLU-certified level:
* **FreebaseQA loses +2.34 to +5.97 points** of exact match, and **harm beyond 2 points is shown in 10 of 12 runs**
  (all four models).
* **The same 3-point rule passes FreebaseQA only 1 to 5 levels lower**, at 20–25 % layer sparsity (18.06–21.20 % of all
  parameters), against 22.5–35 % (21.93–31.31 %) for MMLU.
* **So a level certified on MMLU should not be used as a factual-QA level.** For both tasks at once, use the joint claim
  (§1), which holds with at least 90 % confidence.

**Neither study covers:**
* other tasks, longer answers, chat templates, other decoding, or other languages;
* other masks, calibration data, models, or levels between the grid points;
* memory or speed: zeroed weights are still stored and multiplied;
* questions unlike those sampled. The bounds use no finite-pool correction, so they refer to the population the sealed
  items were drawn from, not to these exact items.

## 9. Limits

* **Not blind to the models.** Every model was scored on 2,000 FreebaseQA eval-split items in exploratory runs, which
  also informed the plan's attainability. The sealed items come from the dev split and, after the exclusion, share no
  question with the eval split.
* **The exclusion of 27 items** (exact or near-duplicate questions, one exemplar, one in-file duplicate; plan §1) was
  the user's choice, fixed before sealing.
* **FreebaseQA measures short factual recall:** one line, scored by strict exact match. It is not long-form writing,
  and some losses are near misses; the relaxed scorer (S3) gives the same reading.
* **Shared items.** The models and seeds share the sealed items, so the 12 runs are not independent replications.
* **Prompts are plain text with no chat template,** Granite-Instruct's included, as in the exploratory runs. A
  transformers notice reports that the sampling flags in the models' generation configs are ignored; decoding is
  greedy, for dense and pruned alike.
* **No speed is measured.**
