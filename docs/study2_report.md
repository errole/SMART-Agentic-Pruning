# Study 2: confirmation report (2026-12-07)

**Status: CONFIRMATORY. All four models are confirmed.**
* **H1, H2 and H3 are supported.**
* **H4 is not evaluated:** arm A was not run (the user's decision of 2026-11-29; plan §4).
* **Plan:** [`study2_plan.md`](study2_plan.md), registered at `f11067e` (2026-11-28) and unchanged.
* **Freeze record:** [`study2_freeze.md`](study2_freeze.md). Freeze list SHA-256 `3600b6449b23ebde…`.
* **Code:** the confirmation and analysis code is commit `2d34078`.
  * Qwen3-4B, Qwen3-8B and Qwen3-14B ran at `2d34078`.
  * **Granite-3.3-8B-Instruct ran at `71576eb`.** That commit differs from `2d34078` only by adding
    `docs/study2_handoff.md`, a documentation file (§6).
* **Hardware:** every model ran on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition with driver 621.40.
  * The three Qwen models ran on the machine's first such card.
  * **Granite ran on a second card of the same model (card 0), pinned to that card alone** (§5).
* **Zeroed weights give no memory or speed gain on standard hardware.** Every "share" below is a count of zeroed weights.

**Run files.** All are under `~/cap-prune-runs/study2/confirm/`, written `C/` below.

| file | holds |
|---|---|
| `C/<model>/confirm.json` | claims, dense accuracy, invocation events, commit, GPU name |
| `C/<model>/runs/seed<s>/<level>/result.json` | each level's per-category bounds, counts and mask hash |
| `C/<model>/runs/seed<s>/claim.json` | each run's claim |
| `C/<model>/runs/seed<s>/s3_5shot.json` | each run's S3 |
| `C/analysis.json`, `C/analysis.md` | the analysis |

* `C/analysis.json` and `C/analysis.md` were written by `capprune study2 analyze` at `71576eb` (clean tree,
  2026-12-07 00:15).
* The analysis re-derives every claim from the stored per-item outcomes, and stops if any differs from the recorded
  claim. All 12 were reproduced.
* Every number below comes from these files unless another file is named.

## 1. Primary endpoint: certified zeroed share of all parameters

The claimed layer-sparsity level, with its share of all parameters in brackets:

| model | parameters | seed 0 | seed 1 | seed 2 | first failure (seeds 0, 1, 2) |
|---|---|---|---|---|---|
| Qwen3-4B | 4,022,468,096 | **32.5 %** (29.35 %) | **32.5 %** (29.35 %) | **30 %** (27.09 %) | 35 %, 35 %, 32.5 % |
| Qwen3-8B | 8,190,735,360 | **32.5 %** (27.56 %) | **32.5 %** (27.56 %) | **30 %** (25.43 %) | 35 %, 35 %, 32.5 % |
| Qwen3-14B | 14,768,307,200 | **35 %** (31.31 %) | **35 %** (31.31 %) | **35 %** (31.31 %) | 40 %, 40 %, 40 % |
| Granite-3.3-8B-Instruct | 8,170,864,640 | **30 %** (29.25 %) | **30 %** (29.25 %) | **22.5 %** (21.93 %) | 32.5 %, 32.5 %, 25 % |

Sources: `C/<model>/confirm.json` (`claims`, `parameters`) and `C/analysis.json` (`models.<model>.runs`).

**How a claim is decided.**
* Each run tests the 12 levels in ascending order as a fixed sequence, on its model's 13,100 sealed items, 0-shot.
* Each test is a per-category intersection–union test (IUT). It passes only if every category's one-sided 95 %
  Clopper–Pearson union bound on the loss is at most 3 points.
* The claim is the last level before the first failure.
* Within a model, every seed zeroes the same number of weights at a given level (the per-row floor count). So the seeds
  differ only in which level they reach.

## 2. Hypotheses (plan §7)

| | support criterion | result | claimed levels |
|---|---|---|---|
| **H1** size | in every seed: level(4B) ≤ level(8B) ≤ level(14B), and level(14B) > level(4B) | **supported** | seeds 0 and 1: 32.5 ≤ 32.5 ≤ 35; seed 2: 30 ≤ 30 ≤ 35 |
| **H2** replication check | Qwen3-8B claims at least 20 % in every seed | **supported** | 32.5, 32.5, 30 % |
| **H3** transfer | Granite-3.3-8B-Instruct claims at least 15 % in every seed | **supported** | 30, 30, 22.5 % |
| **H4** allocation | arm A above arm U in at least 2 of 3 seeds | **not evaluated** | arm A was not run |

Source: `C/analysis.json` (`hypotheses`).

**Reading H1.**
* **Qwen3-4B and Qwen3-8B claim the same level in every seed:** 32.5, 32.5 and 30 %. H1 is supported because Qwen3-14B
  claims 35 % in every seed, one grid step above the best of the other two.
* **The registered criterion uses levels, and the shares order 4B and 8B the other way.** At the same level, Qwen3-4B
  zeroes a larger share of its parameters: 29.35 % against 27.56 % at 32.5 %, because more of Qwen3-4B is prunable
  (0.9033 against 0.8480; plan §7). H1 is registered on levels, and shares stay the primary endpoint (plan §12,
  decision 1).
* **H1 does not depend on the Qwen3-4B seed 1 near miss** (§3). Had that run claimed 30 %, seed 1 would read 30 ≤ 32.5 ≤
  35.
* **H1–H3 are support criteria over the runs' claims, not further tests** (plan §5).
* **The seeds are not independent replications.** The three seeds share each model's sealed set and differ only in their
  calibration windows (change D).

**Reading H2.** It replicates, on sealed data, a result already seen on Qwen3-8B's screening pool (plan §2).
* The claims are above the plan's planning numbers. Plan §8 gave 25 % as the likeliest claim, and a plug-in probability
  of 0.183 per seed of being certified through 30 %.
* They are also above the dry run on the 9,927 feasibility items, where seed 0 claimed 20 %
  (`~/cap-prune-runs/study2/dryrun/check.json`).
* The sealed set is larger (13,100 items) and holds different items. S6 (§4) shows how much a claim depends on the
  number of items.

**Reading H3.** Granite's seed 2 claims 22.5 %, after failing at 25 % by 0.0001 points (§3). H3 holds either way.

## 3. Every level, for description

The worst category's one-sided 95 % CP upper bound on the loss, in points, at every level of every run:
* **bold** marks the claim;
* ✗ marks the first failure, where the sequence stops;
* \* marks a level scored after the stop, for description only.

| model, seed | 5 % | 10 % | 15 % | 17.5 % | 20 % | 22.5 % | 25 % | 27.5 % | 30 % | 32.5 % | 35 % | 40 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B, 0 | 0.69 | 1.14 | 1.24 | 1.37 | 1.81 | 1.94 | 1.83 | 2.09 | 2.59 | **2.93** | 3.70 ✗ | 5.64* |
| Qwen3-4B, 1 | 0.75 | 0.96 | 1.24 | 1.64 | 1.62 | 1.57 | 1.62 | 1.72 | 2.43 | **2.998** | 4.30 ✗ | 5.65* |
| Qwen3-4B, 2 | 0.62 | 1.05 | 1.37 | 1.51 | 1.44 | 1.93 | 1.72 | 2.09 | **2.54** | 3.08 ✗ | 3.86* | 5.34* |
| Qwen3-8B, 0 | 0.59 | 1.26 | 0.96 | 1.19 | 1.41 | 1.58 | 1.62 | 2.06 | 2.72 | **2.91** | 3.70 ✗ | 4.88* |
| Qwen3-8B, 1 | 0.44 | 0.94 | 1.21 | 1.11 | 1.42 | 1.65 | 2.06 | 1.80 | 2.50 | **2.83** | 3.45 ✗ | 5.00* |
| Qwen3-8B, 2 | 0.59 | 1.06 | 1.07 | 1.29 | 1.14 | 1.51 | 1.96 | 1.72 | **2.41** | 3.07 ✗ | 3.31* | 5.28* |
| Qwen3-14B, 0 | 0.66 | 0.82 | 1.08 | 1.20 | 1.33 | 1.48 | 1.84 | 2.05 | 2.22 | 2.49 | **2.69** | 4.05 ✗ |
| Qwen3-14B, 1 | 0.78 | 0.95 | 1.08 | 1.34 | 1.32 | 1.51 | 2.09 | 1.94 | 2.26 | 2.29 | **2.52** | 3.90 ✗ |
| Qwen3-14B, 2 | 0.62 | 0.87 | 0.96 | 1.24 | 1.27 | 1.58 | 2.00 | 1.79 | 2.41 | 2.21 | **2.76** | 3.93 ✗ |
| Granite, 0 | 0.85 | 1.13 | 1.44 | 1.63 | 2.18 | 2.24 | 2.63 | 2.60 | **2.96** | 3.71 ✗ | 3.76* | 5.25* |
| Granite, 1 | 0.89 | 1.34 | 1.91 | 1.90 | 2.06 | 2.03 | 2.51 | 2.44 | **2.93** | 3.62 ✗ | 3.67* | 5.46* |
| Granite, 2 | 0.64 | 1.19 | 1.84 | 1.81 | 1.78 | **2.14** | 3.0001 ✗ | 2.59* | 3.16* | 3.64* | 3.73* | 5.00* |

* Source: `C/<model>/runs/seed<s>/<level>/result.json` (`upper`).
* `C/analysis.md` has every level's per-category estimates, upper bounds and simultaneous Bonferroni bounds.

**Two near misses, one each way.**
* **Qwen3-4B seed 1 passes 32.5 % by 0.002 points.**
  * The Other category's upper bound is 0.0299800, or 2.998 points. Of its 3,500 items, 199 were lost and 145 gained.
  * Had it failed there, the run would claim 30 %.
  * Source: `C/qwen3-4b/runs/seed1/s32.5/result.json`.
* **Granite seed 2 fails 25 % by 0.0001 points.**
  * The Other category's upper bound is 0.0300010, or 3.0001 points. Of its 3,500 items, 163 were lost and 103 gained.
  * Had it passed there, the sequence would have continued to 27.5 % (worst bound 2.59, a pass) and stopped at 30 %
    (3.16). The claim would then be 27.5 %.
  * Sources: `C/granite-3.3-8b/runs/seed2/s25.0/result.json`, and the same file under `s27.5` and `s30.0`.
* Both runs are decided by the registered rule as recorded. The rule has no margin and no tie zone.

**Granite seed 2 is not monotone.** It passes 27.5 % after failing 25 %, but 27.5 % enters no claim.
* Granite's C4 perplexity was also not monotone above 25 % at the freeze ([`study2_freeze.md`](study2_freeze.md) §3).
* That was recorded as found and not investigated, and it is not investigated here.

## 4. Secondaries

### S1 and S2: other bounds

* **S1** is the claim under the fixed exact test: the exact score test v2 replaces the CP union bound in the same IUT and
  fixed sequence. It is a **secondary bound, labelled method development**, not a claim.
* **S2** is the claim at a 2-point limit, with the CP union bound.

| model | S1 claims (seeds 0, 1, 2) | S1 shares | S2 claims (seeds 0, 1, 2) | S2 shares |
|---|---|---|---|---|
| Qwen3-4B | 32.5 %, 32.5 %, 32.5 % | 29.35 %, 29.35 %, 29.35 % | 25 %, 27.5 %, 25 % | 22.58 %, 24.84 %, 22.58 % |
| Qwen3-8B | 32.5 %, 35 %, 35 % | 27.56 %, 29.67 %, 29.67 % | 25 %, 22.5 %, 27.5 % | 21.20 %, 19.07 %, 23.31 % |
| Qwen3-14B | 35 %, 35 %, 35 % | 31.31 %, 31.31 %, 31.31 % | 25 %, 22.5 %, 22.5 % | 22.37 %, 20.13 %, 20.13 % |
| Granite | 30 %, 30 %, 32.5 % | 29.25 %, 29.25 %, 31.69 % | 17.5 %, 17.5 %, 20 % | 17.05 %, 17.05 %, 19.50 % |

Source: `C/analysis.json` (`runs.<s>.S1`, `runs.<s>.S2`).

* **S1 claims at least the primary level in all 12 runs.** It is higher in four:
  * Qwen3-4B seed 2: one grid step;
  * Qwen3-8B seeds 1 and 2: one and two steps;
  * Granite seed 2: four steps, through 25 % where the CP bound failed by 0.0001 points.
* **At 2 points**, the claims fall to 17.5–27.5 %.

### S3: 5-shot MMLU accuracy at the claim (all 13,100 sealed items)

| model | dense, 5-shot: all / MMLU / MMLU-CF | seed | claim | at the claim: all / MMLU / MMLU-CF | change (points): all / MMLU / MMLU-CF |
|---|---|---|---|---|---|
| Qwen3-4B | 67.04 % / 71.33 % / 60.08 % | 0 | 32.5 % | 65.29 % / 69.59 % / 58.32 % | −1.75 / −1.74 / −1.76 |
| | | 1 | 32.5 % | 65.31 % / 69.36 % / 58.72 % | −1.73 / −1.96 / −1.36 |
| | | 2 | 30 % | 65.68 % / 69.61 % / 59.30 % | −1.36 / −1.71 / −0.78 |
| Qwen3-8B | 70.60 % / 75.27 % / 63.02 % | 0 | 32.5 % | 69.52 % / 74.15 % / 62.00 % | −1.08 / −1.12 / −1.02 |
| | | 1 | 32.5 % | 69.59 % / 74.28 % / 61.98 % | −1.02 / −1.00 / −1.04 |
| | | 2 | 30 % | 69.97 % / 74.39 % / 62.80 % | −0.63 / −0.89 / −0.22 |
| Qwen3-14B | 74.96 % / 79.28 % / 67.95 % | 0 | 35 % | 74.05 % / 78.48 % / 66.87 % | −0.91 / −0.80 / −1.08 |
| | | 1 | 35 % | 73.95 % / 78.37 % / 66.79 % | −1.01 / −0.91 / −1.16 |
| | | 2 | 35 % | 74.07 % / 78.27 % / 67.25 % | −0.89 / −1.01 / −0.70 |
| Granite | 61.95 % / 66.86 % / 53.97 % | 0 | 30 % | 60.18 % / 64.97 % / 52.39 % | −1.77 / −1.89 / −1.58 |
| | | 1 | 30 % | 60.56 % / 65.40 % / 52.71 % | −1.38 / −1.46 / −1.26 |
| | | 2 | 22.5 % | 61.26 % / 66.16 % / 53.31 % | −0.69 / −0.70 / −0.66 |

* Sources: `C/<model>/runs/seed<s>/s3_5shot.json` and `C/<model>/dense5.json`, as tabulated in `C/analysis.json`
  (`runs.<s>.S3`).
* **Item counts:** each model has 8,105 MMLU and 4,995 MMLU-CF items.
* **The MMLU-CF column is mostly 0-shot.** Most MMLU-CF items get no exemplars (plan §6).
* **The 5-shot loss at the claim is 0.6–1.8 points overall.**
* Each S3 pass rescored the dense model. Its answers equal the dense 5-shot record in every run, and no batch was shrunk.

### S4: C4 validation perplexity relative to dense (measured at the freeze)

| model | dense perplexity | seed 0: at the claim / at the first failure | seed 1 | seed 2 |
|---|---|---|---|---|
| Qwen3-4B | 20.90 | 1.063 (32.5 %) / 1.089 (35 %) | 1.067 (32.5 %) / 1.090 (35 %) | 1.052 (30 %) / 1.063 (32.5 %) |
| Qwen3-8B | 16.06 | 1.029 (32.5 %) / 1.039 (35 %) | 1.028 (32.5 %) / 1.037 (35 %) | 1.022 (30 %) / 1.027 (32.5 %) |
| Qwen3-14B | 14.37 | 1.043 (35 %) / 1.067 (40 %) | 1.043 (35 %) / 1.069 (40 %) | 1.042 (35 %) / 1.066 (40 %) |
| Granite | 8.91 | 1.063 (30 %) / 1.041 (32.5 %) | 1.139 (30 %) / 1.047 (32.5 %) | 1.009 (22.5 %) / 1.022 (25 %) |

* Sources: `~/cap-prune-runs/study2/<model>/freeze/levels/seed<s>_<level>.json` and `…/freeze/model.json`, as
  tabulated in `C/analysis.json` (`runs.<s>.S4`, which also holds every level's ratio).
* **In Granite seeds 0 and 1, perplexity is lower at the first failing level than at the claim.** This is the
  non-monotone perplexity recorded at the freeze.

### S5: paired disagreement at the claim

Each cell gives items lost / items gained, and in brackets the share of the category's items that changed answer.

| model, seed (claim) | STEM | Humanities | Social Sciences | Other |
|---|---|---|---|---|
| Qwen3-4B, 0 (32.5 %) | 215 / 173 (10.8 %) | 172 / 155 (10.9 %) | 134 / 94 (7.6 %) | 195 / 143 (9.7 %) |
| Qwen3-4B, 1 (32.5 %) | 199 / 170 (10.2 %) | 173 / 149 (10.7 %) | 131 / 101 (7.7 %) | 199 / 145 (9.8 %) |
| Qwen3-4B, 2 (30 %) | 170 / 143 (8.7 %) | 158 / 139 (9.9 %) | 123 / 87 (7.0 %) | 160 / 133 (8.4 %) |
| Qwen3-8B, 0 (32.5 %) | 179 / 125 (8.4 %) | 173 / 134 (10.2 %) | 93 / 75 (5.6 %) | 152 / 104 (7.3 %) |
| Qwen3-8B, 1 (32.5 %) | 180 / 131 (8.6 %) | 164 / 134 (9.9 %) | 98 / 82 (6.0 %) | 160 / 106 (7.6 %) |
| Qwen3-8B, 2 (30 %) | 152 / 115 (7.4 %) | 148 / 121 (9.0 %) | 85 / 74 (5.3 %) | 112 / 91 (5.8 %) |
| Qwen3-14B, 0 (35 %) | 147 / 93 (6.7 %) | 158 / 132 (9.7 %) | 98 / 86 (6.1 %) | 137 / 104 (6.9 %) |
| Qwen3-14B, 1 (35 %) | 147 / 100 (6.9 %) | 157 / 131 (9.6 %) | 96 / 83 (6.0 %) | 141 / 101 (6.9 %) |
| Qwen3-14B, 2 (35 %) | 136 / 104 (6.7 %) | 163 / 127 (9.7 %) | 92 / 81 (5.8 %) | 137 / 102 (6.8 %) |
| Granite, 0 (30 %) | 232 / 181 (11.5 %) | 268 / 255 (17.4 %) | 138 / 114 (8.4 %) | 191 / 146 (9.6 %) |
| Granite, 1 (30 %) | 224 / 173 (11.0 %) | 259 / 259 (17.3 %) | 148 / 124 (9.1 %) | 196 / 146 (9.8 %) |
| Granite, 2 (22.5 %) | 159 / 129 (8.0 %) | 175 / 173 (11.6 %) | 98 / 83 (6.0 %) | 129 / 111 (6.9 %) |

* Source: `C/analysis.json` (`runs.<s>.levels[].S5`, which holds every level).
* **Many answers change while the net loss stays small.** For example, in Granite seed 1 at 30 %, Humanities lost 259
  items and gained 259: 17.3 % of the category's 3,000 items changed answer, for a net loss of zero.
* For the same net loss, the CP union bound is wider when more items change answer. So Granite's high disagreement
  widens its bounds, even where its net loss is small.

### S6: certified share against the number of confirmation items

The claim is recomputed on 50 seeded subsamples of each sealed set, at half and at a quarter of each category's items.
Each cell gives the median certified share, with the 25th and 75th percentiles in brackets.

| model, seed | all items (13,100) | half (6,550) | a quarter (3,275) |
|---|---|---|---|
| Qwen3-4B, 0 | 29.35 % | 22.58 % [18.06 %, 24.84 %] | 15.80 % [13.55 %, 18.06 %] |
| Qwen3-4B, 1 | 29.35 % | 24.84 % [22.58 %, 24.84 %] | 14.68 % [13.55 %, 15.80 %] |
| Qwen3-4B, 2 | 27.09 % | 22.58 % [18.63 %, 24.84 %] | 15.80 % [13.55 %, 15.80 %] |
| Qwen3-8B, 0 | 27.56 % | 23.31 % [23.31 %, 23.31 %] | 16.96 % [12.71 %, 16.96 %] |
| Qwen3-8B, 1 | 27.56 % | 23.31 % [23.31 %, 25.43 %] | 16.96 % [14.83 %, 18.54 %] |
| Qwen3-8B, 2 | 25.43 % | 23.31 % [23.31 %, 25.43 %] | 16.96 % [12.71 %, 18.54 %] |
| Qwen3-14B, 0 | 31.31 % | 26.84 % [24.60 %, 29.07 %] | 20.13 % [17.89 %, 20.13 %] |
| Qwen3-14B, 1 | 31.31 % | 26.84 % [25.16 %, 29.07 %] | 20.13 % [17.89 %, 20.13 %] |
| Qwen3-14B, 2 | 31.31 % | 26.84 % [24.60 %, 29.07 %] | 20.13 % [17.89 %, 20.13 %] |
| Granite, 0 | 29.25 % | 19.50 % [19.50 %, 21.93 %] | 9.74 % [9.74 %, 14.62 %] |
| Granite, 1 | 29.25 % | 19.50 % [17.05 %, 24.38 %] | 9.74 % [9.74 %, 9.74 %] |
| Granite, 2 | 21.93 % | 19.50 % [19.50 %, 21.93 %] | 9.74 % [9.74 %, 14.62 %] |

Source: `C/analysis.json` (`runs.<s>.S6`, with every draw's claimed position).

* **Fewer items, lower claims.**
  * With half the items, the median certified share falls by 2.1–9.8 points.
  * With a quarter, it falls by 8.5–19.5 points.
  * Every draw still certifies at least the 5 % level.
* **Granite's claims fall furthest.** At a quarter of the items its median is the 10 % level (9.74 %). This fits its
  high disagreement in S5.

### S7: letter-preference decomposition (descriptive)

S7 splits each category's paired loss in two:
* the part that a constant shift in answer-letter preference explains, fitted on the dense model's stored letter
  log-probabilities;
* the remainder.

Each cell gives observed loss / bias-explained part / remainder, in points, as the mean of the three seeds.

**At the claim:**

| model | STEM | Humanities | Social Sciences | Other |
|---|---|---|---|---|
| Qwen3-4B | 0.91 / 0.23 / 0.68 | 0.67 / 0.00 / 0.67 | 1.18 / 0.02 / 1.16 | 1.27 / 0.40 / 0.87 |
| Qwen3-8B | 1.30 / 0.29 / 1.01 | 1.07 / 0.26 / 0.81 | 0.50 / 0.08 / 0.42 | 1.17 / 0.20 / 0.97 |
| Qwen3-14B | 1.23 / 0.32 / 0.91 | 0.98 / 0.72 / 0.26 | 0.40 / 0.07 / 0.33 | 1.03 / 0.22 / 0.81 |
| Granite | 1.22 / 0.31 / 0.92 | 0.17 / −0.31 / 0.48 | 0.70 / 0.42 / 0.28 | 1.08 / 0.51 / 0.56 |

**At 40 %:**

| model | STEM | Humanities | Social Sciences | Other |
|---|---|---|---|---|
| Qwen3-4B | 2.84 / 0.12 / 2.72 | 2.49 / −0.30 / 2.79 | 2.80 / 0.20 / 2.60 | 3.84 / 0.45 / 3.39 |
| Qwen3-8B | 2.23 / 0.01 / 2.22 | 3.32 / 0.78 / 2.54 | 2.33 / 0.78 / 1.56 | 3.05 / 1.35 / 1.70 |
| Qwen3-14B | 2.45 / 0.41 / 2.05 | 2.24 / 1.00 / 1.24 | 0.67 / −0.03 / 0.70 | 1.93 / 0.20 / 1.73 |
| Granite | 2.51 / 0.31 / 2.20 | 3.11 / 0.03 / 3.08 | 2.88 / 0.52 / 2.36 | 2.72 / 0.50 / 2.22 |

* Source: `C/analysis.json` (`runs.<s>.S7`). It holds every level and category, with the fitted per-letter biases and
  the dense and pruned predicted-letter counts.
* **A shift in letter preference explains a minority of the loss.**
  * At the claim, it explains 16 % (Qwen3-4B), 20 % (Qwen3-8B), 37 % (Qwen3-14B) and 29 % (Granite) of the category
    losses summed over seeds.
  * At 40 %, it explains 4 %, 27 %, 22 % and 12 %.
  * The remainder is the larger part in 14 of the 16 model × category cells at the claim.
* A negative explained part means the fitted bias alone would raise accuracy.
* **Predicted letters at the claim** (A / B / C / D, all categories pooled):

  | model | dense | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|---|
  | Qwen3-4B | 26.9 / 24.6 / 25.9 / 22.5 | 25.1 / 26.6 / 25.9 / 22.4 | 24.9 / 26.5 / 26.4 / 22.1 | 26.0 / 26.2 / 25.7 / 22.1 |
  | Qwen3-8B | 23.0 / 28.0 / 25.8 / 23.1 | 21.8 / 30.1 / 26.1 / 22.0 | 21.4 / 30.5 / 26.1 / 22.0 | 22.5 / 29.4 / 25.4 / 22.8 |
  | Qwen3-14B | 25.1 / 25.3 / 25.3 / 24.3 | 24.0 / 26.4 / 25.8 / 23.8 | 23.5 / 26.2 / 26.4 / 23.9 | 24.0 / 26.1 / 26.2 / 23.7 |
  | Granite | 23.2 / 25.9 / 24.5 / 26.4 | 22.5 / 26.8 / 27.0 / 23.7 | 23.8 / 25.4 / 26.8 / 23.9 | 24.0 / 26.9 / 26.0 / 23.1 |

## 5. How each model was confirmed

| model | sealed set read | finished | commit | GPU hours | GPU | driver |
|---|---|---|---|---|---|---|
| Qwen3-4B | 2026-11-29 09:16 | 2026-11-29 12:58 | `2d34078` | 3.73 | RTX PRO 6000 Blackwell Max-Q Workstation Edition, the first card (PCI bus E1, today's card 1) | 621.40 |
| Qwen3-8B | 2026-11-29 13:01 | 2026-11-29 18:31 | `2d34078` | 5.53 | the same card | 621.40 |
| Qwen3-14B | 2026-11-29 18:34 | 2026-11-30 03:54 | `2d34078` | 9.37 | the same card | 621.40 |
| Granite | 2026-12-06 17:45 | 2026-12-07 00:01 | `71576eb` | 6.30 | RTX PRO 6000 Blackwell Max-Q Workstation Edition, card 0 (PCI bus 11), **pinned to this one card** | 621.40 |
| **total** | | | | **24.93** (the freeze's estimate was 26.7) | | |

Sources: `C/<model>/confirm.json` (`invocations`, `invocation_seconds`, `meta`) and `C/driver.log`.

**Checks, all passed for every model.**
* **The sealed set was read once, in one invocation.** `C/<model>/invocations.jsonl` has one `items_read` event and one
  `finished` event, each on a clean tree at the recorded commit.
* **Before any sealed row was loaded,** the first regenerated mask (seed 0, 5 %) matched its frozen hash.
* **All 36 masks** and their zeroed counts equal the freeze list.
* **Work:** 5,371 batches were scored, and none was shrunk, replayed or rescored. There were 40 prunes and 39 restores.
* On 2026-12-07 these checks were rerun for all four models against `freeze_list.json` and all 144 `result.json` files.

**How the GPU and driver are known.**
* **Run files.** Each `confirm.json` records the GPU name and the torch build (`2.11.0+cu128`). It does not record the
  card or the driver.
* **The Qwen models.** The card and driver come from Windows' device-installation log (`C:\Windows\INF\setupapi.dev.log`).
  This is reconstructed, not recorded in a run file:
  * The first RTX PRO 6000 (instance `…B980AB1AC82DB04800`, PCI bus E1) was given driver 32.0.16.2140 (621.40) on
    2026-11-26 at 15:27.
  * No NVIDIA driver was installed after that until 2026-12-06 at 09:15. The second RTX PRO 6000 (instance
    `…52472DD00C2DB04800`, PCI bus 11) was installed then, with the same driver.
  * The freeze (2026-11-29) also ran on the first card.
* **Granite.**
  * The pre-check record `C/precheck-granite-3.3-8b/precheck.json` holds nvidia-smi's line for its card:
    `0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 00000000:11:00.0, GPU-fd9a22de-…, 621.40`.
  * The confirmation was started with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0`, so it saw card 0 only
    and the model was never spread across cards. The start line in `C/driver.log` records this.
  * During the run, nvidia-smi showed the load on card 0 only. This was observed, not recorded in a file.

## 6. Deviations and additions

**None of the deviations listed in plan §11 occurred.** The departures from the original schedule and setup, in order:

1. **The pause.** The chain was stopped before Granite on 2026-11-29 at 19:06, by the user's decision.
   * Qwen3-14B ran to the end in its one invocation.
   * Granite ran a week later in a separate session, from 2026-12-06 17:43 to 2026-12-07 00:01.
   * `C/driver.log` has no "end qwen3-14b" line, because the driver loop was ended. Qwen3-14B's completion is recorded
     in its `invocations.jsonl` and `confirm.json`.
   * Each sealed set was still read once, by one invocation (plan §5).
2. **Granite's commit.** Granite ran at `71576eb`, not `2d34078`.
   * The two differ only in `docs/study2_handoff.md`: one file, 65 lines added (`git diff --stat 2d34078 71576eb`).
   * The code, configs and plan are the same.
3. **A second GPU.** It was added on 2026-12-06.
   * Granite was pinned to card 0, which does not drive the display. Card 1 had a display-driver reset on 2026-12-06,
     during another job.
   * Plan §11 counts moving to other hardware as a deviation unless the freeze list's mask hashes are reproduced first.
     They were reproduced before the sealed read (item 4), and all 36 of Granite's masks matched again during
     confirmation.
4. **A pre-check before Granite's sealed read** (the user's instruction of 2026-12-06). No sealed item was read.
   * **Packages.** The environment's `pip freeze` was compared with the one recorded at `2d34078` for the first three
     models (`~/cap-prune-runs/_tests/2026-11-29_2d3407851a1b/environment.txt`). They are identical apart from the
     editable `capprune` line: Python 3.12.10, torch 2.11.0+cu128 (CUDA 12.8), transformers 5.23.0, numpy 2.5.5.
   * **Masks.** Granite's 5 % level was regenerated for seeds 0, 1 and 2 on card 0, with the confirmation's own code:
     * seed 0 `990c7d7c28a67da5`, seed 1 `c7edbe735141b111`, seed 2 `5c5883d7312d71ff`;
     * each equals its frozen hash, and the zeroed counts are equal;
     * it took 417 s.
   * **Record:** `C/precheck-granite-3.3-8b/precheck.json`, with a copy of the script that wrote it.
5. **Arm A was not run, so H4 is not evaluated** (the user, 2026-11-29; plan §4). This is the plan's registered outcome
   when no paid key is supplied before the core confirmation starts.

## 7. What this is not

* **Not a memory or speed result.** Zeroed weights are still stored and multiplied.
* **Only a claim about MMLU and MMLU-CF.** Each claim says that 0-shot answer accuracy on that model's sealed MMLU and
  MMLU-CF items is within 3 points of dense in every category. It is not a claim about other tasks.
* **Each claim has a family-wise error of at most 0.05 within its own sequence.** Runs, seeds and models are not
  corrected against each other (plan §5).
* **S1 is method development; S2–S7 are descriptive.**
* **Qwen3-1.7B, the development model, is in no claim.**
