# Testing strategies at a fixed question budget: replay report (2026-12-07)

**Status: EXPLORATORY. Description only; no pass/fail verdict.**
* **Plan:** [`proposal_compare_plan.md`](proposal_compare_plan.md), Part B. It was committed and pushed (`ab535b4`)
  before the cache was built or anything was replayed. Nothing in the plan was changed.
* **No model was run and no GPU was used.** The replay reads stored per-item outcomes. Each source file was checked
  against the SHA-256 in its record, and no `sealed/` folder was opened. Nothing was written under `study2/`,
  `study3/` or `confirmatory/`.
* **Qwen3-1.7B, the project's development model, is not part of this replay.** Its held-out data has been inspected
  before; that matters for the companion Part A ([`fourway_report.md`](fourway_report.md)), not here.

**Question.** The proposal promised to compare "equal testing across domains, allocation based on observed loss, a
statistical uncertainty policy, and CAP-Prune under matched testing ... budgets". At a fixed number of questions per
pruned checkpoint, how often does each strategy accept, reject or leave undecided, and how often is it wrong?

**Sources.** Paths are relative to `~/cap-prune-runs/proposal-compare/partB/`:

| key | file |
|---|---|
| ⟨cache⟩ | `cache/checkpoints.json` (every checkpoint, its source file and hash, its counts and label), `cache/<study>__<model>.npz` |
| ⟨shards⟩ | `replay/shards/<index>.npz` (decision and questions used for every policy, budget and replay seed), `replay/replay.log` |
| ⟨analysis⟩ | `analysis.json` (rendered as `analysis.md`), written by `capprune proposal-compare partB-analyze` at `ab535b4` on a clean tree |

## Setup

**Checkpoints** ⟨cache⟩. Every scored checkpoint of two finished studies, 395 in all:

| study | models | runs | checkpoints | items per checkpoint |
|---|---|---|---|---|
| Study 2 (MMLU test, 0-shot) | Qwen3-4B, Qwen3-8B, Qwen3-14B, Granite-3.3-8B-Instruct | 12 (3 seeds each) | 144 (12 levels per run) | 13,100 |
| paper A confirmatory study (MMLU-CF) | SmolLM3-3B-Base, Granite-3.3-2B-Base | 18 | 251 | 13,100 |

* **Integrity.** All 162 source files matched their recorded SHA-256. Every checkpoint's recomputed per-category
  counts equal its recorded counts, and every recomputed certificate equals the recorded one.
* **Included:** paper A's checkpoints scored after a run's first failure, which that study reports as descriptive only.
* **Excluded:** Study 2's 5-shot rescoring, a second scoring of included checkpoints, and its Granite precheck
  folder, which holds no scored checkpoint.

**Ground truth**, from all 13,100 stored items of each checkpoint:
* **SAFE:** the 3-point certificate holds. In every MMLU category, the one-sided 95 % Clopper–Pearson union upper bound
  on the paired loss is at most 3 points.
* **HARMFUL:** some category's observed loss exceeds 3 points.
* **BORDERLINE:** neither.

| | SAFE | BORDERLINE | HARMFUL | total |
|---|---|---|---|---|
| Study 2 | 116 | 19 | 9 | 144 |
| paper A | 59 | 20 | 172 | 251 |
| **all** | **175** | **39** | **181** | **395** |

Most Study 2 checkpoints are SAFE. Most paper A checkpoints are HARMFUL, because that study scored every frozen
checkpoint of each run, far past the first failure.

**Policies: the repository's existing implementations** (`search/testing.py`, `sequential_test`, unchanged):

| the proposal's strategy | repo policy | the next round's questions go… |
|---|---|---|
| equal testing across domains | `balanced` | in equal shares |
| allocation based on observed loss | `loss_ranked` | in proportion to each category's observed loss |
| statistical uncertainty policy | `neyman` | in proportion to each category's posterior SD |
| CAP-Prune | `cap` | in proportion to SD × (0.25 + 4 P(violation)(1 − P(violation))) |

**One decision rule and one minimum coverage for all four** (the `per_domain` rule of `base.yaml`):
* **Coverage:** 30 questions per category first, then rounds of 300.
* **Posterior:** a Dirichlet(0.5, 4, 0.5) posterior on (lost, agree, gained).
* **Violation:** a category's loss exceeds 3 points.
* **Accept** when every category has P(violation) ≤ 0.20. **Reject** when some category has P(violation) ≥ 0.90 after at
  least 60 of its questions. **Undecided** when the budget is spent.

**Budgets** are 1,000, 2,000 and 3,000 questions per checkpoint, each checked against **200 replay seeds** (question
orders). A seed fixes each category's question order for a checkpoint, and that order is shared by all four policies and
all three budgets. Each interval below is the 2.5–97.5 % range over the 200 seeds of the per-seed statistic, so it
reflects question order only. The 395 checkpoints are a fixed set, and many come from the same runs.

## 1. Main table: all 395 checkpoints ⟨analysis⟩

| policy | budget | questions used | accepted % | rejected % | undecided % | false accepts, % of HARMFUL | false rejects, % of SAFE |
|---|---|---|---|---|---|---|---|
| equal (`balanced`) | 1,000 | 644 [622, 664] | 29.3 [26.6, 32.2] | 42.4 [40.3, 44.8] | 28.3 [24.6, 31.9] | 0.6 [0.0, 1.7] | 3.2 [0.6, 6.3] |
| equal (`balanced`) | 2,000 | 871 [821, 915] | 40.3 [37.7, 42.5] | 44.6 [42.8, 47.1] | 15.1 [12.1, 18.0] | 1.0 [0.0, 2.2] | 3.3 [1.1, 6.3] |
| equal (`balanced`) | 3,000 | 1004 [931, 1072] | 44.5 [42.3, 46.8] | 45.5 [43.5, 47.8] | 10.0 [7.6, 12.7] | 1.4 [0.0, 3.3] | 3.3 [1.1, 6.3] |
| observed loss (`loss_ranked`) | 1,000 | 620 [600, 637] | 38.8 [36.2, 41.3] | 40.0 [38.2, 42.3] | 21.1 [18.0, 24.3] | 1.5 [0.0, 3.3] | 1.2 [0.0, 2.9] |
| observed loss (`loss_ranked`) | 2,000 | 781 [740, 819] | 48.3 [46.3, 50.6] | 42.1 [40.3, 44.1] | 9.5 [7.1, 11.6] | 3.0 [1.1, 5.5] | 1.2 [0.0, 2.9] |
| observed loss (`loss_ranked`) | 3,000 | 865 [810, 917] | 50.9 [48.9, 52.9] | 42.9 [41.0, 44.8] | 6.2 [4.1, 8.4] | 3.6 [1.7, 6.1] | 1.2 [0.0, 2.9] |
| uncertainty (`neyman`) | 1,000 | 643 [622, 662] | 29.8 [27.1, 32.7] | 42.3 [40.2, 44.6] | 27.9 [24.3, 31.1] | 0.6 [0.0, 1.7] | 3.0 [0.6, 6.3] |
| uncertainty (`neyman`) | 2,000 | 869 [821, 914] | 40.6 [38.0, 43.0] | 44.4 [42.5, 47.1] | 15.0 [12.1, 18.0] | 1.0 [0.0, 2.2] | 3.2 [0.6, 6.3] |
| uncertainty (`neyman`) | 3,000 | 1001 [936, 1065] | 44.7 [42.3, 46.8] | 45.3 [43.5, 47.3] | 10.0 [7.8, 12.7] | 1.4 [0.0, 2.8] | 3.2 [0.6, 6.3] |
| CAP-Prune (`cap`) | 1,000 | 628 [605, 650] | 33.9 [31.6, 36.5] | 42.6 [40.5, 44.8] | 23.4 [20.2, 26.8] | 0.7 [0.0, 2.2] | 3.0 [0.6, 5.7] |
| CAP-Prune (`cap`) | 2,000 | 812 [769, 859] | 43.8 [41.8, 45.8] | 44.8 [42.8, 46.8] | 11.5 [9.1, 14.4] | 1.4 [0.0, 3.3] | 3.1 [0.6, 5.7] |
| CAP-Prune (`cap`) | 3,000 | 911 [854, 977] | 47.0 [44.8, 48.9] | 45.6 [43.8, 47.6] | 7.4 [5.3, 9.6] | 1.8 [0.6, 3.9] | 3.1 [0.6, 5.7] |

* **"Questions used"** is the mean per checkpoint.
* **"False accepts"** is the share of the 181 HARMFUL checkpoints that were accepted, and **"false rejects"** the share
  of the 175 SAFE checkpoints that were rejected.
* **Rare events:** a few false-accept intervals read [0.0, 0.0] with a positive mean. In those cases a false accept
  occurred in fewer than 2.5 % of the seeds.

## 2. Counts and acceptance by ground truth ⟨analysis⟩

| policy | budget | false accepts (count of HARMFUL) | accepted, % of SAFE | accepted, % of BORDERLINE |
|---|---|---|---|---|
| equal (`balanced`) | 1,000 | 1.05 [0.00, 3.00] | 63.5 [57.7, 69.1] | 9.1 [2.6, 17.9] |
| equal (`balanced`) | 3,000 | 2.51 [0.00, 6.00] | 92.2 [88.6, 96.0] | 30.4 [17.9, 46.2] |
| observed loss (`loss_ranked`) | 1,000 | 2.80 [0.00, 6.00] | 81.3 [76.0, 86.3] | 21.7 [10.2, 33.3] |
| observed loss (`loss_ranked`) | 3,000 | 6.53 [3.00, 11.00] | 98.2 [96.0, 100.0] | 58.2 [43.6, 71.8] |
| uncertainty (`neyman`) | 1,000 | 1.09 [0.00, 3.03] | 64.6 [58.9, 70.3] | 9.3 [2.6, 20.5] |
| uncertainty (`neyman`) | 3,000 | 2.52 [0.00, 5.03] | 92.6 [88.6, 95.4] | 30.9 [17.9, 46.2] |
| CAP-Prune (`cap`) | 1,000 | 1.34 [0.00, 4.00] | 73.0 [68.0, 77.7] | 12.8 [5.1, 23.1] |
| CAP-Prune (`cap`) | 3,000 | 3.31 [1.00, 7.00] | 95.4 [92.0, 98.3] | 39.5 [25.6, 53.8] |

## 3. By study ⟨analysis⟩

**Study 2** (116 SAFE, 19 BORDERLINE, 9 HARMFUL):

| policy | budget | questions used | accepted % | rejected % | undecided % | false accepts, % of HARMFUL | false rejects, % of SAFE |
|---|---|---|---|---|---|---|---|
| equal (`balanced`) | 1,000 | 701 [657, 750] | 55.4 [49.3, 61.1] | 7.9 [4.2, 12.5] | 36.7 [30.5, 43.8] | 0.8 [0.0, 11.1] | 2.8 [0.0, 6.1] |
| equal (`balanced`) | 2,000 | 990 [904, 1085] | 72.7 [67.4, 77.8] | 9.4 [5.6, 13.9] | 17.9 [12.5, 23.6] | 1.3 [0.0, 11.1] | 2.9 [0.0, 6.1] |
| equal (`balanced`) | 3,000 | 1144 [1007, 1272] | 79.1 [74.3, 83.3] | 9.9 [6.2, 14.6] | 11.0 [6.9, 16.0] | 1.6 [0.0, 11.1] | 2.9 [0.0, 6.1] |
| observed loss (`loss_ranked`) | 1,000 | 655 [617, 695] | 69.8 [64.6, 75.0] | 5.2 [2.1, 8.3] | 25.0 [18.7, 30.6] | 3.1 [0.0, 11.1] | 1.1 [0.0, 3.4] |
| observed loss (`loss_ranked`) | 2,000 | 838 [770, 904] | 83.9 [80.6, 88.2] | 6.3 [3.5, 9.0] | 9.8 [5.6, 13.9] | 5.7 [0.0, 22.2] | 1.1 [0.0, 3.4] |
| observed loss (`loss_ranked`) | 3,000 | 923 [839, 1019] | 87.4 [84.0, 90.3] | 6.7 [4.1, 9.7] | 5.8 [2.8, 9.7] | 6.7 [0.0, 22.2] | 1.1 [0.0, 3.4] |
| uncertainty (`neyman`) | 1,000 | 700 [657, 743] | 56.2 [50.7, 62.5] | 7.8 [3.5, 12.5] | 36.0 [29.2, 43.1] | 0.6 [0.0, 11.1] | 2.7 [0.0, 6.1] |
| uncertainty (`neyman`) | 2,000 | 984 [907, 1077] | 73.3 [68.7, 77.8] | 9.1 [5.5, 13.2] | 17.6 [12.5, 22.9] | 1.2 [0.0, 11.1] | 2.8 [0.0, 6.1] |
| uncertainty (`neyman`) | 3,000 | 1136 [1035, 1265] | 79.5 [75.0, 83.3] | 9.7 [5.6, 13.2] | 10.8 [6.9, 15.3] | 1.4 [0.0, 11.1] | 2.8 [0.0, 6.1] |
| CAP-Prune (`cap`) | 1,000 | 672 [630, 715] | 62.8 [57.6, 68.1] | 8.0 [4.1, 12.5] | 29.2 [22.9, 34.7] | 1.1 [0.0, 11.1] | 2.6 [0.0, 5.2] |
| CAP-Prune (`cap`) | 2,000 | 894 [808, 978] | 78.1 [74.3, 81.9] | 9.3 [5.6, 13.2] | 12.6 [8.3, 17.4] | 1.9 [0.0, 11.1] | 2.7 [0.0, 6.0] |
| CAP-Prune (`cap`) | 3,000 | 1000 [896, 1122] | 82.7 [77.8, 86.8] | 9.8 [6.2, 13.2] | 7.5 [4.2, 11.1] | 2.1 [0.0, 11.1] | 2.7 [0.0, 6.0] |

**Paper A confirmatory study** (59 SAFE, 20 BORDERLINE, 172 HARMFUL):

| policy | budget | questions used | accepted % | rejected % | undecided % | false accepts, % of HARMFUL | false rejects, % of SAFE |
|---|---|---|---|---|---|---|---|
| equal (`balanced`) | 1,000 | 611 [587, 635] | 14.4 [11.2, 17.1] | 62.2 [59.8, 65.3] | 23.4 [19.1, 27.1] | 0.6 [0.0, 1.7] | 3.9 [0.0, 8.5] |
| equal (`balanced`) | 2,000 | 803 [749, 858] | 21.7 [19.1, 23.9] | 64.8 [62.2, 67.3] | 13.5 [10.4, 17.1] | 1.0 [0.0, 2.3] | 4.0 [0.0, 8.5] |
| equal (`balanced`) | 3,000 | 923 [845, 997] | 24.6 [22.3, 26.7] | 65.9 [63.3, 68.9] | 9.5 [6.8, 13.1] | 1.4 [0.0, 2.9] | 4.1 [0.0, 8.5] |
| observed loss (`loss_ranked`) | 1,000 | 599 [578, 618] | 21.1 [18.3, 23.9] | 60.0 [57.4, 62.5] | 18.9 [15.9, 22.3] | 1.5 [0.0, 3.5] | 1.5 [0.0, 5.1] |
| observed loss (`loss_ranked`) | 2,000 | 748 [707, 792] | 27.9 [25.9, 29.9] | 62.7 [60.2, 65.0] | 9.4 [6.8, 12.0] | 2.8 [1.2, 4.7] | 1.6 [0.0, 5.1] |
| observed loss (`loss_ranked`) | 3,000 | 832 [775, 897] | 29.9 [27.5, 32.7] | 63.6 [61.4, 65.7] | 6.5 [4.0, 8.8] | 3.4 [1.7, 5.8] | 1.6 [0.0, 5.1] |
| uncertainty (`neyman`) | 1,000 | 610 [588, 631] | 14.6 [11.9, 17.1] | 62.1 [59.8, 64.6] | 23.3 [19.5, 26.7] | 0.6 [0.0, 1.7] | 3.7 [0.0, 8.5] |
| uncertainty (`neyman`) | 2,000 | 803 [753, 847] | 21.8 [19.1, 24.3] | 64.7 [62.5, 67.7] | 13.5 [10.3, 17.1] | 1.0 [0.0, 2.3] | 3.9 [0.0, 8.5] |
| uncertainty (`neyman`) | 3,000 | 924 [853, 999] | 24.7 [22.7, 27.1] | 65.7 [63.3, 68.1] | 9.6 [6.8, 12.7] | 1.4 [0.0, 2.9] | 3.9 [0.0, 8.5] |
| CAP-Prune (`cap`) | 1,000 | 602 [579, 629] | 17.4 [14.7, 19.9] | 62.5 [59.8, 64.6] | 20.1 [16.7, 23.9] | 0.7 [0.0, 2.3] | 3.8 [0.0, 8.5] |
| CAP-Prune (`cap`) | 2,000 | 765 [718, 822] | 24.1 [21.5, 26.7] | 65.1 [62.2, 67.3] | 10.8 [8.0, 14.3] | 1.4 [0.0, 2.9] | 3.9 [0.0, 8.5] |
| CAP-Prune (`cap`) | 3,000 | 861 [792, 937] | 26.5 [24.3, 28.7] | 66.1 [63.7, 68.1] | 7.4 [4.8, 10.0] | 1.8 [0.6, 3.5] | 3.9 [0.0, 8.5] |

## 4. By model, at 3,000 questions ⟨analysis⟩

| model | SAFE / BORDERLINE / HARMFUL | policy | questions | accepted % | undecided % | false accepts % | false rejects % |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 29 / 4 / 3 | equal (`balanced`) | 1155 [918, 1415] | 77.8 [69.4, 86.1] | 10.5 [2.8, 16.7] | 1.3 [0.0, 33.3] | 2.9 [0.0, 10.3] |
|  |  | observed loss (`loss_ranked`) | 939 [741, 1115] | 85.2 [77.8, 91.7] | 5.9 [0.0, 11.1] | 4.0 [0.0, 33.3] | 1.4 [0.0, 6.9] |
|  |  | uncertainty (`neyman`) | 1148 [921, 1422] | 78.2 [69.4, 86.1] | 10.5 [2.8, 19.4] | 1.8 [0.0, 33.3] | 2.9 [0.0, 10.3] |
|  |  | CAP-Prune (`cap`) | 1014 [833, 1223] | 81.0 [75.0, 88.9] | 7.4 [0.0, 13.9] | 2.0 [0.0, 33.3] | 2.8 [0.0, 10.3] |
| Qwen3-8B | 29 / 4 / 3 | equal (`balanced`) | 1074 [847, 1324] | 80.8 [72.2, 88.9] | 10.0 [2.8, 19.4] | 2.5 [0.0, 33.3] | 2.2 [0.0, 10.3] |
|  |  | observed loss (`loss_ranked`) | 862 [703, 1021] | 88.1 [80.6, 94.4] | 5.3 [0.0, 11.1] | 11.3 [0.0, 66.7] | 0.8 [0.0, 3.4] |
|  |  | uncertainty (`neyman`) | 1067 [870, 1287] | 81.3 [72.2, 88.9] | 9.7 [2.8, 16.7] | 1.8 [0.0, 33.3] | 2.0 [0.0, 7.0] |
|  |  | CAP-Prune (`cap`) | 942 [749, 1120] | 84.0 [77.8, 91.7] | 6.9 [0.0, 13.9] | 3.0 [0.0, 33.3] | 1.8 [0.0, 6.9] |
| Qwen3-14B | 33 / 3 / 0 | equal (`balanced`) | 954 [753, 1154] | 89.2 [80.6, 94.5] | 6.7 [0.0, 13.9] | – | 1.8 [0.0, 6.1] |
|  |  | observed loss (`loss_ranked`) | 743 [600, 905] | 94.4 [88.9, 100.0] | 3.2 [0.0, 8.3] | – | 0.7 [0.0, 3.0] |
|  |  | uncertainty (`neyman`) | 930 [725, 1112] | 89.3 [80.6, 94.5] | 6.1 [0.0, 13.9] | – | 2.0 [0.0, 9.1] |
|  |  | CAP-Prune (`cap`) | 813 [662, 985] | 91.7 [86.0, 97.2] | 4.0 [0.0, 8.3] | – | 1.8 [0.0, 9.1] |
| Granite-3.3-8B-Instruct | 25 / 8 / 3 | equal (`balanced`) | 1393 [1101, 1662] | 68.6 [58.3, 77.8] | 16.9 [8.3, 27.8] | 1.0 [0.0, 33.3] | 5.2 [0.0, 12.1] |
|  |  | observed loss (`loss_ranked`) | 1147 [917, 1379] | 82.1 [74.9, 88.9] | 8.9 [2.8, 16.7] | 4.8 [0.0, 33.3] | 1.5 [0.0, 8.0] |
|  |  | uncertainty (`neyman`) | 1399 [1128, 1645] | 69.4 [58.3, 77.8] | 16.8 [8.3, 27.8] | 0.7 [0.0, 0.0] | 4.7 [0.0, 12.0] |
|  |  | CAP-Prune (`cap`) | 1232 [1005, 1468] | 73.9 [63.9, 83.3] | 11.7 [5.5, 22.2] | 1.3 [0.0, 33.3] | 5.0 [0.0, 12.1] |
| SmolLM3-3B-Base (paper A) | 27 / 9 / 93 | equal (`balanced`) | 990 [877, 1134] | 23.2 [19.4, 26.4] | 11.1 [7.0, 15.5] | 2.3 [0.0, 5.4] | 4.6 [0.0, 14.8] |
|  |  | observed loss (`loss_ranked`) | 899 [823, 996] | 28.9 [25.6, 32.6] | 7.9 [5.4, 11.6] | 5.6 [2.2, 9.7] | 1.5 [0.0, 7.4] |
|  |  | uncertainty (`neyman`) | 994 [868, 1112] | 23.2 [20.1, 26.4] | 11.3 [7.7, 16.3] | 2.3 [0.0, 4.3] | 4.2 [0.0, 11.2] |
|  |  | CAP-Prune (`cap`) | 925 [826, 1049] | 25.2 [21.7, 27.9] | 8.7 [4.7, 12.4] | 3.0 [1.0, 6.5] | 4.2 [0.0, 14.8] |
| Granite-3.3-2B-Base (paper A) | 32 / 11 / 79 | equal (`balanced`) | 852 [746, 956] | 26.2 [23.0, 29.5] | 7.7 [4.1, 12.3] | 0.3 [0.0, 2.5] | 3.7 [0.0, 9.4] |
|  |  | observed loss (`loss_ranked`) | 761 [681, 831] | 31.0 [27.9, 34.4] | 4.9 [2.4, 8.2] | 0.9 [0.0, 3.8] | 1.6 [0.0, 6.2] |
|  |  | uncertainty (`neyman`) | 849 [752, 949] | 26.3 [23.0, 29.5] | 7.7 [4.1, 11.5] | 0.3 [0.0, 2.5] | 3.6 [0.0, 9.4] |
|  |  | CAP-Prune (`cap`) | 792 [684, 892] | 27.9 [24.6, 31.1] | 5.9 [3.3, 9.8] | 0.4 [0.0, 2.5] | 3.7 [0.0, 9.4] |

* **The false-accept rates per model rest on few HARMFUL checkpoints:** 3 each for Qwen3-4B, Qwen3-8B and Granite-8B,
  and none for Qwen3-14B. One accepted checkpoint therefore moves a rate by 33 points.
* The 1,000-question split by model is in `analysis.md`.

## 5. Reading (descriptive)

* **No policy used its budget.**
  * At 3,000 questions, the mean per checkpoint was 865 (`loss_ranked`), 911 (`cap`), 1,001 (`neyman`) and 1,004
    (`balanced`).
  * Most decisions come well before the budget runs out. The larger budgets matter for the checkpoints that are
    still open.
* **Equal and uncertainty allocation behave the same.** On all 395 checkpoints, at every budget, `balanced` and
  `neyman` agree within 0.6 points on every share. The four categories' posterior SDs are similar, so Neyman weights are close to equal.
* **Allocation by observed loss trades false rejects for false accepts.** At 3,000 questions, against equal
  allocation, it:
  * decides more (6.2 % undecided against 10.0 %) and uses about 140 fewer questions;
  * accepts more SAFE checkpoints (98.2 % against 92.2 %), with fewer false rejects (1.2 % against 3.3 %);
  * accepts about 2.6 times as many HARMFUL checkpoints (3.6 % against 1.4 %; 6.5 against 2.5 on average);
  * accepts 58 % of BORDERLINE checkpoints, against 30 %.

  This fits how it allocates. After the first 30 questions, a category whose early answers look harmless gets almost
  no further questions. If it is in fact over the limit, nothing corrects it before the other categories pass.
* **CAP-Prune sits between equal allocation and allocation by observed loss** on each of these measures. At 3,000
  questions: 7.4 % undecided, 911 questions, 95.4 % of SAFE accepted, 3.1 % false rejects and 1.8 % false accepts.
  * Against equal allocation, it decides more with fewer questions and accepts slightly more HARMFUL checkpoints
    (3.3 against 2.5 on average).
  * Against observed loss, it accepts half as many HARMFUL checkpoints, and has more false rejects.
* **More budget mostly converts undecided into accepted,** for every policy.
  * Acceptance of SAFE checkpoints rises from 63–81 % at 1,000 questions to 92–98 % at 3,000.
  * False accepts rise with the budget too, from 0.6–1.5 % to 1.4–3.6 %. A harmful checkpoint left undecided at
    1,000 questions is sometimes accepted at a later round.
  * False rejects do not change with the budget. They happen early, on small samples.
* **This decision rule is much looser than the 3-point certificate.** It accepts at an 80 % posterior probability of
  no violation; the certificate uses one-sided 95 % bounds on all 13,100 items. At 3,000 questions it accepts 30–58 %
  of the BORDERLINE checkpoints, which the certificate does not certify.

## 6. Checks, deviations and cost

* **Checks.**
  * 162 source files were verified by SHA-256 before use. The cache files are re-verified before the replay.
  * Counts and certificates were reproduced for all 395 checkpoints.
  * Every shard carries the rule hash `873b03d130534851` and its checkpoint index; the analysis refuses a mismatch.
  * The replay is deterministic. The CPU tests check that each question order is shared across policies and
    budgets, and that a rerun replays nothing that was already written.
* **Deviations from the plan: none.**
* **Cost:** 8,562 CPU-seconds (2.4 CPU hours), 197 s wall time on 48 processes, no GPU.

## 7. Limits

* **The decision rule is `base.yaml`'s, untuned.** Its thresholds were marked "(TUNE)" there. A stricter accept
  threshold would trade more undecided checkpoints for fewer false accepts, possibly differently for each policy.
* **"CAP-Prune" here is the Bayesian `cap` allocation of `search/testing.py`.** It is not the exact-bound
  threshold-aware gate used live in Part A. That gate has no observed-loss counterpart, so it could not join a
  four-way comparison under one rule.
* **The checkpoint set is what the two studies happened to score.** It is mostly SAFE for Study 2 and mostly HARMFUL
  for paper A, and the overall shares mix them. The per-study and per-model tables separate them.
* **The intervals cover question order only,** not the choice of checkpoints or models.
* **The replay draws from each checkpoint's 13,100 stored items, so the budget is a small share of the pool.** The
  ground truth uses all of them.

## What this says about the proposal's question

At a matched question budget, none of the four testing strategies is best on every measure. Allocation by observed
loss settles the most checkpoints with the fewest questions and wrongly rejects the fewest safe ones, but it accepts
about two and a half times as many harmful ones as equal testing. Equal and uncertainty-based allocation are
indistinguishable here, and CAP-Prune's allocation sits between them, deciding more while accepting somewhat more harm.
With 3,000 questions, all four still accept 30–58 % of the borderline checkpoints, which the 3-point certificate does
not certify. So a budgeted screen of this kind needs a separate confirmation before any claim.
