# Study 2: registration and freeze record (2026-11-29)

**Status: FROZEN. No sealed item has been read. Confirmation has not run.**
* The plan is [`study2_plan.md`](study2_plan.md), registered at commit `f11067e` (2026-11-28).
* This record holds what the plan requires before confirmation:
  * the registration hashes and the admissibility results;
  * the freeze list and its hash;
  * the measured memory and time;
  * the revised GPU hours;
  * the arm A cost estimate.
* Nothing here is a result about pruning quality on MMLU. The only model outputs are C4 perplexities and the
  admissibility tests on the gate pools.

**Code and environment.**
* The freeze ran at commit `b71f68a`. The working tree differed from that commit only by an uncommitted `README.md`
  row: no code, config or plan change.
* GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB.
* torch 2.11.0+cu128.

**Run files:** `~/cap-prune-runs/study2/` (`<model>/freeze/model.json`, `<model>/freeze/levels/seed<s>_<level>.json`,
`freeze_list.json`, `tokens.json`, `cost.json`) and `~/cap-prune-runs/confirmatory/<model>/` (`registration.json`,
`admissibility.json`).

## 1. Registrations

SHA-256 of `~/cap-prune-runs/confirmatory/<key>/registration.json`, as committed in the plan (§1):

| key | split seed | registration | sealed |
|---|---|---|---|
| `qwen3-4b` | 2026112801 | `fdc4a931532179beec5b9e914b41f17ba6d07f869bebfa9472378759090b82a9` | 2026-11-28 at `3f26f64` |
| `qwen3-8b` | 2026112701 | `f96e8ef2739c316cba0c16626043d4f612e4d77106ac5074d32b8a68e4820a48` | 2026-11-27 |
| `qwen3-14b` | 2026112802 | `ce1acbf8cb59000b1581c66c891a40bd4488f08e6ad1121d59655fa0785bdf06` | 2026-11-28 at `3f26f64` |
| `granite-3.3-8b` | 2026112803 | `d3afea99366336ee245c72ef6358f7bfc3da33f0ab9077ca90d788a5419b6754` | 2026-11-28 at `3f26f64` |

* Each model has 13,100 sealed confirmation items, with no shortfall.
* The freeze list re-reads each registration and records these same hashes.

## 2. Admissibility (each model's first scoring)

Dense 0-shot accuracy on each model's gate pool (11,132 items). The thresholds are ≥ 40 % overall and ≥ 30 % per
category.

| model | overall | Humanities | Other | STEM | Social Sciences | admissible | seconds | run at |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 63.00 % | 58.37 % | 66.29 % | 62.09 % | 76.21 % | yes | 81 | `f11067e` |
| Qwen3-8B | 67.62 % | 63.71 % | 71.77 % | 65.99 % | 79.25 % | yes | 125 | `805b7a5` (2026-11-27) |
| Qwen3-14B | 71.85 % | 69.05 % | 74.46 % | 69.68 % | 85.43 % | yes | 223 | `f11067e` |
| Granite-3.3-8B-Instruct | 59.16 % | 59.65 % | 65.57 % | 53.30 % | 67.40 % | yes | 143 | `f11067e` |

The three new models were tested only after the plan was committed with their registration hashes (`f11067e`). No model
needs replacing.

## 3. The freeze

**What was frozen:** 4 models × 3 calibration seeds × 12 levels = **144 masks**, every one pruned from the dense weights
with the registered operator (plan §3). Each level record holds:
* its mask hash and zeroed count;
* its achieved layer sparsity and share of all parameters;
* its C4 validation perplexity;
* its calibration windows' hash, timings and peak memory.

**The freeze list:**
* file: `~/cap-prune-runs/study2/freeze_list.json`
* SHA-256: **`3600b6449b23ebdebc2ec56b0ea492e73d0f4dad02fc4209e859ffa692ce613d`**
* It also records each model's pin, weight-file hashes, registration hash, calibration pool hash and per-seed window
  hashes.
* It was written with the plan's commit (`f11067e`) and checked against every registration.
* **Before reading any sealed item, confirmation must verify this hash.** It must also verify that every regenerated mask
  equals its frozen hash; a level that differs is not scored (plan §3, §11).

### Checks, all passed

| check | Qwen3-4B | Qwen3-8B | Qwen3-14B | Granite |
|---|---|---|---|---|
| every row pruned to exactly int(columns × s), all 36 masks | yes | yes | yes | yes |
| every masked weight is zero in the live model, all 36 | yes | yes | yes | yes |
| dense restore between levels: bit checksum equal to the loaded weights (35 restores) | yes | yes | yes | yes |
| regeneration: seed 0 at 5 % pruned a second time gives the same hash | yes (`b59d6e032ec072f5`) | yes (`8bd43cadb4223969`) | yes (`b98738b2d8e01639`) | yes (`990c7d7c28a67da5`) |
| original (uncached) Wanda path at seed 0, 5 % gives the cached path's hash | yes | (checked in groundwork P1) | yes | yes |
| 36 distinct mask hashes | yes | yes | yes | yes |

**Qwen3-8B seed 0 reproduces the feasibility study's masks** (plan §3, change C). It uses the same windows, so it must
give the same masks at every shared level:

| level | freeze, seed 0 | feasibility run | equal |
|---|---|---|---|
| 5 % | `8bd43cadb4223969` | `8bd43cadb4223969` | yes |
| 10 % | `f1eb166d3a94ae0a` | `f1eb166d3a94ae0a` | yes |
| 15 % | `df1176fe82c6f6a0` | `df1176fe82c6f6a0` | yes |
| 20 % | `6b02fe382831a76e` | `6b02fe382831a76e` | yes |
| 25 % | `370326c56f0af7c5` | `370326c56f0af7c5` | yes |
| 30 % | `302ec13b5fa85a07` | `302ec13b5fa85a07` | yes |
| 35 % | `86f8327f4561a96c` | `86f8327f4561a96c` | yes |
| 40 % | `c2d4b1916f177015` | `c2d4b1916f177015` | yes |

(The first 16 hex digits are shown; `freeze_list.json` has the full hashes.)

**Shares.** At every level the zeroed count is the same in all three seeds, as the per-row floor count implies. The
shares of all parameters equal the plan's §7 accounting table at every level of every model: for example 33.91 % for
Qwen3-8B at 40 %, and 14.62 % for Granite at 15 %.

**Calibration.** The windows are as registered and checked before registration (plan §3).
* The three seeds' windows are disjoint.
* The three Qwen models share the window hashes (seed 0 `b54ed122bd3e5ba4…`, seed 1 `bfe2f67aa8f9bcbd…`, seed 2
  `261dc05b44641657…`).
* Granite has its own (`fb1b6cf9c70a8c33…`, `4db3d7e1fc5af350…`, `3903004cadc770f9…`).

### C4 validation perplexity (S4 is measured at every level here)

32 × 2,048 tokens of C4 validation, as in paper A. Where the three seeds differ by at least 0.005, the range is shown.

| level | Qwen3-4B | Qwen3-8B | Qwen3-14B | Granite-3.3-8B-Instruct |
|---|---|---|---|---|
| dense | 20.90 | 16.06 | 14.37 | 8.91 |
| 5 % | 20.93–20.94 | 16.05–16.06 | 14.38 | 8.90 |
| 10 % | 21.02 | 16.06 | 14.41–14.42 | 8.86–8.87 |
| 15 % | 21.12–21.15 | 16.07–16.08 | 14.45–14.46 | 8.89–8.90 |
| 17.5 % | 21.28–21.29 | 16.11–16.12 | 14.46–14.47 | 8.93 |
| 20 % | 21.31–21.40 | 16.14 | 14.50 | 8.95–8.96 |
| 22.5 % | 21.48–21.53 | 16.15–16.17 | 14.53–14.54 | 8.97–9.00 |
| 25 % | 21.60–21.66 | 16.22–16.24 | 14.58–14.60 | 9.04–9.10 |
| 27.5 % | 21.86–22.05 | 16.28–16.32 | 14.63–14.64 | **10.03–10.04** |
| 30 % | 21.99–22.16 | 16.35–16.41 | 14.72–14.73 | **9.40–10.14** |
| 32.5 % | 22.22–22.31 | 16.49–16.53 | 14.84–14.86 | 9.27–9.49 |
| 35 % | 22.76–22.79 | 16.66–16.69 | 14.97–14.99 | 9.65–10.32 |
| 40 % | 23.21–23.35 | 17.13 | 15.32–15.36 | 9.96–10.52 |

**Granite's perplexity is not monotone above 25 %, unlike the Qwen models'.**
* All three seeds jump by about 1.0 at 27.5 % (10.03–10.04), then fall back at 30 % in two seeds (9.47 and 9.40, against
  10.14).
* The masks pass every check above, so this is a property of the pruned model, not of the freeze.
* It is recorded as found and was not investigated: no item was scored to look at it. It is EXPLORATORY and enters no
  hypothesis. It is relevant when reading S4 and Granite's results.

## 4. Memory (measured; PyTorch allocated bytes)

| model | parameters | resident after load | dense perplexity peak | scoring-shaped peak, 16 × 2,048 | scoring-shaped peak, 128 × 256 | pruning peak (max of 36) | perplexity peak (max of 36) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 4.02 B | 8.1 GB | 13.8 GB | 10.8 GB | 10.7 GB | 15.2 GB | 13.8 GB |
| Qwen3-8B | 8.19 B | 16.4 GB | 22.1 GB | 20.0 GB | 19.9 GB | 24.4 GB | 22.1 GB |
| **Qwen3-14B** | 14.77 B | **29.5 GB** | **36.7 GB** | **34.4 GB** | **34.3 GB** | **39.6 GB** | **36.7 GB** |
| Granite-3.3-8B-Instruct | 8.17 B | 16.3 GB | 22.1 GB | 20.0 GB | 20.0 GB | 24.4 GB | 22.1 GB |

* **Qwen3-14B peaks at 39.6 GB, while pruning.** Its scoring-shaped forward passes (the 32,768-token budget, at both
  batch shapes) peak at 34.4 GB, with 35.8 GB reserved.
* Groundwork P2 projected about 44 GB, so there is more than 50 GB of headroom on the 96 GB GPU.
* The scoring-shaped passes ran on C4 text only.
* Masks are held on the CPU, with one resident copy of the model.

## 5. Time (measured)

| model | load | prune per level, mean (range) | restore | C4 perplexity | original-path prune (seed 0, 5 %) | all 36 levels, wall |
|---|---|---|---|---|---|---|
| Qwen3-4B | 11 s | 92 s (90–99) | 3.1 s | 12 s | 908 s | 1.39 h |
| Qwen3-8B | 13 s | 115 s (108–127) | 6.0 s | 14 s | — | 1.45 h |
| Qwen3-14B | 27 s | 167 s (167–170) | 11.1 s | 20 s | 1,715 s | 2.63 h |
| Granite-3.3-8B-Instruct | 19 s | 119 s (118–126) | 6.7 s | 15 s | 1,223 s | 1.85 h |

The original (uncached) path is about 10× slower here and gives the same masks (groundwork P1).

## 6. 5-shot token count and revised GPU hours (core study)

**Tokens.** Counted with the scorer's own encoding on each model's screening and gate pools. The sealed totals are
expected from the registered per-category and per-source composition: the sealed set is not read (`study2 tokens`).

**Scoring rate.** The identical-batch scorer's rate on Qwen3-8B in the feasibility run (232 µs per token, 0-shot) is
scaled by each model's measured admissibility rate relative to Qwen3-8B's.

**Pruning, restore and perplexity:** the freeze's measured means. Each level is pruned again at confirmation and its hash
checked.

| model | sealed tokens, 0-shot | sealed tokens, 5-shot (S3) | rate | dense 0-shot | per level (prune + restore + score + perplexity) | 3 seeds × 12 levels | S3 (dense + 3 claims) | total |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 1.30 M | 5.73 M | 150 µs | 3 min | 301 s | 3.01 h | 0.95 h | **4.02 h** |
| Qwen3-8B | 1.30 M | 5.76 M | 232 µs | 5 min | 436 s | 4.36 h | 1.49 h | **5.93 h** |
| Qwen3-14B | 1.30 M | 5.75 M | 412 µs | 9 min | 735 s | 7.35 h | 2.63 h | **10.13 h** |
| Granite-3.3-8B-Instruct | 1.52 M | 6.60 M | 226 µs | 6 min | 485 s | 4.85 h | 1.66 h | **6.60 h** |
| **core study** | | | | | | | | **26.7 h, within the 45-hour cap** |

* The registered estimate was about 28 h (plan §9). Qwen3-14B and Granite came out faster than registered. Qwen3-4B came
  out slower: its measured scoring speed is below what scaling by parameters gave.
* S3's 5-shot prompt gives most MMLU-CF items no exemplars (plan §6), so its token count is below a full 5-shot count.

## 7. Arm A: API cost estimate (CONDITIONAL; not run)

Arm A runs only if a paid API key for `gemini-3-flash-preview` is supplied before the core confirmation starts (plan
§4). The estimate below comes from the registered prompt format's token counts.

**Prompt.**
* It was built with `capprune.search.controller` for Qwen3-8B (36 blocks × 7 linears = 252 per-linear profiles, one
  feedback record, a 10-line history): 15,949 characters.
* At 2.41 characters per token, measured on 10 recorded Gemini calls, that is about 6,618 input tokens per call.

**Output.** From 13 recorded calls of the same controller:
* about 410 completion tokens plus about 6,058 thinking tokens per first call;
* 0.44 repair calls per first call, each about 450 completion plus 3,275 thinking tokens.

**Prices** (Gemini API paid tier, read 2026-11-28): $0.50 per million input tokens and $3.00 per million output
tokens, thinking included.

| run length | expected input | expected output | expected cost | upper bound |
|---|---|---|---|---|
| 21 iterations × 3 seeds | 0.60 M | 0.51 M | **$1.83** | $3.52 |
| 40 iterations × 3 seeds (the cap) | 1.15 M | 0.97 M | **$3.49** | **$6.70** |

* **The upper bound** assumes every call needs a repair and every response uses 8,192 output tokens.
* **Proposed spend cap: $15**, for the user's approval. That is about 2× the upper bound at the iteration cap, so it
  binds only if prices or response lengths differ from the record. The arm stops before a request would exceed it.
* **GPU:** about 7.5–12 h for the 3 seeds, plus 1–3 h of controller waiting, outside the core study's 26.7 h.
* **Note:** Google's pricing page lists `gemini-3-flash-preview` under its legacy Flash models. If it is withdrawn, or
  its version string changes during the arm, the arm stops and is reported incomplete. No other controller is
  substituted (plan §4).

## 8. Next

* **Confirmation waits for the user's go-ahead.** It is implemented to the plan and verifies the freeze-list hash above
  before reading any sealed item.
* **Arm A** runs only with the paid key, supplied before the core confirmation starts, and an approved spend cap.
  Otherwise it is recorded as "not run", and H4 as "not evaluated".
