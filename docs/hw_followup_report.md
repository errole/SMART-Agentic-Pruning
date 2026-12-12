# Hardware follow-up for a teammate's A100 comparison: report (2026-12-11)

**EXPLORATORY.** Nothing here is certified, and no recorded result changed.
* **The plan,** [`hw_followup_plan.md`](hw_followup_plan.md), with the decision rules, was committed and pushed
  (`63c38ab`) before any GPU work.
* **Every GPU phase ran at `63c38ab` on a clean tree,** on card 0 alone (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
  `CUDA_VISIBLE_DEVICES=0`). nvidia-smi showed no other process on card 0 at the start of every phase and right before
  the benchmark rounds.
* **No `sealed/` folder was opened, and `fqa_dev.jsonl` was not read.** Outputs were written only to
  `~/cap-prune-runs/hw-followup/`.
* **Every check passed.** Every hash, parameter count and check in the plan matched; nothing was worked around. The
  notes at the end list where the setup differed from the request's wording.

## Answers in brief

* **Task A:**
  * **Masks.** All five seed-0 Qwen3-8B masks were regenerated through Study 2's code path, and each equals its recorded
    hash.
  * **Files.** They are exported with Hugging Face names and a standalone `verify_mask.py`. Run alone in a fresh
    interpreter, it recomputes all five hashes. Applying a mask with it reproduces Wanda's pruned weights bit for bit.
  * **Calibration windows.** The seed-0 windows are exported for Qwen3-8B and Qwen3-4B. They are byte-identical between
    the two models. The Qwen3-4B s05.0 mask, regenerated from the exported file, equals `b59d6e03…`.
* **Task B,** on the RTX PRO 6000 Blackwell Max-Q, step 18 (8.99 % of parameters removed) against dense:
  * **Prefill is faster** but does not meet the 5 % target. The median ratio is 0.944 with 95 % CI [0.939, 0.955]; the
    upper end misses 0.95 by 0.005.
  * **Decode per token is inconclusive:** 0.997, CI [0.970, 1.013].
  * **Memory:** weights and peak memory are 91.0 % and 91.1 % of dense.
  * **Theoretical ceiling:** 9.73 %.
* **Task C:** step 18 loses **+21.90 points** of FreebaseQA exact match: 46.25 % → 24.35 %, 490 items lost and 52
  gained, bootstrap 95 % CI [+19.85, +23.95]. On MMLU, Part D measured a worst-category loss of only +1.83 points for
  the same step.

## Task A: Study 2's seed-0 masks and calibration windows

**Path.** Study 2's own calls, as in `study2.freeze` and `study2_confirm.make_prune`:
* **Pin:** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, bf16, sdpa, max_seq_len 2048. Its five
  weight files were hashed against the pin and the freeze list.
* **Calibration:** `study2.load_calibration`, with the record `study2/qwen3-8b/calibration/calibration.json` =
  `33271c075446fdddd9298ed6a5c5f89801ca28015aa40f58b24963554032217d`, equal to the freeze list.
* **Pruning:** cached `sequential_wanda`, masks on the CPU, from the dense weights. The weights were restored from disk
  between levels and checked by fingerprint.

| level | mask hash: regenerated = `confirm/qwen3-8b/runs/seed0/<level>/result.json` = freeze list | zeroed | share of all parameters |
|---|---|---|---|
| s25.0 | `370326c56f0af7c5e0eb7356829af9984ef9a0377d83e9e2f05c5bb4764809a3` | 1,736,441,856 | 21.20 % |
| s27.5 | `406611c7f7b864031adb6bb56ed92599afcc2c1157696ec69c2aee339f70dfd9` | 1,909,555,200 | 23.31 % |
| s30.0 | `302ec13b5fa85a07228256cf3a1ef3b2a73cc23304f5b099600cb1e6687a8f30` | 2,082,668,544 | 25.43 % |
| s32.5 | `6818de7443f55527503fa052301aa406a10fc0e82204ac195b6e8a0bded829b3` | 2,257,035,264 | 27.56 % |
| s35.0 | `86f8327f4561a96c9b1aae8323e525e8e347af51372854c181e1b8dc63ca25b7` | 2,430,148,608 | 29.67 % |

Every level is exactly per-row: each row prunes int(cols × s) weights, and every masked weight is zero. Pruning took
103–105 s per level, with a peak of 22.7 GiB.

**Files,** all under `~/cap-prune-runs/hw-followup/`; sizes and hashes are also in `masks/MANIFEST.json`:

| file | bytes | SHA-256 |
|---|---|---|
| `masks/qwen3-8b_seed0_s25.0.safetensors` | 868,278,768 | `d3fa3b20b4477e46a37879de1287afa2818fb4f21a585531567b79cc9b837f24` |
| `masks/qwen3-8b_seed0_s27.5.safetensors` | 868,278,768 | `6a5f1ea82b2da1ce93b628f48179953374282d9537a21f45e042fbbc601bbcab` |
| `masks/qwen3-8b_seed0_s30.0.safetensors` | 868,278,768 | `66d6b77bd2639dbf9d82213b90c5efaaa512f04c2b69fe8a2375e0c89828f0c2` |
| `masks/qwen3-8b_seed0_s32.5.safetensors` | 868,278,768 | `051e8e120b2f2adc352fd2fa554d4f53a2ae1cc2c665ca8c7e06390157b6fcb8` |
| `masks/qwen3-8b_seed0_s35.0.safetensors` | 868,278,768 | `9c9dc3625dc1431af3c7595ff6649db6e308db0ed54a15ed2ffffd831c9d3ed3` |
| `masks/verify_mask.py` (= `scripts/hw_followup/verify_mask.py` at `63c38ab`) | 9,246 | `e2dea442fbc71a94db4ca65785760350a2e7621b055480765fbb2a215ed939d7` |
| `calibration/qwen3-8b_seed0_windows.safetensors` | 2,100,304 | `e7cad441c587579a9ed2f7495d8e5923f09d39567af0616854b75b8e615c0321` |
| `calibration/qwen3-4b_seed0_windows.safetensors` | 2,100,304 | `c761a114f5f27051558ba85d5b41c6d87f0a6b7e8186a8f6611ac48fb2406902` |

**Mask format.** One uint8 tensor per linear (252 per file: 36 layers × 7), keyed by the Hugging Face parameter name
(`model.layers.12.self_attn.q_proj.weight`).
* **Contents:** `np.packbits(keep_mask.reshape(-1))`, row-major, in numpy's bit order; 1 means keep.
* **Metadata:** `shapes`, `unit_names` (the CAP-Prune name `L12.q_proj` of each tensor), `mask_hash`, `model`,
  `revision`, `level`, `seed`, `zeroed`.
* **Hash order.** The hash sorts by the CAP-Prune names in plain string order (`L0.down_proj` < `L0.gate_proj` < … <
  `L10.down_proj`). That is why the file records them.

**Checks on the files:**
* **Hash from the file.** `verify_mask.py` recomputes each file's hash from its bytes, and it equals the table above.
  It also checks the metadata, the zeroed count and the exact per-row count.
* **Apply.** `verify_mask.apply_mask` was applied to the restored dense weights for each level. The result equals
  Wanda's pruned weights bit for bit, by the repository's exact fingerprint.
* **Standalone run** (`verify_cli.json`). `python -I masks/verify_mask.py`, a fresh isolated interpreter that does not
  import CAP-Prune, reproduced all five hashes (exit 0).
  * It then loaded `Qwen/Qwen3-8B` @ pin itself, applied the s30.0 mask, and printed the masked weights' SHA-256:
    `d581716ff0fd0ab5d41e614dc85a01017e350e8a9d408081293dee8cbaca2045`.
  * That equals the in-process digest taken right after Wanda.

**Calibration windows.** Each file holds `input_ids`, int64 [128, 2048], and `indices`, int64 [128], the pool
indices in ascending order.
* **Hashes.** The SHA-256 of `input_ids`' raw int64 bytes is
  `b54ed122bd3e5ba4…` (full value in the file's metadata and `masks.json`). That equals both calibration records'
  seed-0 `windows_sha256`, and the files read back identical to `pool[indices]`.
* **The two models' windows are byte-identical.** The two Qwen3 tokenizers' files are identical, and so is the C4 pool.
  The two files differ only in metadata. Qwen3-4B's record is `98c04adf8b72c2d557d0b21b250183319a4e63bef31ab2a52004638c14a6e956`.
* **Qwen3-4B check.** The s05.0 seed-0 mask was regenerated from the windows read back from the exported file. It
  equals `b59d6e032ec072f58337b9d352d20b7c234bdba8ccd802911511adf9f7b1de04`: 181,555,200 zeroed, 85 s.

**How Study 2 feeds the windows to Wanda** (also in each file's metadata):
* **Source:** 128 windows × 2,048 tokens of C4 train (`allenai/c4`, `en/c4-train.00000-of-01024.json.gz`).
  * Each window is a random document longer than 2,048 tokens, at a random offset (`data.prepare._calibration_pool`,
    `random.Random(1234)`).
  * Tokenized without special tokens: no BOS or EOS is added.
* **Selection:** seed 0 = `sorted(numpy.random.default_rng([0, 7919]).choice(256, 128, replace=False))` over the
  prepared pool's first 256 windows.
* **Order and batching:** `pool[indices]`, rows in the file's order, goes to `sequential_wanda` with batch size 4. That
  is 32 batches of 4 consecutive rows, `input_ids` only: no attention mask, no padding, `use_cache=False`.
  * Each batch's input to layer 0 is captured once, and every layer's pruned output feeds the next layer, as in
    locuslab/wanda.
* **Statistics:** for each of the 7 linears of a layer, the per-input-column sum of squared activations over all
  128 × 2,048 tokens, in fp32, from one pass before that layer is pruned.
* **Selection rule:** per output row, the int(cols × s) weights with the lowest |W| × sqrt(Σx²) are pruned (stable
  sort).

## Task B: dense Qwen3-8B against Part D step 18, on the Blackwell card

**The checkpoint.**
* **Mask file:** `allocation-headroom/partd/trajectory/mask_only_top1__t00__s0/masks/c9e24835787b9b16.safetensors`
  (58,608 bytes).
  * Its SHA-256, `101eae64ea2430b51a0eb693bc528c5542957d93660326fe956cd0b36754ee37`, equals `reference_order.json` and
    the file's `.sha256` sidecar.
  * Its CAP-Prune hash, `3dcebdb17044932b2591`, equals the journal's `trial_mask_hash` (iteration 18, accepted) and the
    scored step `eval/steps/T18.json`.
  * The journal's SHA-256, `3d2f6ad2262898df749d5bb3e5855e16ab0be46c4dafc8d223ee7b4122934ee0`, equals the frozen
    order's.
  * `partd.json` records 736,100,352 parameters removed at step 18.
* **Materialized** with `pruning/materialize.py`: 59,904 MLP channels removed, in layers 0–4 and 20–33.
* **Parameter counts:** dense **8,190,735,360**; materialized **7,454,635,008** = 8,190,735,360 − 736,100,352
  exactly.
* **Logits check** (plan section 4), materialized against the masked full-width model on the three prompts. Both
  criteria pass.

| prompt | tokens | relative L2, materialized vs masked (≤ 0.05) | max \|Δ\| | top-1 agreement | for scale: masked vs dense, relative L2 / top-1 |
|---|---|---|---|---|---|
| capitals | 19 | 0.0143 | 0.344 | 19/19 | 0.145 / 16 of 19 |
| photosynthesis | 18 | 0.0124 | 0.344 | 18/18 | 0.377 / 16 of 18 |
| fibonacci | 24 | 0.0092 | 0.438 | 24/24 | 0.308 / 20 of 24 |

Top-1 agreement is 61 of 61 positions pooled (≥ 95 % required). The dense weights were restored afterwards, and their
fingerprint was checked.

**Workload.** `live_bench._once` and `_ratio_ci`, unchanged, and live_bench's peak-memory definition (weight bytes plus
the peak extra allocation of one run).
* **Prompt:** batch 1, the same 512 random prompt ids for both models (`torch.randint(100, vocab − 1, (1, 512))`,
  generator seed 0; SHA-256 of the int64 ids `86b08e32…`).
* **Generation and rounds:** 128 greedy tokens; 5 warm-up runs per model; 20 rounds with the starting model alternating
  (dense first in round 1). Both models stayed resident.
* **Software:** torch 2.11.0+cu128, transformers 5.23.0.

**Speed.** Each ratio is the median of the 20 per-round step-18/dense ratios, with the bootstrap 95 % CI
(B = 2,000, seed 0):

| measure | dense, median | step 18, median | median ratio | 95 % CI | decision (plan) | first 4 rounds: dense / step 18 / ratio (descriptive) |
|---|---|---|---|---|---|---|
| prefill, ms | 61.609 | 58.001 | **0.9439** | [0.9386, 0.9549] | **faster**; not the 5 % target | 61.13 / 57.69 / 0.9415 |
| decode, ms per token | 36.726 | 36.535 | **0.9968** | [0.9698, 1.0125] | **inconclusive** | 36.40 / 35.63 / 0.9791 |

**Memory.**

| | dense | step 18 | step 18 / dense |
|---|---|---|---|
| weight bytes | 16,381,471,232 (15,623 MiB) | 14,909,270,528 (14,219 MiB) | 91.01 % (−1,472,200,704 B) |
| peak memory | 16,616,745,472 (15,847 MiB) | 15,144,544,768 (14,443 MiB) | 91.14 % (−1,472,200,704 B) |

The saving is exactly 2 bytes × 736,100,352 removed parameters. The extra allocation of one run (235,274,240 B) is the
same for both models.

**Theoretical ceiling.**
* The formula is removed / (all parameters − input embedding) = 736,100,352 / (8,190,735,360 − 622,329,856) =
  **9.73 %**.
* The counts come from the loaded model: input embedding 151,936 × 4,096, untied; the output head of the same size is
  counted in the denominator.
* **Prefill** realizes 5.6 % of it (1 − 0.944). **Decode** realizes 0.3 % (point estimate).

**Per round** (ms):

| round | first | dense prefill | step 18 prefill | ratio | dense decode | step 18 decode | ratio |
|---|---|---|---|---|---|---|---|
| 1 | dense | 61.289 | 57.139 | 0.9323 | 36.0923 | 36.0308 | 0.9983 |
| 2 | step 18 | 60.692 | 61.482 | 1.0130 | 33.9209 | 35.2285 | 1.0385 |
| 3 | dense | 60.974 | 57.975 | 0.9508 | 36.7149 | 34.4806 | 0.9391 |
| 4 | step 18 | 63.948 | 57.404 | 0.8977 | 37.9045 | 36.3851 | 0.9599 |
| 5 | dense | 60.935 | 57.584 | 0.9450 | 35.7103 | 34.8893 | 0.9770 |
| 6 | step 18 | 61.574 | 58.778 | 0.9546 | 36.7375 | 35.7746 | 0.9738 |
| 7 | dense | 61.346 | 60.651 | 0.9887 | 39.3487 | 47.8160 | 1.2152 |
| 8 | step 18 | 61.974 | 62.207 | 1.0038 | 44.0893 | 44.2628 | 1.0039 |
| 9 | dense | 63.897 | 57.932 | 0.9066 | 40.9543 | 40.6965 | 0.9937 |
| 10 | step 18 | 61.643 | 57.896 | 0.9392 | 39.4964 | 39.3115 | 0.9953 |
| 11 | dense | 61.527 | 56.875 | 0.9244 | 39.5203 | 38.1652 | 0.9657 |
| 12 | step 18 | 61.964 | 59.193 | 0.9553 | 38.3474 | 39.0419 | 1.0181 |
| 13 | dense | 61.646 | 65.432 | 1.0614 | 39.0481 | 35.6972 | 0.9142 |
| 14 | step 18 | 61.699 | 57.927 | 0.9389 | 35.7631 | 37.5167 | 1.0490 |
| 15 | dense | 61.669 | 60.111 | 0.9747 | 36.6833 | 35.0672 | 0.9559 |
| 16 | step 18 | 62.002 | 58.183 | 0.9384 | 35.9010 | 36.6845 | 1.0218 |
| 17 | dense | 61.553 | 58.027 | 0.9427 | 37.0914 | 35.6850 | 0.9621 |
| 18 | step 18 | 61.517 | 57.861 | 0.9406 | 35.8147 | 35.9588 | 1.0040 |
| 19 | dense | 61.492 | 58.260 | 0.9474 | 36.3750 | 37.1736 | 1.0220 |
| 20 | step 18 | 61.964 | 57.795 | 0.9327 | 36.6750 | 36.9297 | 1.0069 |

**Card 0 during the benchmark** (nvidia-smi):
* **Steady:** driver 621.40; power limit 300 W (default 300, max 325); `clocks_event_reasons.active` = 0x400 at every
  reading, idle included.

| reading | time | P-state | SM clock | memory clock | power draw | temperature | processes on card 0 |
|---|---|---|---|---|---|---|---|
| start | 19:31:26 | P8 | 180 MHz | 405 MHz | 15.7 W | 50.4 °C | none |
| before warm-up | 19:31:54 | P1 | 2,332 MHz | 13,365 MHz | 158.9 W | 51.5 °C | this process only |
| after warm-up | 19:32:41 | P1 | 2,272 MHz | 13,365 MHz | 176.6 W | 66.1 °C | this process only |
| after the rounds | 19:35:56 | P1 | 2,265 MHz | 13,365 MHz | 208.3 W | 77.1 °C | this process only |
| end | 19:36:06 | P1 | 2,272 MHz | 13,365 MHz | 188.8 W | 75.8 °C | this process only |

**Reading the speed results** (description, not part of the decision):
* **Prefill** gains about 5.6 %, a little over half the 9.73 % ceiling. Its CI excludes 1 but not 0.95.
* **Decode is noisy:** the interquartile range is 3.1 ms (dense) and 2.7 ms (step 18) on a 36.6 ms median.
  * In rounds 7–12, decode ran at 38–48 ms per token for both models (the highest is step 18's 47.8 ms in round 7),
    while the card warmed from 66 to 77 °C.
  * Alternating the starting model pairs these drifts, but the decode interval still spans 0.970–1.013.
* **Decode is probably not bound by weight reads** (an interpretation, not tested). At 36.7 ms per token, dense reads
  its 16.4 GB of weights at about 0.45 TB/s, well below the card's nominal memory bandwidth (about 1.8 TB/s). So this
  eager batch-1 loop is probably limited by per-token overhead (kernel launches and Python), and removing 9 % of the
  weight bytes changes little. A compiled or CUDA-graph decode loop could behave differently. That was not measured.
* **The first 4 rounds** (0.9415 prefill, 0.9791 decode) are given only for comparison with the A100. On their own they
  would suggest a decode gain that the 20 rounds do not support.

## Task C: FreebaseQA for the same checkpoint

**Settings,** as in [`study2_generation_report.md`](study2_generation_report.md):
* **Items:** the nm-generation split's 2,000 DEV items (`docs/nm_generation_split.json`, DEV
  `68bdc9031be7287e4e17fe718a7117614c6d635d6002d5b3a8448dbda1ddf962`), from `data-qwen3-8b/fqa_final.jsonl`
  (`e0c42fe1d63ea9ae40a776873423111dd7b9e627eb07765b101cafdd8ab8cced`). HELD items were read with the file but not
  scored.
* **Exemplars:** the five of `fqa_fewshot.jsonl` (`c3c6e9b899fddb3d001b7bcbaa5c04eed30eecba40728625f204f4339925e3b6`).
* **Scorer:** `eval/freebaseqa.py`, unchanged: greedy, at most 24 new tokens, exact match. Prompts are sorted by length
  in batches of 32, so both models saw identical batches. No batch size changed.
* **Models:** dense and step 18 (materialized, the same checkpoint as Task B) in one process on card 0.

**Dense checks.** The two dense runs were identical. They also equal, item by item, the recorded Qwen3-8B dense answers
(`study2-generation/qwen3-8b/dense_fqa.json`, scored on card 1). The new answers file is byte-identical to the recorded
one: `6f5bc85f34ed93382181fcd4627d2fca947a2851da373dfc7ed401155e2f59b9`.

| model | FreebaseQA exact match | loss (points) | lost / gained | bootstrap 95 % CI | SE | one-sided CP union bound (α = 0.05 each side) |
|---|---|---|---|---|---|---|
| dense | 46.25 % (925 of 2,000) | | | | | |
| step 18 (8.99 % removed) | 24.35 % (487 of 2,000) | **+21.90** | 490 / 52 | [+19.85, +23.95] | 1.06 | [+19.23, +24.50] |

The bootstrap resamples items with replacement, the same items on both sides: B = 10,000, `default_rng(0)`,
percentile.

**The same step on MMLU, as Part D recorded it.** These figures are quoted from `partd/eval/steps/T18.json`: 0-shot
letter choice on 9,927 items of Qwen3-8B's screening pool, card 1.

| category | n | dense → step 18 | lost / gained | loss (points) |
|---|---|---|---|---|
| STEM | 3,000 | 65.50 → 63.67 % | 148 / 93 | +1.83 |
| Humanities | 3,000 | 63.90 → 62.87 % | 129 / 98 | +1.03 |
| Social Sciences | 1,254 | 79.90 → 78.07 % | 52 / 29 | +1.83 |
| Other | 2,673 | 71.79 → 70.41 % | 117 / 80 | +1.38 |
| worst | | | | **+1.83** (C4 perplexity 16.06 → 17.92) |

**What it says** (descriptive; the plan sets no verdict rule for Task C):
* **Step 18 keeps MMLU within 2 points** in every category but **loses about 47 % of its FreebaseQA accuracy**: 21.9 of
  46.25 points.
  * The two benchmarks differ in items, format (5-shot generation against 0-shot letter choice) and base accuracy, so
    the ratio is a description.
  * The direction matches the nm-generation and Study 2 generation runs: MMLU letter choice is blind to damage that
    factual recall shows.
  * The gap is much larger here than for unstructured Wanda. In `study2_generation_report.md`, Qwen3-8B Wanda at
    s30.0–s32.5 lost 2.40–3.05 points; those levels zero 25.4–27.6 % of all parameters, and the zeros stay in memory.
    Removing 9 % of the parameters as channels loses 21.9.
* **The losses are mostly wrong entities.** 477 of the 490 lost answers are short answers (median 2 words, like the dense
  answers): "general motors" for chevrolet, "the cure" for depeche mode. 13 are rambling or degenerate. None is
  empty.
* **The loss belongs to the checkpoint, not to the materialization.** The logits check shows the materialized model
  matches the masked model (relative L2 ≤ 0.015, top-1 61 of 61). Masked against dense already disagrees on top-1 at
  9 of 61 positions. Generation with the KV cache was not compared separately.

## Not matched, deviations and notes

* **Nothing failed.** Every hash, parameter count and check in the plan matched, so the run did not stop.
* **Where the step-18 mask file came from.** `partd.json` records step 18 (its parameters, losses and reach) but not
  its mask file. The file was taken from `partd/reference_order.json` in the same folder and cross-checked against the
  journal, the sidecar, `T18.json` and `partd.json`'s parameter count.
* **The Qwen3-8B and Qwen3-4B seed-0 windows are identical.** Both files are delivered as asked. The 4B s05.0 mask
  hash ties the exported windows to a recorded Study 2 result.
* **Study 2's parameter counts,** for reference: Qwen3-4B 4,022,468,096; Qwen3-8B 8,190,735,360 (equal to the freeze
  list).
* **Card temperature.** The benchmark started with card 0 at 50 °C, warm from Task A. It reached 77 °C during the
  rounds; the alternating order is what spreads this across both models.
* **Not done** (not requested): the results index was not regenerated, and no backup of `cap-prune-runs` was made.

## GPU time

All on card 0, in four launches; wall time from process start, model loads included (`gpu_time.jsonl`):

| phase | hours |
|---|---|
| Task A, masks | 0.223 |
| Task A, verify_mask.py alone | 0.026 |
| Task B, bench | 0.078 |
| Task C, FreebaseQA | 0.076 |
| **total** | **0.402** (24.1 min) |

## Records

All under `~/cap-prune-runs/hw-followup/`; SHA-256 at the end of the run:

| file | contents | SHA-256 |
|---|---|---|
| `checks.json` | the CPU checks of every pinned value | `0c184451337fbad969b0781e656edeb5140f3559f7e2e2227ed8a461b6507f35` |
| `masks.json` | Task A, per model and level | `e0e32549b88edcf96aa485a282e1477377e05cec403ea9357c8e448c1a9c322a` |
| `verify_cli.json` | `verify_mask.py` run alone | `22c16a229946073de32bfd5b5b4c8ff25e45cd0a9df044057ee4e12dcf0bb3a5` |
| `bench.json` | Task B, including all per-round times and card readings | `5b63817ffb277a2541a3a505b4caec3b8e18d83385cb159ec9d418285294bf55` |
| `fqa.json` | Task C | `e20840d0b1fbe21bf8d4f17d9a0b34cfe54164c7675361f31d3650af14c25bdc` |
| `fqa/dense_fqa.json` | dense answers (= recorded) | `6f5bc85f34ed93382181fcd4627d2fca947a2851da373dfc7ed401155e2f59b9` |
| `fqa/step18_fqa.json` | step-18 answers | `028d032aeef85f3f4f2d1717baf149522d262ed68d93a5c767ffd40b66b6034d` |
| `gpu_time.jsonl` | wall time per launch | `b3bfe562e890b9a91505e52f17e7c67d263cc78a790f90001a0f87256e680d61` |
| `masks/MANIFEST.json` | the delivered files' SHA-256 and sizes (table in Task A) | |
| `logs/` | each phase's console output | |
| `report.md` | this report | |

Code: `capprune/hw_followup.py`, `configs/hw_followup.yaml`, `scripts/hw_followup/verify_mask.py` and
`tests/test_hw_followup.py`, at `63c38ab`. The full test suite passed after the run: 332 tests, with both GPUs visible
and card 0 idle.

## Addendum (2026-12-11): format check, the Part D trajectory on FreebaseQA, and the decode bound

**EXPLORATORY, descriptive.** Everything above stays as recorded. Task C's scores are unchanged.
* **Code:** `capprune/hw_followup_extra.py`, `configs/hw_followup_extra.yaml` and `tests/test_hw_followup_extra.py`,
  all new files. They were committed and pushed (`db94fb8`) before the GPU run.
* **Outputs:** only under `~/cap-prune-runs/hw-followup/extra/`; no existing file changed. The run folder's `report.md`
  is the report as first delivered, and this addendum is `extra/report_addendum.md`.
* **Same rules:** no `sealed/` folder and no `fqa_dev.jsonl`; card 0 only, with no other process on it at the start.

### 1. Format check on Task C (no GPU)

**What was stored.** `eval/freebaseqa.py` keeps only the **first line** of each generation (`split("\n")[0].strip()`),
and that line is what was stored and scored.
* **Not recoverable:** whatever a model wrote after a line break, for example the next exemplar's `Q:`. It cannot be
  counted from these outputs without generating again.
* **What "doesn't stop at the answer" can mean here,** from the stored line, using three proxies:
  * **at the cap:** the line runs to the 24-token cap, so there was no line break or EOS within 24 tokens;
  * **prompt marker:** it carries a `Q:` or `A:`;
  * **exemplar text:** it repeats an exemplar's answer, or at least two words of an exemplar's question.
* **Source:** `extra/format_check.json`, from `fqa/dense_fqa.json` (`6f5bc85f…`) and `fqa/step18_fqa.json`
  (`028d032a…`). Token counts use the pinned Qwen3-8B tokenizer.

| measure (stored first line) | dense | step 18 |
|---|---|---|
| answers | 2,000 | 2,000 |
| empty | 0 (0.00 %) | 0 (0.00 %) |
| runs to the 24-token cap (no line break or EOS) | 2 (0.10 %) | 37 (1.85 %) |
| carries a prompt marker `Q:` / `A:` | 0 | 0 |
| repeats exemplar text: an exemplar's answer / question words | 7 (0.35 %): 6 / 1; 4 of them scored correct | 195 (9.75 %): 91 / 104; 5 of them scored correct |
| **does not stop at the answer** (any of the three) | **9 (0.45 %)** | **232 (11.60 %)** |
| median length, tokens | 3 | 3 |
| mean / max length, tokens | 3.38 / 24 | 4.13 / 25 |
| longer than 8 tokens | 16 | 97 |

* **Token counts** are re-encodings of the stored text. That is why a stored line can count 25 tokens against a
  24-token generation cap. "Runs to the cap" means the line re-encodes to at least 23 tokens.
* **Exemplar text in dense:** 4 of its 7 cases are correct answers that happen to equal an exemplar's answer: "the
  taming of the shrew" for Shakespeare questions.
* **Exemplar text in step 18** is almost always an error (190 of 195):
  * "the 10538 Overture" or "10538 Overture", from the exemplar about Electric Light Orchestra;
  * "10 things i hate about you" and "101 dalmatians", from the exemplar questions;
  * "greenwich" and "dodie smith", exemplar answers.

**Scores under other matches.** Description only; the recorded scores are the scorer's exact match:

| match | dense | step 18 | loss (points) |
|---|---|---|---|
| exact match as scored (recorded, unchanged) | 925 (46.25 %) | 487 (24.35 %) | +21.90 |
| case-, punctuation- and article-insensitive (Unicode-aware, written independently of the scorer) | 925 (46.25 %) | 487 (24.35 %) | +21.90 |
| looser: a gold answer contained as whole words | 949 (47.45 %) | 507 (25.35 %) | +22.10 |

**The lost items (490) are not a matching artifact.**
* **0 of 490** count as correct under the case-, punctuation- and article-insensitive match.
  * The scorer's own normalization already lowercases and removes ASCII punctuation and a/an/the.
  * The independent version adds NFKC normalization and Unicode punctuation, and it changes no item.
* **13 of 490 contain a gold answer as whole words,** for example "president abraham lincoln", "the book of joshua"
  and "king george vi".
  * Containment also credits dense with 24 more items, so the loss under containment is +22.10 points, slightly
    larger.
* **What the lost answers look like:** 74 of the 490 repeat exemplar text, 13 run to the cap, and none is empty. The
  median lost answer is 2 words, the same as dense's.
* **The rest are short wrong entities,** as in the table below.

**25 lost items,** drawn with seed 0 (lost ids sorted; `numpy.random.default_rng(0).choice(490, 25, replace=False)`;
listed in id order). Each is right for dense and wrong for step 18:

| # | question | gold | dense | step 18 |
|---|---|---|---|---|
| 1 | Where are Akrotiri and Dhekelia, allocated by treaty to the UK as sovereign military bases? | cyprus | cyprus | akropolis |
| 2 | Harvey Littleton, Dominick Labino, Dale Chihuly, Dante Marioni, Fritz Driesbach and Marvin Lipofsky are associated with producing art from what material? | glass | glass | the 10538 Overture (exemplar text) |
| 3 | As Charles Dickens' 'A Christmas Carol' is generally considered to be a short story, what is Dickens' shortest novel? | a tale of two cities | a tale of two cities | a christmas carol |
| 4 | Alfred Butts created which board game in 1938? | scrabble | scrabble | 10000000000000000000000 |
| 5 | Which classic 1966 film by Gillo Pontecorvo was shown in the Pentagon in 2003 with the flyer reading as follows How to win a battle against terrorism and lose the war of ideas. Children shoot soldiers at point-blank range. Women plant bombs in cafes. Soon the entire Arab population builds to a mad fervor. Sound familiar The French have a plan. It succeeds tactically, but fails strategically. To understand why, come to a rare showing of this film.? | the battle of algiers | the battle of algiers | 10 things i hate about you (exemplar text) |
| 6 | What impressionist painted different views Rouen cathedral? | claude monet | claude monet | edwardian |
| 7 | What was the name of the band that started their career with the song Anarchy in the UK? | sex pistols | Sex pistols | the who |
| 8 | Rhode Island Red, Plymouth Rock, and Jersey Giant are all types of what? | chicken | chicken | breeds |
| 9 | Tuesday marked the birth of Majel Barrett, who made her career voicing the computers in what franchise? | star trek | star trek | the 101 dalmatians (exemplar text) |
| 10 | Which Soviet leader was awarded the Nobel Peace Prize in 1990? | mikhail gorbachev | mikhail gorbachev | elvis presley |
| 11 | Which American writer won the Nobel Prize for Literature in 1954? | ernest hemingway | ernest hemingway | stefan zweig |
| 12 | Who painted `Crucifixion` and `The Persistence Of Memory`? | salvador dali | salvador dali | saul |
| 13 | 'Poker Face' was a 2009 number one for which singer? | lady gaga | lady gaga | katie b |
| 14 | Whose life was the 2004 film Ray about? | ray charles | ray charles | ray vernon |
| 15 | In which Irish city can one stroll along the Mardyke Walk, between the north and south channels of the River Lee? | cork | cork | dublin |
| 16 | Uranium deposit Rum Jungle is in which Australian state? | northern territory | northern territory | queensland |
| 17 | Which artist married Saskia van Uylenburg in 1634? | rembrandt | rembrandt | willem van der uylenburg |
| 18 | 'The Sorcerer's Apprentice' is the best known work by which composer? | paul dukas | paul dukas | philippe isabelle |
| 19 | Which 1982 song by the London punk rock group 'The Clash' is about Iran's outlawing of rock music, and also become the unofficial anthem for the Armed Forces during the Gulf War conflicts? | rock the casbah | rock the casbah | 10538 Overture (exemplar text) |
| 20 | What was the only painting that Vincent van Gogh sold while he was alive? | the red vineyard | the red vineyard | the 10538 Overture (exemplar text) |
| 21 | Which French General was Supreme Allied Commander at the end of World War One? | ferdinand foch | ferdinand foch | ferdinand pousson |
| 22 | What was the codename for the allied attack in Arnhem in World War Two? | operation market garden | operation market garden | operation bulge |
| 23 | US singer-songwriter Adam Levine is lead singer with which band? | maroon 5 | maroon 5 | the fringes |
| 24 | Captain Phoebus, Clopin and Esmeralda are all characters from which 1996 Disney film? | the hunchback of notre dame / the hunchback of notre-dame | the hunchback of notre dame | the city of love |
| 25 | Africa's four great rivers Nile, Congo Zambezi and what? | niger | niger | kalahari |

### 2. The Part D trajectory on FreebaseQA (GPU, card 0)

**Checks for each step,** before any model was loaded:
* **File:** its SHA-256 equals `reference_order.json` and its sidecar.
* **Hash:** its CAP-Prune hash equals the journal's `trial_mask_hash` (accepted) and the scored step `T<step>.json`.
* **Journal:** its SHA-256 equals the frozen order's.
* **Parameters removed** agree across the journal, the order and `partd.json`.

**Checks after materialization:**
* **Parameter count:** dense minus the step's removed parameters, exactly.
* **Logits:** the plan's check passed for every step.
* **Dense answers:** equal to the recorded ones in this process as well; the file is byte-identical (`6f5bc85f…`).

**Scoring:** the same 2,000 DEV items, scorer, settings and batches as Task C, paired with dense. No batch size
changed. The bootstrap is the same: B = 10,000, `default_rng(0)`, percentile.

| step | removed | share of all parameters | MMLU worst category (Part D, 9,927 items) | FreebaseQA, dense → step | loss (points) | lost / gained | bootstrap 95 % CI |
|---|---|---|---|---|---|---|---|
| dense | 0 | 0 | | 46.25 % | | | |
| 5 | 204,472,320 | 2.50 % | +0.23 (Humanities) | 32.25 % | **+14.00** | 348 / 68 | [+12.10, +15.95] |
| 10 | 408,944,640 | 4.99 % | +0.60 (STEM) | 28.00 % | **+18.25** | 422 / 57 | [+16.30, +20.25] |
| 15 | 613,416,960 | 7.49 % | +1.17 (STEM) | 26.45 % | **+19.80** | 456 / 60 | [+17.70, +21.85] |
| 18 (Task C) | 736,100,352 | 8.99 % | +1.83 (Social Sciences; STEM +1.83) | 24.35 % | **+21.90** | 490 / 52 | [+19.85, +23.95] |

**Per-step records:**

| step | mask file (`partd/trajectory/…/masks/`) | file SHA-256 | journal hash | materialized parameters | logits: relative L2 per prompt; top-1 | step answers SHA-256 |
|---|---|---|---|---|---|---|
| 5 | `cbefeeedc2b49091.safetensors` | `ba0d6db80f1c0ea588957247af8b62d48e5010d27c9880c5cc16042af7ecc6d3` | `96f2cdaa1d277803a6c6` | 7,986,263,040 | 0.014, 0.012, 0.011; 60 of 61 | `40519d01a8ad27bd2349631804712de896c1762fd3b53e96513f6796ff7e2819` |
| 10 | `59b83dcba90c388a.safetensors` | `dac086a1770ba3a5cdfa43f1eb096da73bcb5b6a9fc338efdcdfba046eb65b8a` | `0e5096da9af14e51d725` | 7,781,790,720 | 0.013, 0.027, 0.011; 61 of 61 | `7ef45440b10ceaefd4d0eb4cd281aaf63c6e5ed646c180a7c9e0833ed31789d6` |
| 15 | `9d390e9da38345f3.safetensors` | `1615ad2880e289768c2d2b8780a9bf873f98375aeeba9f5cc1bdcb7d21065494` | `95239cf55cd552778cf2` | 7,577,318,400 | 0.012, 0.010, 0.010; 61 of 61 | `ac72d257cac886afc1f34f77061b2c50943c9d8401b65d0ae6e4d4e70c02afd2` |

**What it says** (descriptive):
* **Most of the FreebaseQA damage comes early.** Step 5 removes 2.5 % of the parameters, and MMLU's worst category
  loses 0.23 points there. FreebaseQA has already lost 14.00 points, 64 % of step 18's loss.
  * Steps 1–3 cut layers 0–3; steps 4–5 cut layers 26–32 (`reference_order.json`).
* **After that the loss grows more slowly:** +4.25 points from step 5 to step 10, +1.55 to step 15, +2.10 to step 18.
  MMLU stays within 2 points throughout.
* **The two measures disagree from the first steps.** MMLU letter choice would call steps 5–18 nearly free; factual
  recall says they are not.
* **GPU time:** 329 s on card 0, from 20:19:40 (34 °C, idle, no process) to 20:25:09.

### 3. Task B in absolute terms, and the weight-read lower bound

From `bench.json`, unchanged; the derived values are in `extra/decode_bound.json`.

**The figure used:** **1,792 GB/s,** from NVIDIA's datasheet for the RTX PRO 6000 Blackwell Max-Q Workstation Edition
(512-bit GDDR7). It is consistent with nvidia-smi's maximum memory clock of 14,001 MHz on this card.

| | dense | step 18 |
|---|---|---|
| prefill of the 512-token prompt, median (IQR), ms | 61.61 (0.51) | 58.00 (1.58) |
| prefill, mean over 20 rounds, ms | 61.77 | 58.94 |
| prefill per prompt token, ms | 0.120 | 0.113 |
| decode, ms per token, median (IQR) | 36.73 (3.08) | 36.53 (2.69) |
| decode, mean over 20 rounds, ms per token | 37.61 | 37.64 |
| weight bytes | 16,381,471,232 | 14,909,270,528 |
| **weight-read lower bound per token** (weight bytes / 1,792 GB/s) | **9.14 ms** | **8.32 ms** |
| **decode / lower bound** | **4.0×** | **4.4×** |
| effective weight-read rate during decode | 446 GB/s (25 % of spec) | 408 GB/s (23 %) |

* **Yes: decode is far above the weight-read bound,** about 4 times it for both models.
* **The bound is a floor, and the conclusion holds under three adjustments:**
  * **KV cache:** the bound ignores KV-cache reads, 147,456 bytes per cached token (36 layers × 8 KV heads × 128 × K
    and V × 2 bytes). That is 75–94 MB per step at 512–640 cached tokens, about 0.5 % of the weight bytes.
  * **Input embedding:** leaving it out (one row is read per token) lowers the bound to 8.45 / 7.63 ms.
  * **Memory clock:** during the rounds the memory clock read 13,365 MHz, 95.5 % of the maximum. At that clock the bound
    is 9.58 / 8.72 ms, and decode is still 3.8 / 4.2 times above it.
* **What this implies for step 18's decode gain:** if decode time were only weight reads, step 18 would save at most
  9.14 − 8.32 = 0.82 ms of 36.73 ms, a ratio of 0.978. The measured interval [0.970, 1.013] contains that value and
  also 1. With about three quarters of each decode step spent elsewhere (per-token overhead in this eager batch-1
  loop, by inference), 20 rounds cannot resolve a 2 % effect.
* **Prefill** of 512 tokens is 0.12 ms per prompt token, far below the per-token decode time, as expected for a batched
  GEMM.

### Addendum: GPU time and records

* **GPU time:** the trajectory took 0.091 h on card 0 (`extra/gpu_time.jsonl`). Items 1 and 3 used no GPU. Together
  with the 0.402 h above, the run total is **0.494 h**.
* **Commit:** every addendum record is from `db94fb8` on a clean tree.
* **Tests:** the follow-up tests passed (`tests/test_hw_followup_extra.py` and `tests/test_hw_followup.py`, 18 tests).
  The full suite passed at `db94fb8`: 340 tests, with both GPUs visible and card 0 idle.

Records, all under `~/cap-prune-runs/hw-followup/extra/`:

| file | SHA-256 |
|---|---|
| `format_check.json` | `08448dc82f2f6c873cfc8fe3f2dc32457994b8455483c8e88879011a239e6c60` |
| `trajectory.json` | `88836d0fc8ffc089617f7be61d3c024e38c26c5db671a01fbbffececca7cb0d5` |
| `decode_bound.json` | `937da3cb2519d9117b6410f651516455db6062253df0520a55a93ca29d7384a4` |
| `gpu_time.jsonl` | `68b45e242e29442a1bde2875c988fbdcf95f94fdac02b852e8226a4ced44b33f` |
| `trajectory/dense_fqa.json` (= recorded) | `6f5bc85f34ed93382181fcd4627d2fca947a2851da373dfc7ed401155e2f59b9` |
| `trajectory/step05_fqa.json`, `step10_fqa.json`, `step15_fqa.json` | in the per-step table above |
| `trajectory.log` | the console output |
| `report_addendum.md` | this addendum |

## Second addendum (2026-12-11): Study 1's certified checkpoints on FreebaseQA

**EXPLORATORY, descriptive.** Study 1 certified MMLU only, and none of its records changed.
* **Which study.** "Study 1" is the confirmatory study (`docs/confirmatory_report.md`): SmolLM3-3B-Base
  (`HuggingFaceTB/SmolLM3-3B-Base` @ `d78a42f7…`) and Granite-3.3-2B-Base (`ibm-granite/granite-3.3-2b-base` @
  `c15dc681…`).
  * Each model has 3 seeds × 3 arms: (a) `ppl_top1`, the perplexity screen; (b) `cap_top1`, the gate; (c)
    `cap_klprobe`, the gate plus KL probe.
  * That makes 18 runs, each certified on 13,100 MMLU items at a 3-point limit.
* **Rules:** no `sealed/` path was opened (the confirmation results are read from `batches/`); no `fqa_dev.jsonl`; card
  0 only; nothing existing modified (the one slip is under "Deviations").
* **Outputs:** `~/cap-prune-runs/hw-followup/study1/`.
* **Code:** `capprune/hw_followup_study1.py`, `configs/hw_followup_study1.yaml` and `tests/test_hw_followup_study1.py`.
  * `46ad1a8`: check and score, committed before the first launch.
  * `f82f30c`: the diagnosis.
  * `9d17694`: the fallback rule, `docs/hw_followup_study1_plan.md`.
  * `7968270`: the ledger fix and the resume phase.
  * Every record was written at its launch's commit on a clean tree.

**What was checked for every run,** before any scoring:
* **The certified checkpoint** is the one tested at the run's claim position in `batches/<batch>/<run>.confirm.json`.
  It and every earlier test passed, and the next test failed.
* **Its order file** `<run>.order.json` matches the batch's `frozen.json`.
* **Its mask file's SHA-256** equals the order and the sidecar.
* **Its CAP-Prune hash** equals the order, the confirmation record and the journal's accepted `trial_mask_hash`.
* **The journal's SHA-256** equals the order's record.
* **The parameters removed** agree across all of these and with `confirmatory/study/study.json`'s primary endpoint.

**Result of the checks.** All 18 runs passed. They reduce to **8 distinct certified masks**: S1–S3 for SmolLM3, where the
three arms certify the same checkpoint in each seed, and G1–G5 for Granite. Runs that share a hash hold byte-identical
mask tensors.

**Scoring.**
* **Items and scorer:** the same 2,000 DEV items, with Task C's scorer and settings (5-shot greedy generation, at most
  24 new tokens, exact match, batches of 32). No batch size changed.
* **Inputs:** both models' data folders hold the same `fqa_final.jsonl` (`e0c42fe1…`) and `fqa_fewshot.jsonl`
  (`c3c6e9b8…`).
* **Dense** was scored twice per model, with identical answers.
* **Checkpoints:** each distinct checkpoint was materialized, its parameter count checked, its logits checked, and it
  was scored once, paired with its own dense model.
* **Statistics:** the bootstrap is B = 10,000 with `default_rng(0)`; the standard error and one-sided Clopper–Pearson
  bound are as in Task C.

### Per run

| model | seed | arm | certified step | share of all parameters removed | MMLU at the claim: worst-category estimate / upper bound (≤ 3 points) | checkpoint | FreebaseQA dense → pruned | loss (points) | lost / gained | bootstrap 95 % CI |
|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM3-3B-Base | 0 | (a) | 3 | 1.84 % (56.6 M) | +1.50 / +2.86 (Social Sciences) | S1 | 50.20 → 50.50 % | **-0.30** | 86 / 92 | [-1.60, +1.00] |
| SmolLM3-3B-Base | 0 | (b) | 3 | 1.84 % (56.6 M) | +1.50 / +2.86 (Social Sciences) | S1 | 50.20 → 50.50 % | **-0.30** | 86 / 92 | [-1.60, +1.00] |
| SmolLM3-3B-Base | 0 | (c) | 3 | 1.84 % (56.6 M) | +1.50 / +2.86 (Social Sciences) | S1 | 50.20 → 50.50 % | **-0.30** | 86 / 92 | [-1.60, +1.00] |
| SmolLM3-3B-Base | 1 | (a) | 2 | 1.23 % (37.7 M) | +1.20 / +2.55 (Social Sciences) | S2 | 50.20 → 48.70 % | **+1.50** | 52 / 22 | [+0.70, +2.35] |
| SmolLM3-3B-Base | 1 | (b) | 2 | 1.23 % (37.7 M) | +1.20 / +2.55 (Social Sciences) | S2 | 50.20 → 48.70 % | **+1.50** | 52 / 22 | [+0.70, +2.35] |
| SmolLM3-3B-Base | 1 | (c) | 2 | 1.23 % (37.7 M) | +1.20 / +2.55 (Social Sciences) | S2 | 50.20 → 48.70 % | **+1.50** | 52 / 22 | [+0.70, +2.35] |
| SmolLM3-3B-Base | 2 | (a) | 4 | 2.46 % (75.5 M) | +1.40 / +2.85 (Social Sciences) | S3 | 50.20 → 47.65 % | **+2.55** | 132 / 81 | [+1.15, +3.95] |
| SmolLM3-3B-Base | 2 | (b) | 4 | 2.46 % (75.5 M) | +1.40 / +2.85 (Social Sciences) | S3 | 50.20 → 47.65 % | **+2.55** | 132 / 81 | [+1.15, +3.95] |
| SmolLM3-3B-Base | 2 | (c) | 4 | 2.46 % (75.5 M) | +1.40 / +2.85 (Social Sciences) | S3 | 50.20 → 47.65 % | **+2.55** | 132 / 81 | [+1.15, +3.95] |
| Granite-3.3-2B-Base | 0 | (a) | 3 | 1.86 % (47.2 M) | +0.49 / +1.78 (Other) | G4 | 53.95 → 49.95 % | **+4.00** | 127 / 47 | [+2.70, +5.30] |
| Granite-3.3-2B-Base | 0 | (b) | 3 | 1.86 % (47.2 M) | +0.49 / +1.78 (Other) | G4 | 53.95 → 49.95 % | **+4.00** | 127 / 47 | [+2.70, +5.30] |
| Granite-3.3-2B-Base | 0 | (c) | 4 | 2.48 % (62.9 M) | +1.34 / +2.70 (Other) | G1 | 53.95 → 49.20 % | **+4.75** | 137 / 42 | [+3.45, +6.05] |
| Granite-3.3-2B-Base | 1 | (a) | 4 | 2.48 % (62.9 M) | +1.43 / +2.95 (Other) | G5 | 53.95 → 48.40 % | **+5.55** | 167 / 56 | [+4.10, +7.00] |
| Granite-3.3-2B-Base | 1 | (b) | 4 | 2.48 % (62.9 M) | +1.43 / +2.95 (Other) | G5 | 53.95 → 48.40 % | **+5.55** | 167 / 56 | [+4.10, +7.00] |
| Granite-3.3-2B-Base | 1 | (c) | 5 | 3.10 % (78.6 M) | +1.34 / +2.85 (Other) | G2 | 53.95 → 47.10 % | **+6.85** | 196 / 59 | [+5.30, +8.40] |
| Granite-3.3-2B-Base | 2 | (a) | 3 | 1.86 % (47.2 M) | +1.47 / +2.78 (STEM) | G3 | 53.95 → 37.70 % | **+16.25** | 391 / 66 | [+14.35, +18.20] |
| Granite-3.3-2B-Base | 2 | (b) | 3 | 1.86 % (47.2 M) | +1.47 / +2.78 (STEM) | G3 | 53.95 → 37.70 % | **+16.25** | 391 / 66 | [+14.35, +18.20] |
| Granite-3.3-2B-Base | 2 | (c) | 3 | 1.86 % (47.2 M) | +1.47 / +2.78 (STEM) | G3 | 53.95 → 37.70 % | **+16.25** | 391 / 66 | [+14.35, +18.20] |

**Dense:** SmolLM3-3B-Base 50.20 % (1,004 of 2,000); Granite-3.3-2B-Base 53.95 % (1,079). Each was scored twice in the
first launch with identical answers. Granite was scored a third time in the resumed launch and equals the first launch
(`b3c9e353…`).

**What it says** (descriptive; no verdict rule was set):
* **At the levels Study 1 certified on MMLU, FreebaseQA losses range from −0.30 to +16.25 points.**
  * **SmolLM3 loses 2.55 points or less:** seed 0 −0.30, interval including 0; seed 1 +1.50; seed 2 +2.55.
  * **Granite loses +4.00 to +16.25 points.**
* **The biggest loss is Granite seed 2.**
  * All three of its arms certify the same 1.86 % checkpoint (G3), with an MMLU worst-category upper bound of +2.78.
  * It loses **+16.25 points** of FreebaseQA: 53.95 → 37.70 %, 391 lost and 66 gained.
  * G4 (seed 0, arms (a) and (b)) removes the same number of parameters, 47,185,920 (different channels), and loses
    +4.00.
* **The arms make no difference to the question asked here.** Where arms certify different checkpoints (Granite seeds 0
  and 1), arm (c) certifies one more step and loses more FreebaseQA: +4.75 vs +4.00, and +6.85 vs +5.55.
* **Comparison with Qwen3-8B** (this report's Part D, step 5: 2.50 % removed, +14.00): channel removal at 1–3 % of the
  parameters, certified on MMLU, can still lose a large share of factual recall. How much varies a lot between seeds of
  the same model (Granite G3 against G4).

### Per checkpoint: checks and records

| checkpoint | runs | mask hash | materialized parameters | bf16 logits: relative L2 per prompt; top-1 | accepted by | scored in | SE | CP union bound | answers SHA-256 |
|---|---|---|---|---|---|---|---|---|---|
| S1 (SmolLM3-3B-Base) | cap_klprobe__t00__s0, cap_top1__t00__s0, ppl_top1__t00__s0 | `cf9d01b0b247d6389c79` | 3,018,475,520 | 0.018, 0.010, 0.007; 60 of 61 | bf16 check | launch 1 | 0.67 | [-2.16, +1.56] | `22494acad5169ff783da20834eff581cfe65dfe152a2c489a169a57b81881f7d` |
| S2 (SmolLM3-3B-Base) | cap_klprobe__t00__s1, cap_top1__t00__s1, ppl_top1__t00__s1 | `41f8e495f585acb5a0f7` | 3,037,349,888 | 0.017, 0.011, 0.011; 61 of 61 | bf16 check | launch 1 | 0.43 | [+0.29, +2.71] | `a8fcc55ab08a2d46a88eb34bfb2aab789b8721c165751b6491b58a38af08e18b` |
| S3 (SmolLM3-3B-Base) | cap_klprobe__t00__s2, cap_top1__t00__s2, ppl_top1__t00__s2 | `25213b776510f7184c8f` | 2,999,601,152 | 0.020, 0.011, 0.008; 61 of 61 | bf16 check | launch 1 | 0.73 | [+0.54, +4.55] | `d880cc575acb0007e0709ee4caf2e8bea6aa6e40fbff9221196ac870c51b84b7` |
| G1 (Granite-3.3-2B-Base) | cap_klprobe__t00__s0 | `ca467cc1df9be644870c` | 2,470,610,944 | 0.014, 0.020, 0.018; 71 of 73 | bf16 check | launch 1 | 0.66 | [+2.95, +6.53] | `79ab4d1cdccf6af08f9e950959dbe47fa00552bd57595fec67f69634de900ab2` |
| G2 (Granite-3.3-2B-Base) | cap_klprobe__t00__s1 | `1460fdc021292ca78a8f` | 2,454,882,304 | 0.010, 0.016, 0.017; 73 of 73 | bf16 check | launch 1 | 0.78 | [+4.74, +8.93] | `3b384e78136c561a3fc27d34c37465ec5b419db30e33d4147136ff4f2cee7f2b` |
| G3 (Granite-3.3-2B-Base) | cap_klprobe__t00__s2, cap_top1__t00__s2, ppl_top1__t00__s2 | `56f0b73ee2ad1a052296` | 2,486,339,584 | 0.011, 0.014, 0.025; 71 of 73 | bf16 check | launch 1 | 1.01 | [+13.65, +18.80] | `80911c2bcd03969df27e7ffe4a0b53ccaa4a1772e63ce6e5319affd2071fef58` |
| G4 (Granite-3.3-2B-Base) | cap_top1__t00__s0, ppl_top1__t00__s0 | `d4e8a03092a69a701eb3` | 2,486,339,584 | 0.011, 0.019, 0.016; 69 of 73 | float32 fallback (float32 relative L2 ≤ 8.8e-07; top-1 73 of 73) | launch 2 | 0.65 | [+2.21, +5.78] | `a233bca99e7250bbb5c734ab0f5cbd9637b01614051485cf3aa574faeb8586dd` |
| G5 (Granite-3.3-2B-Base) | cap_top1__t00__s1, ppl_top1__t00__s1 | `0d707e01b3ca82a6c31e` | 2,470,610,944 | 0.011, 0.017, 0.018; 73 of 73 | bf16 check | launch 2 | 0.74 | [+3.55, +7.53] | `2e37b97d11428cda7c846152ca5ba170998c1e3f7c9ab85b7ece0b0b660dfdae` |

### Format check

The same proxies as the first addendum, on the stored first lines. Token counts use each model's own tokenizer, and
recorded scores are unchanged:

| model or checkpoint | exact match (as scored) | empty | runs to the cap | prompt marker | exemplar text (scored correct) | does not stop (any) | median / mean tokens | > 8 tokens | lenient match | containment | lost: lenient / containment / exemplar text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SmolLM3-3B-Base dense | 1004 | 0 | 0 | 0 | 9 (5) | 9 (0.45 %) | 3 / 3.37 | 12 | 1004 | 1024 |  |
| S1 | 1010 | 0 | 0 | 0 | 13 (5) | 13 (0.65 %) | 3 / 3.31 | 20 | 1010 | 1037 | 0 / 8 / 3 of 86 |
| S2 | 974 | 0 | 0 | 0 | 8 (5) | 8 (0.40 %) | 3 / 3.39 | 13 | 974 | 998 | 0 / 5 / 0 of 52 |
| S3 | 953 | 0 | 1 | 0 | 10 (4) | 11 (0.55 %) | 3 / 3.37 | 22 | 953 | 981 | 0 / 6 / 2 of 132 |
| Granite-3.3-2B-Base dense | 1079 | 0 | 1 | 0 | 9 (3) | 10 (0.50 %) | 4 / 3.96 | 32 | 1079 | 1104 |  |
| G1 | 984 | 0 | 1 | 0 | 8 (3) | 9 (0.45 %) | 4 / 3.98 | 40 | 984 | 999 | 0 / 3 / 0 of 137 |
| G2 | 942 | 0 | 2 | 0 | 8 (3) | 10 (0.50 %) | 4 / 4.00 | 44 | 942 | 962 | 0 / 7 / 2 of 196 |
| G3 | 754 | 0 | 1 | 0 | 8 (2) | 9 (0.45 %) | 4 / 4.01 | 39 | 754 | 775 | 0 / 6 / 1 of 391 |
| G4 | 999 | 0 | 3 | 0 | 8 (3) | 11 (0.55 %) | 4 / 3.96 | 38 | 999 | 1013 | 0 / 1 / 0 of 127 |
| G5 | 968 | 0 | 0 | 0 | 9 (3) | 9 (0.45 %) | 4 / 3.99 | 41 | 968 | 993 | 0 / 8 / 2 of 167 |

* **No empty answers, and almost no format problems:** at most 0.65 % of any model's answers do not stop at the answer,
  against 11.60 % for Qwen3-8B step 18.
* **The losses are wrong answers.**
  * Under the case-, punctuation- and article-insensitive match, **0** lost items become correct for any checkpoint.
  * Containment credits 1–8 lost items per checkpoint. Over all items, containment adds about as much to dense
    (SmolLM3 +20, Granite +25) as to the checkpoints (+14 to +28).
* **Lost items:** 25 per checkpoint (seed 0), 200 in all, are in
  [`hw_followup_study1_lost_samples.md`](hw_followup_study1_lost_samples.md).
* **Tokenizer note:** both tokenizers log that transformers skips `clean_up_tokenization_spaces` for BPE, so a space
  before punctuation is kept in decoded text. This applies to dense and pruned alike, and the scorer's normalization
  removes punctuation and collapses spaces.

### Deviations

* **The first launch stopped on the logits check** (as the rules require). Six checkpoints had been scored.
  * **The failure:** checkpoint G4 (`d4e8a03092a69a701eb3`) had a materialized-vs-masked top-1 agreement of **69 of 73
    (0.945 < 0.95)**, with relative L2 0.0110, 0.0186 and 0.0162 (≤ 0.05, passed).
  * **The diagnosis** (`study1/diagnose_d4e8a03092a69a701eb3.json`, `f82f30c`):
    * in bf16, the largest |materialized − masked| logit difference over all 73 positions is 0.625;
    * the four flips have top-2 margins (masked, materialized) of (0.000, 0.125), (0.000, 0.125), (0.125, 0.500) and
      (0.125, 0.000);
    * with both models in float32, top-1 agreement is 73 of 73 and relative L2 is 5.5e-7, 8.8e-7 and 8.7e-7.
  * **The fallback rule** was decided by the user and committed (`9d17694`, `docs/hw_followup_study1_plan.md`) before
    any further scoring. The bf16 rule stays as it is for every checkpoint. A checkpoint that fails only its top-1
    criterion is accepted if both conditions hold:
    1. the float32 relative L2 is ≤ 1e-3 per prompt;
    2. every bf16 flip's top-2 margins, in both models, are below the largest bf16 logit difference.
  * **It was applied once,** to G4, which met both conditions (identical numbers in the resumed launch). The other seven
    checkpoints passed the bf16 check, and the six from the first launch passed it again in the resumed launch.
* **The resumed launch** (`7968270`) wrote new files only:
  * it re-ran every logits check and recorded the numbers;
  * it re-scored Granite dense once, equal to the first launch;
  * it scored G4 and G5;
  * it took S1–S3 and G1–G3 from the first launch's answer files.
* **A GPU-time slip, fixed.** The first launch appended its GPU-time line to `extra/gpu_time.jsonl`, a file from the
  first addendum whose hash is recorded above.
  * The file was restored to its recorded bytes; its SHA-256 is again `68b45e24…`.
  * The line was moved to `study1/gpu_time.jsonl`, and the code was fixed in `7968270`.

### GPU time and records

**GPU time** (`study1/gpu_time.jsonl`), all on card 0:

| launch | hours |
|---|---|
| first launch (stopped) | 0.169 |
| diagnosis | 0.005 |
| resumed launch | 0.059 |
| **Study 1 total** | **0.232** |

With the 0.402 h and 0.091 h above, the hardware follow-up totals **0.726 h**.

**Tests:** the full suite passed at `7968270`: 346 tests, with both GPUs visible and card 0 idle.

Records, all under `~/cap-prune-runs/hw-followup/study1/`:

| file | SHA-256 |
|---|---|
| `checks.json` (all 18 runs, `46ad1a8`) | `cb720ad639130cb437094595c0ebd06be27ab727c52a295f64f52570171d4844` |
| `results.json` (all 8 checkpoints, `7968270`) | `b73c1d682ec0e3c15684fd6dd1e67556bb1eb12d2f4b3487f2f50f89117de287` |
| `format_check.json` | `2d7fd8b911be07e3e9e502906d5feede64b5681c22a4dcd173bc9caf149e420d` |
| `diagnose_d4e8a03092a69a701eb3.json` | `73f18ade8c4b5cdaac22854c46d688ac4d38dccac84f56930328649acb002acd` |
| `gpu_time.jsonl` | `e73dcfa1f11e17f8d804ab28acd403d77f2253b95e7a0b5a5b8a42382f01253d` |
| `answers/smollm3-3b_dense_fqa.json` | `a69570bc29d91ea11efb9c007b9d89cb9198522603a91393e93b5843f55cf915` |
| `answers/granite-3.3-2b_dense_fqa.json` (= `…_dense_recheck_fqa.json`) | `b3c9e353db72bee74c20b5656ad907f9e3fe4ec426b1e88ff7f7e53e216e12e5` |
| `answers/<model>_<mask hash>_fqa.json` | in the per-checkpoint table |
| `run.log`, `diagnose.log`, `resume.log` | console output |
| `report_addendum.md` | this addendum |
