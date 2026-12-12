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
