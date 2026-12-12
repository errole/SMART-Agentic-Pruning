# Hardware follow-up for a teammate's A100 comparison: plan (2026-12-11)

**EXPLORATORY.** Nothing here is certified, and no recorded result changes.

This plan was committed and pushed before any GPU work. The code is `capprune/hw_followup.py`, the pinned values are
in `configs/hw_followup.yaml`, and the tests are in `tests/test_hw_followup.py`.

## 1. What is asked

A teammate measured on an NYU A100 and asked for three things:

* **Task A.** Study 2's seed-0 Qwen3-8B masks at 25, 27.5, 30, 32.5 and 35 %, and the seed-0 calibration windows of
  Qwen3-8B and Qwen3-4B, in a form usable outside this repository.
* **Task B.** Speed and memory on this machine's Blackwell card: dense Qwen3-8B against Part D step 18 (8.99 % of all
  parameters removed as MLP channels).
* **Task C.** FreebaseQA for the same step-18 checkpoint.

## 2. Rules

* **No sealed data.** No folder named `sealed/` is opened, listed or read, and `fqa_dev.jsonl` is never read.
* **Write location.** Outputs go only to `~/cap-prune-runs/hw-followup/`. Every other run folder and recorded result is
  read only.
* **Card 0 only,** run with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0`. Card 1 drives the display and
  had a driver reset during Part D.
  * Every GPU phase refuses unless the visible CUDA device's UUID is card 0's and nvidia-smi shows no other process on
    card 0.
  * Each phase records nvidia-smi's driver version, clocks, power limit and temperature at its start and end. The
    benchmark records them also right before warm-up, after warm-up and after the rounds.
* **Any mismatch stops the run.** If any hash, parameter count or check below does not match, the run stops and the
  mismatch is reported. Nothing is worked around.
* **Order:** `check` (CPU), then `masks` and `verify-cli` (Task A), `bench` (Task B), and `fqa` (Task C), one process at
  a time on card 0.
* **GPU time.** Each GPU phase appends its wall time to `gpu_time.jsonl`. The expected total is under 1.5 hours. If it
  passes 3 hours, the run stops and reports.

## 3. Task A: masks and calibration windows

**Path.** Study 2's own code path, as `study2.freeze` and `study2_confirm.make_prune` call it.
* **Pin:** `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, bf16, sdpa, max_seq_len 2048.
* **Weights:** the five weight files hashed against the pin and the freeze list.
* **Calibration:** `study2.load_calibration`. The record `study2/qwen3-8b/calibration/calibration.json` must hash to
  `33271c07…` (full value in the config) and equal the freeze list.
* **Pruning:** `sequential_wanda(model, PruneState(units, "unstructured", mask_device="cpu"), LiveDenseStore(units),
  pool[seed-0 indices], level, cfg, batch_size=4, cache_inputs=True, offload_masks=True)` on the dense weights. Between
  levels the weights are restored from disk, and the restore is checked by fingerprint.
* **Hash:** `unstructured_feasibility.mask_hash`.

**Checks.** Each regenerated hash must equal the recorded one in three places: the value in
`study2/confirm/qwen3-8b/runs/seed0/<level>/result.json`, the freeze list, and the config. The per-row count must be
exact, and every masked weight must be zero.

**Export.**
* **Mask files.** `masks/qwen3-8b_seed0_<level>.safetensors`:
  * one uint8 tensor per linear holding `np.packbits(keep_mask.reshape(-1))` (row-major, numpy bit order, 1 = keep);
  * keyed by the Hugging Face parameter name (`model.layers.12.self_attn.q_proj.weight`);
  * metadata: shapes, the CAP-Prune unit names, mask hash, model, revision, level, seed, zeroed count.
* **`masks/verify_mask.py`** is standalone (numpy, safetensors, and transformers only for `--apply`). It recomputes the
  hash exactly as `mask_hash` does, from the unit names in plain string order, and applies a mask to a loaded model.
  * **In-process check:** the hash recomputed from each file must equal the mask hash.
  * **Apply check:** applying each file to the restored dense weights must give Wanda's pruned weights bit for bit,
    compared by fingerprint.
  * **Standalone check (`verify-cli`):** `python -I verify_mask.py` checks every file's hash. It also applies the
    s30.0 mask to a freshly loaded model, and that model's masked-weight SHA-256 must equal the in-process one.
* **`masks/MANIFEST.json`:** each file's SHA-256 and size.
* **Calibration windows.** `calibration/<model>_seed0_windows.safetensors`, for Qwen3-8B and Qwen3-4B:
  * `input_ids` (int64, [128, 2048]) and `indices` (the pool indices, ascending, in the order Wanda saw them);
  * metadata: the windows' SHA-256, the record's hash, and a note on how Study 2 feeds them to Wanda.
  * **Hash check:** the windows must hash to the calibration record's seed-0 `windows_sha256`, and read back
    identical.
  * **Qwen3-4B check:** the s05.0 seed-0 mask is regenerated from the exported file's windows, read back, through the
    same path. It must equal `b59d6e03…` (Qwen3-4B's record hashes to `98c04adf…`).

## 4. Task B: speed and memory, dense Qwen3-8B against Part D step 18

**The checkpoint.**
* **Mask file.** Step 18's mask file is named in `allocation-headroom/partd/reference_order.json`, since `partd.json`
  records the step but not its file. The file must match in four ways:
  * its SHA-256 (`101eae64…`) equals that record and its sidecar;
  * its CAP-Prune hash (`3dcebdb17044932b2591`) equals the journal's `trial_mask_hash`;
  * the journal's SHA-256 equals the frozen order's;
  * `partd.json` records 736,100,352 parameters removed at step 18.
* **Materialized** with `pruning/materialize.py`.
* **Parameter count:** dense 8,190,735,360 and materialized exactly 8,190,735,360 − 736,100,352 = 7,454,635,008.
* **Logits within bf16 tolerance,** on the three prompts in the config. The materialized model is compared with the
  masked model: dense weights with step 18's channel mask applied, full width. Both pass criteria are fixed here:
  * the relative L2 difference of the logits over all positions is at most 0.05 for each prompt;
  * the top-1 token agrees at ≥ 95 % of the positions of the three prompts pooled.
  * For scale, the dense model's logits are recorded against the masked model's. The dense weights are restored
    afterwards and checked by fingerprint.

**Workload.** `live_bench`'s measurement functions, unchanged: `_once`, `_ratio_ci`, and its peak-memory definition
(weight bytes plus the peak extra allocation of one prefill and decode run).
* **Prompt:** batch 1, the same 512 random prompt token ids for both models:
  `torch.randint(100, vocab_size − 1, (1, 512), generator=torch.Generator().manual_seed(0))`, as in `live_bench`.
* **Generation:** 128 greedy tokens.
* **Rounds:** 5 warm-up runs per model, then 20 measurement rounds. The starting model alternates every round (dense
  first in round 1).
* **Residency:** both models stay resident on card 0.

**Decision rules,** applied separately to prefill and to decode per token. The statistic is the median of the 20
per-round pruned/dense ratios, with its bootstrap 95 % CI (`_ratio_ci`: B = 2,000, seed 0, percentile).
* **"faster":** the upper end of the CI is < 1.
* **"meets the 5 % target":** the upper end is ≤ 0.95 (which implies faster).
* **Otherwise "inconclusive".** If the whole interval lies above 1, that is noted as description; the decision stays
  "inconclusive".

**Reported.**
* the per-round times;
* median times and median ratios with their CIs and decisions;
* weight bytes and peak memory, both absolute and as % of dense;
* the median of the first 4 rounds, as description only, for comparison with the A100;
* the theoretical ceiling, removed parameters / (all parameters − input embedding), with every count taken from the
  loaded model.

## 5. Task C: FreebaseQA for the same checkpoint

* **Items:** the 2,000 FreebaseQA DEV items of the nm-generation split (`docs/nm_generation_split.json`, DEV hash
  `68bdc903…`), from `fqa_final.jsonl` (`e0c42fe1…`). HELD items are read with the file but not scored.
* **Scorer and settings,** as in `docs/study2_generation_report.md`: `eval/freebaseqa.py` unchanged; the five
  exemplars of `fqa_fewshot.jsonl` (`c3c6e9b8…`); greedy decoding, at most 24 new tokens, exact match. Prompts are
  sorted by length and run in batches of 32, so both models see identical batches. If the batch size changes after an
  out-of-memory error, the run stops.
* **Dense** runs twice. The two runs must give identical answers, and those answers must equal the recorded Qwen3-8B
  dense answers (`study2-generation/qwen3-8b/dense_fqa.json`, `6f5bc85f…`) item by item.
* **Step 18** is scored materialized, on the same card, in the same process as dense.
* **Reported:**
  * both accuracies;
  * the paired loss in points, (lost − gained) / 2,000;
  * the counts lost and gained;
  * the paired bootstrap 95 % CI of the loss: items resampled with replacement, the same items on both sides,
    B = 10,000, `numpy.random.default_rng(0)`, percentile, items in sorted-id order;
  * for comparison with `study2_generation_report.md`, also the standard error and the one-sided Clopper–Pearson union
    bound (α = 0.05 each side).
* **Part D's MMLU row for step 18** (`partd/eval/steps/T18.json`: per-category loss on 9,927 screening-pool items, worst
  +1.83 points) is quoted beside it as description.
* **No verdict rule.** Task C is descriptive.

## 6. Deliverables

* **Run folder:** `~/cap-prune-runs/hw-followup/`:
  * `checks.json`, `masks.json`, `verify_cli.json`, `bench.json`, `fqa.json`, `gpu_time.jsonl`;
  * `masks/`: the five mask files, `verify_mask.py` and `MANIFEST.json`;
  * `calibration/`: the two window files;
  * `fqa/`: the answers of both models;
  * `report.md`.
* **Repository:** `docs/hw_followup_report.md`, committed on `research/hw-followup`, with every path and hash, the total
  GPU time, and anything that did not match. The branch is not merged.
