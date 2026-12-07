# Study 2's certified levels on FreebaseQA: plan (2026-12-07)

**Status: EXPLORATORY, post hoc, descriptive.**
- Nothing here is certified.
- It changes nothing in [`study2_report.md`](study2_report.md) or any Study 2 record.

**Committed and pushed before any pruned model is scored.** Nothing has been scored yet, not even dense. The reading (§6) is fixed now and is not changed after scoring starts.

## Standing rules

As in the nm-generation run ([`nm_generation_plan.md`](nm_generation_plan.md)):

**Sealed data and read-only folders.**
- No `sealed/` folder is opened.
- Nothing is written under `~/cap-prune-runs/study2/` or `confirmatory/`. Read from Study 2, all read only:
  - the freeze list (SHA-256 `3600b644…`);
  - each model's calibration record;
  - the freeze's per-level records, for their C4 perplexity;
  - each run's `confirm/<model>/runs/seed<s>/claim.json`, for its claim and first failure.
- **Only DEV is scored.** HELD and `fqa_dev.jsonl` are never scored.

**Environment.** No package is installed, upgraded or removed (the Study 2 `.venv`).

**Code.**
- The clone `C:\Users\elbas\cap-prune-alloc`, branch `research/study2-generation`, from `origin/main` at `f3fe9fb` (PR #18 was merged).
- Code: `capprune/study2_generation.py`, `configs/study2_generation.yaml` and `tests/test_study2_generation.py` (5 CPU tests).
- It reuses the nm-generation run's DEV loader and paired counts.
- Outputs: `~/cap-prune-runs/study2-generation/` only.

**Resumable.**
- Each evaluation is written when it finishes, keyed by its id.
- A restarted worker scores dense FreebaseQA once more and requires the recorded answers.
- A mask regenerated after a restart must equal the one persisted.
- While `STOP` exists, no new task is handed out.

**Two GPUs.**
- One worker process per card at a time, pinned. Each model is loaded on one card only.
- Every record carries the card's index and UUID.

**Budget.** 6 GPU hours, summed over both cards: wall time of each worker, load included. Once it is reached, no new task is handed out.

**Stop conditions (stop and report):**
- a model's two dense runs differ;
- a regenerated mask is not the per-row sparsity, is not applied, or differs from its frozen hash;
- FreebaseQA's batch size changes after an out-of-memory error;
- the configured levels differ from a run's `claim.json`;
- a weight file or calibration record differs from the freeze list;
- the budget is reached;
- any deviation from this plan is needed.

## 1. Question

Study 2 certified MMLU accuracy only: at each run's claimed level, every category's one-sided 95 % bound on the MMLU loss is at most 3 points.

**Do the certified models also keep their factual-QA accuracy?**

The nm-generation run found that partial 2:4 kept MMLU but lost 16–18 points of FreebaseQA. On Qwen3-8B, uniform unstructured Wanda (Study 2's operator) lost at most 0.5 points of FreebaseQA up to 20 % layer sparsity ([`nm_generation_report.md`](nm_generation_report.md)). Study 2's claims are higher: 22.5–35 %.

## 2. Items and scorer

**Items:** the nm-generation run's FreebaseQA **DEV** split.
- 2,000 items, hash `68bdc9031be7287e4e17fe718a7117614c6d635d6002d5b3a8448dbda1ddf962`.
- Read from the committed [`nm_generation_split.json`](nm_generation_split.json); each worker refuses unless the hash matches.
- The rows come from each model's prepared `fqa_final.jsonl`, identical in all four data folders (SHA-256 `e0c42fe1…`).
- Exemplars: `fqa_fewshot.jsonl` (`c3c6e9b8…`).

**Scorer:** `capprune/eval/freebaseqa.py`, unchanged, called as in the nm-generation run.
- 5 exemplars, greedy, at most 24 new tokens; the first line is the answer, scored by exact match after normalisation.
- Batches of 32, longest prompt first. A batch-size change after an out-of-memory error stops the run.
- Each model uses its own tokenizer, and the prompts are plain text with no chat template, Granite's included.

## 3. Models and levels

From [`study2_report.md`](study2_report.md) §1, checked against each run's `claim.json`: the configuration is refused unless every pair matches. The worker reads each frozen hash from the freeze list.

| model | seed 0: certified / first failure | seed 1 | seed 2 |
|---|---|---|---|
| Qwen3-4B | 32.5 % / 35 % | 32.5 % / 35 % | 30 % / 32.5 % |
| Qwen3-8B | 32.5 % / 35 % | 32.5 % / 35 % | 30 % / 32.5 % |
| Qwen3-14B | 35 % / 40 % | 35 % / 40 % | 35 % / 40 % |
| Granite-3.3-8B-Instruct | 30 % / 32.5 % | 30 % / 32.5 % | 22.5 % / 25 % |

- **24 pruned evaluations.** Each model gets three certified levels, then three first failing levels, plus dense.
- **Each mask is regenerated as `study2.freeze` made it:**
  - from the dense weights;
  - sequential Wanda, cached path, per output row with the `floor` count;
  - the seed's 128 calibration windows, batch 4.
- **Each mask must equal its frozen hash before it is scored.**

## 4. Per model, on its card

1. Load the pinned weights, checked against the freeze list, along with the calibration record.
2. **Dense:**
   - FreebaseQA on DEV twice: the answers, text and correctness, must be identical;
   - WikiText-2 test perplexity: each model's own tokenization, 2,048-token windows, batch 2;
   - C4 perplexity: the freeze's 32 × 2,048 validation tokens, compared with the freeze's dense value.
3. **For each of the six levels:**
   - regenerate the mask and check it;
   - score FreebaseQA in the same batches as dense;
   - WikiText-2 and C4 perplexity, with C4 compared with the freeze's value for that level.

## 5. Records

Per evaluation, in `<model>/<model>_seed<s>_<level>/result.json` (also `fqa.json` and `mask.json`):
- **the mask:** its hash and the frozen hash, the zeroed count and the share of all parameters;
- **FreebaseQA:**
  - dense and pruned accuracy;
  - items lost and gained;
  - the paired loss, (lost − gained) / 2,000;
  - its standard error, sqrt((q − d²) / n);
  - the one-sided 95 % Clopper–Pearson union bound (description only);
  - every answer;
- **perplexity:** WikiText-2 relative to dense; C4 relative to dense, and whether it equals the freeze's value;
- timings, the card, and the commit and tree state.

## 6. The reading, fixed now (description, not a certificate)

For each of the 12 runs (model × seed):

| reading | rule |
|---|---|
| **kept** | the FreebaseQA loss at the run's certified level is **at most 2.0 points** (point estimate) |
| **not kept** | otherwise |

The report gives **the count of "kept" out of 12**, every run's loss, and the same table at the first failing levels, for description.

**Resolution.** The SE of a paired loss at 2,000 items is sqrt((q − d²) / 2,000), where q is the share of items whose correctness changes.

| q | 4 % | 6 % | 8 % | 10 % | 15 % |
|---|---|---|---|---|---|
| SE at d = 0 | 0.45 | 0.55 | 0.63 | 0.71 | 0.87 points |

- On Qwen3-8B, uniform Wanda changed 1.3–4.8 % of items at 5–20 % layer sparsity (nm-generation run). Study 2's levels are higher, so q of about 4–10 % is likely, an SE of about 0.45–0.7 points.
- **A loss near 2 points can read either way.** Losses below about 0.6 or above about 3.4 points are read correctly with about 95 % probability or more.

## 7. Schedule and budget

**Assignment:**
- **Card 0:** Qwen3-14B, then Qwen3-4B.
- **Card 1:** Qwen3-8B, then Granite-3.3-8B-Instruct.

Each model gets its own worker. The next model on a card starts when the previous worker has exited.

**Estimates.** Measured times:
- pruning and C4 from the freeze records, at 30 %: 4B 91 s, 8B 114 s, 14B 167 s, Granite 118 s;
- FreebaseQA and WikiText-2 on Qwen3-8B: 83 s and 58 s, scaled by size for the others.

| model | per evaluation | dense (two FreebaseQA runs, both perplexities) | total |
|---|---|---|---|
| Qwen3-4B | about 190 s | about 140 s | about 0.36 h |
| Qwen3-8B | about 275 s | about 240 s | about 0.53 h |
| Qwen3-14B | about 440 s | about 400 s | about 0.85 h |
| Granite-3.3-8B-Instruct | about 285 s | about 245 s | about 0.55 h |

**About 2.3 of 6 hours:** card 0 about 1.2 h, card 1 about 1.1 h.

## 8. Outputs

All under `~/cap-prune-runs/study2-generation/`:
- `<model>/dense.json`, `dense_fqa.json`, `dense_recheck.jsonl`;
- `<model>/<id>/{mask.json, fqa.json, result.json}`;
- `analysis/analysis.{json,md}`;
- `gpu_time.jsonl`;
- `logs/`.

The report is `docs/study2_generation_report.md`, marked EXPLORATORY and post hoc.

## 9. Decisions made without the user

None of these touches sealed data or a recorded result.

1. **The split** is read from the committed `docs/nm_generation_split.json`, the nm-generation run's (its DEV hash is checked). Nothing is re-split.
2. **WikiText-2 is the test split** in each model's own tokenization, with the runner's batch of 2, as in the nm-generation run.
3. **C4 perplexity is also recorded** and compared with the freeze's value at every level and for dense. This is a check that the regenerated model is the frozen one. A mismatch is reported, not a stop, since the mask hash is the stop condition.
4. **Assignment and order:** models are assigned to cards to balance time (§7). Within a model, the certified levels come first.
5. **The bound** is the one-sided 95 % Clopper–Pearson union bound of Study 2, for description only.
6. **Granite seed 2** is scored at its recorded claim (22.5 %) and first failure (25 %). Its near miss and non-monotone sequence (`study2_report.md` §3) are not revisited.

## 10. Known in advance (the reading is not reopened for these)

- **Post hoc.** The certified levels are known, and the question is about a metric Study 2 did not certify. This is description, not a test.
- **DEV has been scored before, on Qwen3-8B.** That was the nm-generation run: dense, partial 2:4, and uniform Wanda at 5–20 % (seed 0). Its dense exact match was 46.25 %. Nothing was chosen on it for this run.
- **FreebaseQA answers are short,** scored by strict exact match: short factual recall, not long-form writing.
- **The seeds share the items** and vary only the calibration windows.
- **The 2-point limit is a point-estimate screen.** A loss near 2 points can read either way (§6).
