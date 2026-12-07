# 2:4 generation check on Qwen3-8B: plan (2026-12-07)

**Status: EXPLORATORY.** Nothing here is certified, and no speed is measured.

**Committed and pushed before any pruned model is scored on DEV.** Done so far, and written below:
- **The split** (§2), committed at `312f389` before any model saw DEV.
- **The scorer check** (§3): dense only, on both cards.
- **Two masks** regenerated against their recorded hashes, not scored.

The reading (§7) is fixed now and is not changed after scoring starts.

## Standing rules

As in the nm-ladder run ([`nm_ladder_plan.md`](nm_ladder_plan.md)):

**Sealed data and read-only folders.**
- No `sealed/` folder is opened.
- The search for earlier FreebaseQA scores (§2) skips every folder named `sealed`.
- Nothing is written under `~/cap-prune-runs/study2/`, `confirmatory/` or `nm-ladder/`. Read from them:
  - the calibration windows and the freeze list (Study 2);
  - the frozen orders, the mask hashes and the 0-shot MMLU results (nm-ladder);
  - the 9,927 MMLU items and their 0-shot results (unstructured feasibility).

**Environment.** No package is installed, upgraded or removed (the Study 2 `.venv`: torch 2.11.0+cu128, transformers 5.23.0).

**Code.**
- The clone `C:\Users\elbas\cap-prune-alloc`, branch `research/nm-generation`, from `origin/main` at `670a20e` (PR #17 was merged).
- Code: `capprune/nm_generation.py`, `configs/nm_generation_qwen3_8b.yaml` and `tests/test_nm_generation.py` (11 CPU tests).
- Outputs: `~/cap-prune-runs/nm-generation/` only.

**Resumable.** Each evaluation is written when it finishes, keyed by its id; a restart continues. A mask regenerated after a restart must equal the one persisted before scoring.

**Two GPUs.**
- One process per card, pinned; a model never spans both cards.
- Every record carries the card's index and UUID.
- A worker whose task list is done exits, so its card stops counting.

**Budget.** 4 GPU hours, summed over both cards: wall time of each worker, load included. Once it is reached, no new task is handed out.

**Stop conditions (stop and report):**
- two dense runs differ;
- a mask is not exact or differs from its recorded hash;
- FreebaseQA's batch size changes after an out-of-memory error;
- a 5-shot batch shrinks;
- the budget is reached;
- any deviation from this plan is needed.

## 1. Question

Order D (deepest block first) kept every MMLU category within 2 points up to the 30 % level (12.96 % of all parameters zeroed, seeds 0–2) but raised C4 perplexity by 26 % ([`nm_ladder_report.md`](nm_ladder_report.md)).

**Does it also hurt answers the model has to write?** Measured with closed-book FreebaseQA: the model writes a short answer, scored by exact match.

## 2. FreebaseQA and the split (step 1)

**The file:** FreebaseQA as the repository prepares it, `data-qwen3-8b/fqa_final.jsonl`.
- It is the FreebaseQA eval split, the repository's "final factual-QA metric" (`data/prepare.py`), with the questions that have an answer: **3,996 items**.
- SHA-256 `e0c42fe1…`, equal to the data folder's manifest and identical in every model's data folder.
- Exemplars: `fqa_fewshot.jsonl`, the first 5 FreebaseQA train questions.

**Has any of it been scored before? Yes, all of it, on Qwen3-1.7B only; never on Qwen3-8B.** The search of the runs root found 8 earlier results (`split/split.json`, `prior_scoring`). Each covers all 3,996 items, so every DEV and every HELD item:

| run | model | exact match |
|---|---|---|
| `live-gate/dense`, `live-gate-ollama/dense`, `unstructured/dense` | Qwen3-1.7B, dense | 20.87 % |
| `live-gate/greedy_cap__t10__s0`, `live-gate/llm_ppl__t10__s0` | Qwen3-1.7B, pruned | 18.94 %, 17.19 % |
| `live-gate-ollama/llm_cap__t10__s0`, `llm_cap_rr__t10__s0`, `llm_ppl__t10__s0` | Qwen3-1.7B, pruned | 20.12 %, 20.22 %, 17.94 % |

The repository's other FreebaseQA file, `fqa_dev.jsonl` (the FreebaseQA dev split, 3,994 items), has never been scored (decision 1, §10).

**The split, fixed once:**
- The ids are sorted, then permuted with `numpy.random.default_rng([20261207, 7919])`.
- **DEV** is the first 2,000; **HELD** is the other 1,996. Each list is stored sorted.
- A list's hash is SHA-256 over its sorted ids, newline-joined.

| set | items | hash | use |
|---|---|---|---|
| **DEV** | 2,000 | `68bdc9031be7287e4e17fe718a7117614c6d635d6002d5b3a8448dbda1ddf962` | scored now |
| **HELD** | 1,996 | `cdeb97afeb1d6eac84bbae7f9669b1198dbffa6ed333a8e9b61a7a8309892f3a` | never scored by this run; recorded for a later certified study |

- Both id lists are in [`nm_generation_split.json`](nm_generation_split.json), committed at `312f389` and identical to `split/split.json`.
- Each worker loads only the DEV rows and refuses unless their hash is DEV's.

## 3. The scorer, unchanged, and its proof (step 2)

**The scorer:** `capprune/eval/freebaseqa.py`, unchanged.
- 5 exemplars (`Q: … \nA: …`), then the question.
- Greedy generation of at most 24 new tokens (`configs/base.yaml` `fqa_max_new_tokens`).
- The answer is the first line. It is correct if it equals one of the gold answers after lower-casing and removing punctuation, articles and extra spaces.
- Prompts are sorted longest first and left-padded, in batches of 32.
- A batch-size change after an out-of-memory error stops the run, since the batches would then differ from the dense side's.

**The proof, run at `312f389` on both cards before this plan:**

| | card 0 (`GPU-fd9a22de…`) | card 1 (`GPU-b71feb2f…`) |
|---|---|---|
| two dense runs on DEV: answers (text and correctness) identical | **yes, 0 of 2,000 differ** | **yes, 0 differ** |
| dense exact match on DEV | 46.25 % (925 of 2,000) | 46.25 % |
| the two cards' answers identical | yes, 0 of 2,000 differ | |
| WikiText-2 test perplexity, dense | 9.7273 | 9.7273 |
| C4 perplexity, dense (= the nm-ladder's dense) | 16.0564 | 16.0564 |
| time: FreebaseQA / WikiText-2 / C4 | 84 / 58 / 13 s | 82 / 59 / 13 s |

**At the start of the main phase,** each worker scores dense DEV once more, in its own process. It must equal these answers, or the run stops.

**Masks regenerated against their recorded hashes** (not scored):
- uniform Wanda 5 %, seed 0, on card 0: `8bd43cad…`, equal to the Study 2 freeze list;
- Order D 10 %, seed 0, on card 1: `f62a675d…`, equal to the nm-ladder's.

**GPU time so far:** 0.21 hours.

## 4. The models (step 3)

Calibration seed 0 unless stated, each pruned from the dense weights:

| id | operator | zeroed, share of all | mask must equal | MMLU 0-shot worst category (recorded) |
|---|---|---|---|---|
| D-s0-L010 | 2:4, Order D, 10 % level | 4.40 % | nm-ladder `evals/D-s0-L010` | +0.49 |
| D-s0-L020 | Order D, 20 % | 8.50 % | nm-ladder | +0.19 |
| **D-s0-L030** | **Order D, 30 %** | **12.96 %** | nm-ladder | **+0.67** |
| D-s0-L040 | Order D, 40 % | 17.05 % | nm-ladder | +2.87 |
| S-s0-L010 | 2:4, Order S, 10 % | 4.25 % | nm-ladder | +1.27 |
| S-s0-L020 | Order S, 20 % | 8.50 % | nm-ladder | +3.27 |
| S-s0-L030 | Order S, 30 % | 12.80 % | none: a new mask (the ladder stopped at 20 %); exactness checked | not scored |
| W-s0-L005 | uniform unstructured Wanda, 5 % per row | 4.23 % | Study 2 freeze list, seed 0 `s05.0` | +0.27 |
| W-s0-L010 | Wanda, 10 % | 8.47 % | freeze list `s10.0` | +0.50 |
| W-s0-L015 | Wanda, 15 % | 12.71 % | freeze list `s15.0` | +0.47 |
| W-s0-L020 | Wanda, 20 % | 16.96 % | freeze list `s20.0` | +0.56 |
| **D-s1-L030** | **Order D, 30 %, seed 1** | 12.96 % | nm-ladder | +0.43 |
| **D-s2-L030** | **Order D, 30 %, seed 2** | 12.96 % | nm-ladder | +0.47 |

- The 2:4 selections come from the frozen orders file, [`nm_ladder_orders.json`](nm_ladder_orders.json) (decision 10, §10).
- The uniform Wanda masks use Study 2's own pruning settings (`configs/study2.yaml`: per output row, `floor`), cached path, seed 0 windows.
- **The three operators are close in zeroed share at three points:**
  - about 4.3 %: D 10 %, S 10 %, W 5 %;
  - about 8.5 %: D 20 %, S 20 %, W 10 %;
  - about 12.8 %: D 30 %, S 30 %, W 15 %.

## 5. Also recorded (step 4)

**For every model and the dense model:**
- **WikiText-2 perplexity:** the test split, as the runner's final perplexity (`wikitext2_test.safetensors`, SHA-256 `25293869…`, 299,078 tokens). 146 windows of 2,048 tokens, batch 2, with `eval/perplexity.py` (decision 3).
- **C4 perplexity:** 32 × 2,048 validation tokens, as in the nm-ladder.

**5-shot MMLU on the 9,927 feasibility items,** for Order D at the 30 % level in seeds 0, 1 and 2 (decision 4).
- Each is paired with a dense 5-shot pass on the same card.
- The scorer is `LogprobScorer` with 5 exemplars per subject from `mmlu_fewshot.jsonl`, as Study 2's S3: 2,048-token limit, same batches as the 0-shot ladder.
- **About the exemplars:**
  - 3,456 items (MMLU-CF subjects with no MMLU exemplar) get none;
  - 185 items have exemplars dropped to fit 2,048 tokens;
  - 6,286 get all 5.
- 4.64 M prompt tokens per pass, 4.47 times the 0-shot pass.

## 6. Pairing and records

**FreebaseQA pairing.** Each pruned model is scored on DEV in the same batches as the dense model on its card.

**Per model** (`evals/<id>/result.json`, `fqa.json`, `mask.json`; 5-shot: `mmlu5.npz`):
- the mask hash, its reference and the exactness checks;
- the zeroed share;
- FreebaseQA:
  - dense and pruned exact match;
  - items lost (dense right, pruned wrong) and gained;
  - the loss in points, (lost − gained) / 2,000;
  - its standard error;
  - the one-sided 95 % Clopper–Pearson union bounds (description only, not a certificate);
  - every answer;
- WikiText-2 and C4 perplexity, with their ratios to dense;
- for the 5-shot models: per category, the loss, items lost and gained, and the bounds;
- timings, the card, and the commit and tree state.

## 7. The reading, fixed now

| reading | rule |
|---|---|
| **HOLDS** | Order D at the 30 % level loses **at most 2.0 points** of FreebaseQA exact match against dense (point estimate) **in seed 0 and in at least two of the three seeds** |
| **DOES NOT HOLD** | otherwise |

**If it does not hold,** the report gives the **joint reach**: the highest Order D level (seed 0; 10, 20, 30 or 40 %) where FreebaseQA and every MMLU category are within 2 points, at that level and at every lower one.
- MMLU here is the nm-ladder's 0-shot result at the same level.
- The joint reach is computed and shown either way.

**Resolution at 2,000 items.** The standard error of the paired difference is sqrt((q − d²) / n), where q is the share of items whose correctness changes and d is the loss.

| q (items changed) | 4 % | 6 % | 8 % | 10 % | 15 % | 20 % |
|---|---|---|---|---|---|---|
| SE of the loss at n = 2,000 (d = 0) | 0.45 | 0.55 | 0.63 | 0.71 | 0.87 | 1.00 points |

- **Expected q is about 4–7 %.** In the earlier Qwen3-1.7B pairs on this file, the pruned models lost 0.65–3.68 points with q between 3.7 % and 7.2 %. That gives an SE of about 0.43–0.60 points at 2,000 items.
- **So the 2-point line is resolved to about ±1 point** (1.96 SE). With an SE of 0.6 points:
  - a true loss of 0.5 points reads as over 2 points less than 1 % of the time.
  - a true loss of 3.5 points reads as within 2 points less than 1 % of the time.
  - a true loss near 2 points can read either way.

## 8. Schedule and budget

**Fixed task lists:**
- **Card 0:** dense 5-shot, then D-s0-L030, D-s1-L030, D-s2-L030, each with FreebaseQA, both perplexities and 5-shot.
- **Card 1:** D-s0-L010, D-s0-L020, D-s0-L040, S-s0-L010, S-s0-L020, S-s0-L030, W-s0-L005, W-s0-L010, W-s0-L015, W-s0-L020.

**Measured costs:**
- prune about 105 s, restore about 6 s;
- FreebaseQA about 83 s, WikiText-2 58 s, C4 13 s, model load 17 s;
- 5-shot MMLU about 1,060 s, estimated from 0-shot's measured rate times 4.47.

**Expected time,** each including its load and dense recheck:
- card 1, about 0.8 h;
- card 0, about 1.45 h.

With the check's 0.21 h, **about 2.4 of 4 hours.** If 5-shot ran 1.5 times slower than estimated, it would be about 3.0.

## 9. Outputs

All under `~/cap-prune-runs/nm-generation/`:
- `split/split.json`;
- `dense/card-<uuid>.json` and `_fqa.json` (answers), `_recheck.jsonl`;
- `check/card-<uuid>/mask-<id>.json`;
- `dense5/card-<uuid>.{json,npz}`;
- `evals/<id>/`;
- `analysis/analysis.{json,md}`;
- `gpu_time.jsonl`;
- `logs/`.

The report is `docs/nm_generation_report.md`, marked EXPLORATORY. No number in `docs/nm_ladder_report.md` is changed.

## 10. Decisions made without the user

The user's standing instruction applies: an open question is settled by the recommended option and recorded here. None of these touches sealed data or a recorded result.

1. **"FreebaseQA as the repo prepares it" is `fqa_final.jsonl`,** the FreebaseQA eval split.
   - It is the file the repository scores as FreebaseQA, and the one every earlier FreebaseQA result used.
   - Its HELD part has been scored before, on Qwen3-1.7B only (§2), so it is not unseen in that sense.
   - If a later certified study needs items never scored by anything, `fqa_dev.jsonl` (3,994 items, never scored) is the alternative.
2. **The split** uses seed 20261207 with numpy's `default_rng([seed, 7919])`, the repository's convention.
3. **WikiText-2 is the test split,** the runner's final perplexity set, with its batch of 2.
4. **5-shot MMLU is scored for Order D at the 30 % level in all three seeds.** The instruction names the level, not a seed, and the budget allows it. All three are scored on card 0, paired with one dense 5-shot pass there.
5. **The repository's 5-shot path is used as is,** including its exemplar gap for MMLU-CF subjects (§5).
6. **S-s0-L030 is a new mask.** The nm-ladder never made it, so only its exactness is checked. Every other mask must equal a recorded hash.
7. **Fixed task lists per card** keep all 5-shot work on the card with its dense 5-shot pass. A worker exits when its list is done.
8. **The joint reach uses the nm-ladder's 0-shot MMLU** at the same four levels. 5-shot is scored only at 30 %.
9. **The bound** is the one-sided 95 % Clopper–Pearson union bound of Study 2, for description only.
10. **The orders file's hash is checked with LF line endings** (`c5f265c0…`, the committed blob).
    - The nm-ladder plan's `dbd2feeb…` is the same file as first written on Windows, with CRLF endings. The content is identical and equals `nm-ladder/orders/orders.json`.
    - Nothing in the nm-ladder documents is changed.

## 11. Known in advance (the reading is not reopened for these)

- **FreebaseQA answers are short.** One line, at most 24 tokens, scored by strict exact match. This measures short factual recall, not long-form writing. Qwen3-8B (the post-trained model, plain few-shot prompt) gets 46.25 % on DEV.
- **One calibration seed** for every model but Order D at 30 %, which has three. The seeds vary only the calibration windows; all score the same DEV items.
- **The DEV items were scored before** on Qwen3-1.7B, as aggregates in earlier reports. Nothing was chosen on them for Qwen3-8B.
- **Point estimates.** The 2-point line is resolved to about ±1 point (§7).
- **No speed is measured.**
