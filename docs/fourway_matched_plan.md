# Part A follow-up, matched sparsity: plan (2026-12-07)

**Status: EXPLORATORY.** This plan fixes the follow-up before any checkpoint is scored. It is committed and pushed
first, on the branch of PR #21 (`research/proposal-compare`, still open). The result goes into
[`fourway_report.md`](fourway_report.md) as a dated section that changes no existing number.
* **Question.** At the same sparsity, does the LLM's choice of what to prune lose less than the heuristic's?
* **Why.** In Part A every comparison paired the arm that lost less with the arm that pruned less (report §3). Arm E
  (heuristic + perplexity) passed through the sparsity of arms A and B on its way to 20 %, so its intermediate
  checkpoints can serve as heuristic counterparts at about the same sparsity.
* **Qwen3-1.7B is the development model, and its held-out data has been inspected before.** The report says so again.
* **Description only.** No hypothesis is tested and no pass/fail verdict is given.
* **Code:**
  * [`capprune/fourway_matched.py`](../capprune/fourway_matched.py), the `fourway-matched select|score|analyze`
    command;
  * [`configs/fourway_matched.yaml`](../configs/fourway_matched.yaml), which extends `proposal_compare.yaml`
    unchanged;
  * [`tests/test_fourway_matched.py`](../tests/test_fourway_matched.py).

**Hard rules (as in Part A).**
1. No `sealed/` folder is opened.
2. The Part A run folders are only read. Masks and checkpoint records are opened directly, not through
   `CheckpointStore`, which creates folders.
3. All outputs go to `~/cap-prune-runs/proposal-compare/matched/`.
4. No package is installed, upgraded or removed.
5. One process, pinned to card 0 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). Resumable: each scored
   state is written once, and a rerun skips it.
6. **Budget: 1 GPU hour.**

## M1. Which checkpoints

* **The heuristic side** is arm E (`greedy_ppl__t20__s<seed>`): its accepted states, read from the journal (the last
  record of each iteration).
  * The journal's last accepted state must be the run's final state, with the same sparsity and state id.
* **The LLM side** is the final checkpoint of arm A (`llm_ppl`) and arm B (`llm_cap`) of the same seed: its MLP
  sparsity from `final/summary.json`.
* **Primary match:** the accepted E state nearest in MLP sparsity.
  * Ties go to the earlier iteration.
  * Dense is not a candidate.
* **Secondary, description only:** E's bracketing states.
  * Lower: the nearest state at or below the arm's sparsity, or dense (loss 0 by definition, not scored) when E has none.
  * Upper: the nearest state at or above.
* **Selection uses sparsity only,** and `selection.json` is written before anything is scored.

The selection, computed from the journals (MLP sparsity of eligible weights):

| seed | arm A (`llm_ppl`) | E nearest | E lower / upper | arm B (`llm_cap`) | E nearest | E lower / upper |
|---|---|---|---|---|---|---|
| 0 | 2.94 % | it 2, 2.42 % | 2.42 / 4.09 % | 0.86 % | it 1, 1.12 % | dense / 1.12 % |
| 1 | 3.61 % | it 3, 4.09 % | 2.42 / 4.09 % | 1.56 % | it 1, 1.12 % | 1.12 / 2.42 % |
| 2 | 3.20 % | it 2, 2.42 % | 2.42 / 4.09 % | 1.23 % | it 1, 1.12 % | 1.12 / 2.42 % |

* **Nine distinct E states** are scored: iterations 1, 2 and 3 of each seed (1.12, 2.42 and 4.09 %).
  * Six are primary matches, and they are scored first.
  * Three appear only as brackets: seed 0 iteration 3, seed 1 iteration 2 and seed 2 iteration 3.
* **The match is approximate.** E's steps are 1.1–1.7 points apart in this range, so the nearest state differs from
  the arm by 0.11–0.78 points. The sparsity of each side is reported next to every difference.

## M2. Rebuilding and scoring

* **Rebuild.** Arm E stored the mask of every accepted state (`masks/<state id>.safetensors`).
  * Each mask's SHA-256 must equal the run's sidecar file, and its MLP sparsity must equal the journal's.
  * The mask is applied to the dense weights as the final audit did (masked weights, bf16).
* **Scoring: the final audit's procedure on the same held-out items.**
  * MMLU final split, all 8,428 items, 5-shot (`eval/mmlu.py::MMLUScorer`).
  * `final_eval` settings: max_seq_len 4,096, max_batch_tokens 32,768, chunks of 512 items in data order.
  * An empty batch store, as every Part A audit had.
* **Reproduction check, first.**
  * Arm A seed 0's final checkpoint is rescored on all 8,428 items and compared item by item with its stored audit.
  * Dense is rescored on its first 512 items, against its audit.
  * If any item differs, dense and the six A and B final checkpoints are rescored with this procedure, and those
    scores replace the stored audits in every comparison. The report says so.

## M3. Analysis (CPU), as in Part A (plan A7)

* **Largest loss.** Category loss is dense accuracy minus pruned accuracy on the held-out items, in points. The
  largest loss is the maximum over the four categories. Dense is Part A's audit.
* **Per seed:** d = largest loss of the arm's final checkpoint minus that of the matched E state.
  * Interval: a 95 % paired, category-stratified item bootstrap, with 2,000 resamples and items resampled jointly for
    dense, the arm and the E state.
* **Over seeds:** the mean of d with a 95 % t interval (2 degrees of freedom).
* **Alongside:**
  * both sparsities, and their gap;
  * the same difference against the lower and upper brackets (description).
* Two comparisons: **arm A − E** and **arm B − E**. No pass/fail verdict.

## M4. Budget and order

* **Estimate.** One audit of the held-out MMLU took 161 s in Part A, so the check plus nine states is about 10 × 2.7 min.
  Adding the model load, that is about 0.5 GPU hour on card 0.
* **Order:** check, the six primary states, the three bracket states.
* **Drop rule.** A bracket state is skipped if the time spent plus the average time per state would pass 1 hour.
  Primary states are never skipped.

## Finish

1. Add a dated section to [`fourway_report.md`](fourway_report.md). No existing number changes.
2. Add a results registry entry and regenerate the index with the tool (line endings matched first).
3. Run the full test suite.
4. Push, checking PR #21's state first.
5. Make a backup zip with its SHA-256, copied to `E:\cap-prune-backups\` and OneDrive `CAP-Prune-backups\` and
   verified.

**Stop and report if:**
* a mask's hash or sparsity differs from its record;
* the journal's last state is not the run's final state;
* anything would need a write into a Part A run folder or a `sealed/` folder.
