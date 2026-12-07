# Partial 2:4 ladder on Qwen3-8B: report (2026-12-07)

**EXPLORATORY, screening level.** Nothing here is certified, and no speed is measured.
* **The plan,** [`nm_ladder_plan.md`](nm_ladder_plan.md), was committed and pushed (`eec9220`) before any ladder evaluation.
* **The orders** were frozen with it in [`nm_ladder_orders.json`](nm_ladder_orders.json) (SHA-256 `dbd2feeb…`).
* **The reading rule** (plan §8) was fixed before the ladder started and was not changed.
* **Every evaluation** ran at `eec9220` on a clean tree.

**Question.** How large a share of the model can be put under 2:4, with the rest left dense, before any MMLU category
loses more than 2 points?
* Under 2:4, every group of 4 consecutive input weights keeps its 2 highest |W| · ‖X‖ scores.
* Scored on Qwen3-8B's feasibility evaluation set: 9,927 items, 0-shot, paired with dense.

**Sources.** Every number below comes from a run file. Paths are relative to `~/cap-prune-runs/nm-ladder/`:

| key | file |
|---|---|
| ⟨analysis⟩ | `analysis/analysis.json` (rendered as `analysis/analysis.md`) |
| ⟨eval⟩ | `evals/<id>/{result.json, mask.json, items.npz}` |
| ⟨orders⟩ | `orders/orders.json` (= the committed orders file) |
| ⟨gpu⟩ | `gpu_time.jsonl` |

## Reading: GO

| | value |
|---|---|
| **better order** (higher median reach over seeds 0, 1, 2) | **Order D, deepest block first** ⟨analysis⟩ |
| **its reach** (seeds 0, 1, 2) | **the 30 % level in all three seeds:** 77 units, 30.56 % of prunable weights under 2:4 |
| **zeroed at the reach** | **12.96 % of all parameters** (1,061,158,912 of 8,190,735,360) |
| worst category at the reach (seeds 0, 1, 2) | +0.67 (Humanities), +0.43 (STEM), +0.47 (STEM) points |
| first level over 2 points | the 40 % level in all three seeds: Humanities +2.87, +2.57, +2.93 |
| GO needs | reach at or above the 20 % level in at least two of three seeds: **met in three of three** |
| the other order (Order S, the existing N:M mode's order); no reading attached | reach at the 10 %, 10 % and 15 % levels: 4.25 %, 4.25 %, 6.40 % of all parameters |

* **What it says.** Putting all seven matrices of the deepest 11 blocks (25–35) under 2:4 kept every MMLU category
  within 2 points in each seed: 30.56 % of the prunable weights under 2:4, 12.96 % of all parameters zeroed.
  * The worst category stayed under 0.7 points.
  * At the next level, 40 % (17.05 % zeroed, blocks 22–35 plus five matrices of block 21), Humanities lost 2.6–2.9 points.
  * The ladder does not resolve where between those two levels the 2-point line is crossed.
* **By the plan's rule, GO means a certified study on a fresh model.** Whether to run one is the user's decision.
* **The existing N:M mode's own order (Order S) reaches much less:** 4.25–6.40 % of all parameters. Its least-sensitive
  units are the shallow blocks, and 2:4 there cost more MMLU accuracy than it did on the deep blocks.

## The ladder, both orders and all seeds

**Summary** ⟨analysis⟩. A level is the share of prunable weights placed under 2:4 (plan §5); half of those weights are
zeroed.

| order | seed | reach level | units | under 2:4, share of prunable | zeroed, share of prunable | **zeroed, share of all** | worst at the reach | first level over | worst there | levels scored |
|---|---|---|---|---|---|---|---|---|---|---|
| S | 0 | 10 % | 24 | 10.02 % | 5.01 % | **4.25 %** | +1.27 (Humanities) | 15 % | +2.03 (Humanities) | 4 |
| S | 1 | 10 % | 24 | 10.02 % | 5.01 % | **4.25 %** | +0.83 (Humanities) | 15 % | +2.10 (Humanities) | 4 |
| S | 2 | 15 % | 45 | 15.10 % | 7.55 % | **6.40 %** | +1.75 (Social Sciences) | 20 % | +2.53 (Humanities) | 5 |
| D | 0 | 30 % | 77 | 30.56 % | 15.28 % | **12.96 %** | +0.67 (Humanities) | 40 % | +2.87 (Humanities) | 8 |
| D | 1 | 30 % | 77 | 30.56 % | 15.28 % | **12.96 %** | +0.43 (STEM) | 40 % | +2.57 (Humanities) | 8 |
| D | 2 | 30 % | 77 | 30.56 % | 15.28 % | **12.96 %** | +0.47 (STEM) | 40 % | +2.93 (Humanities) | 8 |

**Worst-category loss** (points, paired with dense; positive = lost) at every scored level ⟨analysis⟩. The reach is in
bold; "—" is a level the stop rule did not ask for.

| level | S-s0 | S-s1 | S-s2 | D-s0 | D-s1 | D-s2 |
|---|---|---|---|---|---|---|
| 5 % | +0.57 (STEM) | +0.53 (STEM) | +0.33 (Hum.) | +0.37 (Other) | +0.52 (Other) | +0.56 (Other) |
| 10 % | **+1.27 (Hum.)** | **+0.83 (Hum.)** | +1.07 (Hum.) | +0.49 (Other) | +0.49 (Other) | +0.52 (Other) |
| 15 % | +2.03 (Hum.) | +2.10 (Hum.) | **+1.75 (Soc. Sci.)** | +0.41 (Other) | +0.45 (Other) | +0.37 (Other) |
| 20 % | +3.27 (Soc. Sci.) | +2.90 (Hum.) | +2.53 (Hum.) | +0.19 (Other) | +0.07 (Other) | +0.30 (Hum.) |
| 25 % | — | — | +4.78 (Soc. Sci.) | +0.33 (Hum.) | +0.50 (Hum.) | +0.43 (Hum.) |
| 30 % | — | — | — | **+0.67 (Hum.)** | **+0.43 (STEM)** | **+0.47 (STEM)** |
| 40 % | — | — | — | +2.87 (Hum.) | +2.57 (Hum.) | +2.93 (Hum.) |
| 50 % | — | — | — | +8.17 (Hum.) | +8.33 (Hum.) | +8.07 (Hum.) |

Zeroed share of all parameters per level: Order S 2.15, 4.25, 6.40, 8.50, 10.60 %; Order D 2.36, 4.40, 6.45, 8.50,
10.60, 12.96, 17.05, 21.20 % (plan §5).

* **S-s0 missed the 15 % level by 0.03 points** (Humanities +2.03: 176 lost, 115 gained of 3,000). S-s2 passed the same
  level with +1.75. Order S's reach of 10 % against 15 % is decided at the margin.
* **Order D is flat up to the 30 % level,** then rises steeply. The worst category stays at +0.07 to +0.67 from 5 % to
  30 %, then goes to +2.6 to +2.9 at 40 % and +8.1 to +8.3 at 50 %.
* **The per-category tables** (loss, items lost and gained, the bound, perplexity, card) are in the appendix.

**The one-sided 95 % Clopper–Pearson union bounds** (description only, not a certificate; plan §8):
* **At Order D's reach,** every category's upper bound is below 2 points in all three seeds. The highest is +1.63
  (Humanities, seed 0; STEM, seed 2).
* **At Order S's reaches,** the highest upper bounds are +2.68 (Humanities, seed 0), +2.28 (Social Sciences, seed 1) and
  +3.88 (Social Sciences, seed 2).

## The units at the reach

* **Order D, every seed (30 % level, 77 units):** all seven matrices (q, k, v, o, gate, up, down) of blocks 25 to 35,
  the deepest 11 of 36 blocks. Blocks 0–24 are dense.
  * The units are the same in every seed.
  * The masks inside them differ by seed, because the Wanda statistics use that seed's calibration windows.
* **Order S, seeds 0 and 1 (10 % level, 24 units, the same set):**
  * block 0: q, k, v, o, down;
  * blocks 1 and 2: all seven;
  * block 3: o, gate, up, down;
  * block 4: down.
* **Order S, seed 2 (15 % level, 45 units):**
  * blocks 0–3: all seven;
  * blocks 4 and 5: q, k, v, o, down;
  * block 6: q, k, v, o;
  * block 7: q, o;
  * block 9: o.

The full lists, in selection order, are `runs.<order>-s<seed>.reach_units` in ⟨analysis⟩.

## Against the two reference points

The same 9,927 items, the same dense model and the same 2-point rule apply to all three.

| method | reach, share of all parameters zeroed | source |
|---|---|---|
| uniform one-shot unstructured Wanda | **25.43 %** (the 30 % layer-sparsity level) | [`unstructured_feasibility_report.md`](unstructured_feasibility_report.md) |
| **partial 2:4, Order D** (this run) | **12.96 %** (the 30 % level, seeds 0–2) | ⟨analysis⟩ |
| mask-only MLP-channel removal | **8.99 %** (18 steps) | [`allocation_headroom_report.md`](allocation_headroom_report.md), Part D |
| partial 2:4, Order S (this run) | 4.25 %, 4.25 %, 6.40 % (seeds 0, 1, 2) | ⟨analysis⟩ |

* **Partial 2:4 with Order D reaches about 1.4 times as far as channel removal** (1,061 M against 736 M zeroed
  weights) **and about half as far as unstructured Wanda** (2,083 M).
* **The comparison is not like for like:**
  * Each reference is one calibration seed (seed 0) on its own ladder.
  * Here the next level up from 12.96 % is 17.05 %, so the true crossing could lie anywhere in between.
  * 2:4 is the only one of the three a sparse tensor core can run as is. Channel removal shrinks the matrices
    instead. No speed is measured for any of them.
* **On the GO line:** it sits at 8.50 %, slightly below channel removal's 8.99 % (plan §7, §11). Order D clears both,
  with every seed at 12.96 %.

## Perplexity (descriptive only)

C4 validation perplexity, ratio to dense (16.056) ⟨analysis⟩:

| level | S-s0 | S-s1 | S-s2 | D-s0 | D-s1 | D-s2 |
|---|---|---|---|---|---|---|
| 5 % | 1.008 | 1.009 | 1.008 | 1.178 | 1.178 | 1.177 |
| 10 % | 1.029 | 1.030 | 1.028 | 1.213 | 1.216 | 1.212 |
| 15 % | 1.059 | 1.071 | 1.056 | 1.237 | 1.239 | 1.235 |
| 20 % | 1.077 | 1.091 | 1.075 | 1.243 | 1.246 | 1.244 |
| 25 % | — | — | 1.083 | 1.245 | 1.249 | 1.247 |
| 30 % | — | — | — | 1.262 | 1.261 | 1.262 |
| 40 % | — | — | — | 1.289 | 1.291 | 1.292 |
| 50 % | — | — | — | 1.313 | 1.315 | 1.315 |

* **The two measures rank the orders oppositely.**
  * At the 5 % level, Order D (blocks 34 and 35 only) raises C4 perplexity by 18 % and moves no MMLU category by more
    than 0.56 points.
  * Order S raises it by under 1 %.
  * At the reaches, Order D's perplexity is 26 % above dense; Order S's is 3–6 % above.
* **MMLU 0-shot letter choice is insensitive to whatever 2:4 on the deepest blocks costs in next-token prediction on
  web text.** The reading is on MMLU only, as the plan fixes, but this result bears on what a follow-up should measure.

## The 100 % level (seed 0, description)

`all-s0-L100` (card 1) ⟨eval⟩: every unit under 2:4, 42.40 % of all parameters zeroed.

| | STEM | Humanities | Social Sciences | Other |
|---|---|---|---|---|
| loss, points | +17.13 | +17.63 | **+19.70** | +16.72 |
| bound, points | [+14.52, +19.71] | [+15.09, +20.14] | [+16.02, +23.28] | [+14.05, +19.36] |
| accuracy | 48.37 % | 46.27 % | 60.21 % | 55.07 % |

Dense accuracy is 65.50 / 63.90 / 79.90 / 71.79 %. C4 perplexity is 28.24 (ratio 1.759).

## Checks, deviations and cost

**Checks.**
* **38 evaluations** ⟨eval⟩: S-s0 4, S-s1 4, S-s2 5, D-s0 8, D-s1 8, D-s2 8, plus the 100 % level.
* **Every run stopped exactly two levels past its reach,** as the stop rule asks. The two cards ran 19 each.
* **Every evaluation:**
  * the 2:4 pattern is exact in every selected unit, every masked weight is zero, and no unit failed;
  * no batch shrank;
  * none was regenerated after a restart;
  * its `items.npz` matches its recorded SHA-256;
  * commit `eec9220`, clean tree.
* **The A2 known-data checks** passed on both cards before the ladder (plan §4).

**Deviations from the plan: none.**
* Every level, order, seed and rule ran as written.
* The run was never interrupted, and the budget was not reached.
* The five decisions made without the user are recorded in the plan (§10) before any ladder evaluation. They are part
  of the plan, not deviations.

**GPU hours** ⟨gpu⟩, wall time of each card's worker with model load and idle time included:

| card | UUID | Part A (checks) | Part B (ladder) | total |
|---|---|---|---|---|
| 0 | `GPU-fd9a22de…` | 0.29 h | 1.94 h | **2.23 h** |
| 1 | `GPU-b71feb2f…` | 0.29 h | 1.94 h | **2.23 h** |
| both | | 0.58 h | 3.89 h | **4.47 h of 10** |

The ladder ran from 02:18 to 04:15 on 2026-12-07, at about 365 s per evaluation.

## Limits (known in advance, plan §11, and seen in the result)

* **The items are screening-pool items,** used before by the feasibility experiment and by Part D. The reach is a
  point-estimate screen, not a certificate.
* **The seeds vary only the calibration windows.** All three seeds score the same 9,927 items.
  * Order D's units do not depend on the seed.
  * Order S's units are nearly the same in every seed (plan §5).
  * So the three seeds show calibration noise, not item noise. They agree to the level for Order D.
* **Two fixed orders, no search.** A better order may exist. The 30–40 % gap is coarse.
* **Accuracy only.** No speed is measured and no 2:4 kernel is run. Perplexity disagrees with MMLU about the orders
  (above).

## Appendix: per-category tables

Each cell gives the loss in points, then (items lost / items gained), then the one-sided 95 % Clopper–Pearson union
bounds in points (description only) ⟨analysis⟩. Category sizes: STEM 3,000, Humanities 3,000, Social Sciences 1,254,
Other 2,673. The ppl column is C4 perplexity (dense 16.056).

### S-s0
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 7 | 2.15 % | +0.57 (63/46) [-0.42, +1.55] | -0.07 (49/51) [-1.02, +0.89] | -0.56 (17/24) [-2.04, +0.93] | -0.07 (52/54) [-1.17, +1.02] | 16.19 | 0 |
| 10 % | 24 | 4.25 % | +0.37 (98/87) [-0.91, +1.64] | +1.27 (136/98) [-0.15, +2.68] | +0.64 (39/31) [-1.27, +2.54] | +0.45 (102/90) [-1.00, +1.90] | 16.52 | 0 |
| 15 % | 45 | 6.40 % | +1.53 (147/101) [+0.08, +2.98] | +2.03 (176/115) [+0.47, +3.59] | +1.75 (59/37) [-0.44, +3.94] | +0.94 (132/107) [-0.67, +2.54] | 17.00 | 0 |
| 20 % | 62 | 8.50 % | +2.43 (204/131) [+0.76, +4.10] | +2.30 (232/163) [+0.50, +4.10] | +3.27 (81/40) [+0.84, +5.68] | +2.02 (169/115) [+0.29, +3.75] | 17.30 | 0 |

### S-s1
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 7 | 2.15 % | +0.53 (61/45) [-0.44, +1.51] | +0.00 (46/46) [-0.92, +0.92] | -0.64 (12/20) [-1.96, +0.69] | -0.11 (47/50) [-1.16, +0.94] | 16.20 | 1 |
| 10 % | 24 | 4.25 % | +0.23 (95/88) [-1.03, +1.50] | +0.83 (124/99) [-0.55, +2.22] | +0.48 (34/28) [-1.33, +2.28] | +0.26 (92/85) [-1.13, +1.66] | 16.54 | 1 |
| 15 % | 45 | 6.40 % | +1.87 (155/99) [+0.40, +3.33] | +2.10 (179/116) [+0.53, +3.67] | +1.83 (54/31) [-0.24, +3.90] | +0.82 (127/105) [-0.76, +2.40] | 17.20 | 1 |
| 20 % | 62 | 8.50 % | +2.53 (221/145) [+0.79, +4.27] | +2.90 (242/155) [+1.10, +4.70] | +2.31 (74/45) [-0.11, +4.72] | +2.36 (180/117) [+0.59, +4.12] | 17.51 | 1 |

### S-s2
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 7 | 2.15 % | +0.27 (58/50) [-0.72, +1.25] | +0.33 (56/46) [-0.63, +1.29] | -0.32 (15/19) [-1.69, +1.05] | -0.41 (46/57) [-1.49, +0.67] | 16.18 | 0 |
| 10 % | 24 | 4.25 % | +0.13 (102/98) [-1.19, +1.45] | +1.07 (134/102) [-0.36, +2.49] | +0.48 (34/28) [-1.33, +2.28] | +0.30 (94/86) [-1.11, +1.71] | 16.50 | 0 |
| 15 % | 45 | 6.40 % | +1.53 (147/101) [+0.08, +2.98] | +1.23 (171/134) [-0.37, +2.83] | +1.75 (56/34) [-0.38, +3.88] | +0.97 (130/104) [-0.62, +2.56] | 16.96 | 0 |
| 20 % | 62 | 8.50 % | +2.07 (208/146) [+0.35, +3.78] | +2.53 (245/169) [+0.69, +4.37] | +2.31 (74/45) [-0.11, +4.72] | +2.06 (167/112) [+0.34, +3.77] | 17.26 | 0 |
| 25 % | 72 | 10.60 % | +3.80 (277/163) [+1.92, +5.68] | +4.03 (326/205) [+1.98, +6.08] | +4.78 (101/41) [+2.20, +7.34] | +3.74 (234/134) [+1.80, +5.67] | 17.39 | 0 |

### D-s0
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 14 | 2.36 % | +0.00 (46/46) [-0.92, +0.92] | -0.10 (40/43) [-0.97, +0.77] | -0.24 (11/14) [-1.43, +0.95] | +0.37 (32/22) [-0.42, +1.17] | 18.91 | 1 |
| 10 % | 27 | 4.40 % | +0.10 (56/53) [-0.89, +1.09] | -0.23 (48/55) [-1.20, +0.73] | -0.40 (15/20) [-1.78, +0.99] | +0.49 (39/26) [-0.38, +1.35] | 19.48 | 1 |
| 15 % | 40 | 6.45 % | +0.07 (64/62) [-0.99, +1.13] | +0.23 (56/49) [-0.74, +1.21] | +0.00 (19/19) [-1.44, +1.44] | +0.41 (43/32) [-0.52, +1.34] | 19.86 | 1 |
| 20 % | 53 | 8.50 % | -0.10 (49/52) [-1.06, +0.86] | +0.17 (42/37) [-0.69, +1.02] | +0.00 (14/14) [-1.25, +1.25] | +0.19 (38/33) [-0.72, +1.09] | 19.95 | 1 |
| 25 % | 63 | 10.60 % | +0.07 (63/61) [-0.99, +1.12] | +0.33 (58/48) [-0.64, +1.31] | +0.00 (17/17) [-1.37, +1.37] | +0.15 (46/42) [-0.86, +1.15] | 19.99 | 1 |
| 30 % | 77 | 12.96 % | +0.50 (73/58) [-0.58, +1.58] | +0.67 (62/42) [-0.30, +1.63] | +0.16 (20/18) [-1.28, +1.60] | +0.19 (47/42) [-0.82, +1.20] | 20.27 | 1 |
| 40 % | 103 | 17.05 % | +0.90 (155/128) [-0.65, +2.45] | +2.87 (201/115) [+1.25, +4.48] | +0.24 (42/39) [-1.80, +2.28] | +1.27 (115/81) [-0.19, +2.73] | 20.70 | 1 |
| 50 % | 126 | 21.20 % | +6.80 (385/181) [+4.71, +8.88] | +8.17 (397/152) [+6.13, +10.19] | +4.78 (110/50) [+2.04, +7.50] | +5.84 (283/127) [+3.82, +7.84] | 21.09 | 1 |

### D-s1
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 14 | 2.36 % | -0.03 (50/51) [-0.99, +0.92] | -0.17 (45/50) [-1.10, +0.76] | -0.08 (14/15) [-1.35, +1.20] | +0.52 (37/23) [-0.31, +1.36] | 18.92 | 0 |
| 10 % | 27 | 4.40 % | -0.03 (56/57) [-1.04, +0.98] | -0.03 (55/56) [-1.03, +0.97] | -0.24 (17/20) [-1.66, +1.18] | +0.49 (41/28) [-0.41, +1.38] | 19.52 | 0 |
| 15 % | 40 | 6.45 % | +0.20 (65/59) [-0.85, +1.25] | +0.27 (59/51) [-0.73, +1.26] | +0.24 (20/17) [-1.18, +1.66] | +0.45 (45/33) [-0.50, +1.39] | 19.89 | 0 |
| 20 % | 53 | 8.50 % | +0.03 (53/52) [-0.94, +1.01] | +0.07 (43/41) [-0.81, +0.94] | +0.00 (13/13) [-1.21, +1.21] | +0.07 (34/32) [-0.80, +0.95] | 20.00 | 0 |
| 25 % | 63 | 10.60 % | +0.33 (69/59) [-0.74, +1.40] | +0.50 (66/51) [-0.52, +1.52] | -0.08 (16/17) [-1.43, +1.27] | +0.11 (48/45) [-0.92, +1.14] | 20.06 | 0 |
| 30 % | 77 | 12.96 % | +0.43 (80/67) [-0.71, +1.57] | +0.37 (67/56) [-0.68, +1.41] | -0.16 (19/21) [-1.63, +1.32] | +0.22 (49/43) [-0.80, +1.25] | 20.24 | 0 |
| 40 % | 103 | 17.05 % | +0.83 (149/124) [-0.69, +2.36] | +2.57 (186/109) [+1.00, +4.13] | +0.32 (45/41) [-1.78, +2.42] | +1.05 (111/83) [-0.41, +2.50] | 20.74 | 0 |
| 50 % | 126 | 21.20 % | +6.57 (377/180) [+4.49, +8.63] | +8.33 (399/149) [+6.30, +10.35] | +4.31 (105/51) [+1.59, +7.00] | +5.72 (288/135) [+3.67, +7.76] | 21.12 | 0 |

### D-s2
| level | units | zeroed (all) | STEM | Humanities | Social Sciences | Other | ppl | card |
|---|---|---|---|---|---|---|---|---|
| 5 % | 14 | 2.36 % | -0.03 (50/51) [-0.99, +0.92] | -0.17 (45/50) [-1.10, +0.76] | -0.40 (11/16) [-1.63, +0.83] | +0.56 (38/23) [-0.28, +1.40] | 18.90 | 1 |
| 10 % | 27 | 4.40 % | +0.00 (55/55) [-1.00, +1.00] | -0.37 (44/55) [-1.31, +0.58] | -0.24 (17/20) [-1.66, +1.18] | +0.52 (42/28) [-0.38, +1.42] | 19.47 | 1 |
| 15 % | 40 | 6.45 % | +0.13 (62/58) [-0.90, +1.17] | +0.33 (57/47) [-0.64, +1.30] | +0.00 (17/17) [-1.37, +1.37] | +0.37 (43/33) [-0.56, +1.31] | 19.84 | 1 |
| 20 % | 53 | 8.50 % | +0.13 (56/52) [-0.85, +1.12] | +0.30 (47/38) [-0.58, +1.18] | -0.16 (14/16) [-1.45, +1.14] | +0.22 (39/33) [-0.69, +1.14] | 19.97 | 1 |
| 25 % | 63 | 10.60 % | +0.07 (70/68) [-1.04, +1.17] | +0.43 (67/54) [-0.61, +1.47] | +0.24 (22/19) [-1.25, +1.73] | +0.22 (53/47) [-0.84, +1.29] | 20.02 | 1 |
| 30 % | 77 | 12.96 % | +0.47 (84/70) [-0.70, +1.63] | +0.43 (67/54) [-0.61, +1.47] | -0.08 (18/19) [-1.50, +1.34] | +0.19 (52/47) [-0.88, +1.25] | 20.26 | 0 |
| 40 % | 103 | 17.05 % | +1.10 (160/127) [-0.46, +2.66] | +2.93 (200/112) [+1.32, +4.54] | +0.56 (46/39) [-1.53, +2.64] | +0.94 (113/88) [-0.54, +2.41] | 20.75 | 1 |
| 50 % | 126 | 21.20 % | +6.27 (372/184) [+4.19, +8.33] | +8.07 (389/147) [+6.05, +10.07] | +4.31 (107/53) [+1.55, +7.04] | +6.02 (290/129) [+3.99, +8.05] | 21.11 | 0 |
