# Study 1 certified checkpoints on FreebaseQA: the logits-check fallback (2026-12-11)

**EXPLORATORY.** This rule was committed and pushed before any further scoring, after the diagnosis below. The original
plan (`docs/hw_followup_plan.md`, section 4) is unchanged.

## Why a fallback

The first Study 1 scoring launch stopped on Granite-3.3-2B-Base checkpoint `d4e8a03092a69a701eb3` (runs
`cap_top1__t00__s0` and `ppl_top1__t00__s0`).
* **The failure:** the materialized model agreed with the masked model on the top-1 token at **69 of 73** positions
  (0.945), below the plan's ≥ 0.95. Its relative L2 passed (0.0110, 0.0186, 0.0162; the limit is ≤ 0.05).
* **The cause, from the diagnosis** (`~/cap-prune-runs/hw-followup/study1/diagnose_d4e8a03092a69a701eb3.json`, commit
  `f82f30c`):
  * **bf16 margins.** The largest |materialized − masked| bf16 logit difference over all 73 positions is 0.625. At the
    four flips, the two models' top-2 margins are (0.000, 0.125), (0.000, 0.125), (0.125, 0.500) and (0.125, 0.000).
    Three of the flips are exact ties in one model, and every margin is below 0.625.
  * **float32.** With both models in float32, top-1 agreement is 73 of 73 and the relative L2 is 5.5e-7, 8.8e-7 and
    8.7e-7.

## The rule

The bf16 rule stays as it is for every checkpoint: relative L2 ≤ 0.05 per prompt, and top-1 agreement ≥ 95 % pooled.
The fallback applies only when the bf16 check fails:

> A checkpoint that fails the bf16 top-1 criterion is accepted if the float32 check meets both conditions.

**The two conditions:**
1. **float32 relative L2:** with both models in float32, the relative L2 difference of the logits is at most **1e-3**
   for every prompt. The float32 copy is made from the loaded bf16 weights; the bf16-to-float32 conversion is exact.
2. **bf16 margins:** every bf16 top-1 flip has a margin smaller than the largest |materialized − masked| bf16 logit
   difference over all positions of the three prompts. Both models' top-2 margins at the flip must be smaller.

**Scope and failure.**
* The fallback covers only a failure of the top-1 criterion. A failure of the bf16 relative-L2 criterion still stops
  the run.
* If the float32 check fails either condition, the run stops and reports a real materialization difference.

## Applying it

* **Checkpoint `d4e8a030…`** meets both conditions (see the diagnosis above) and is accepted by the fallback.
* **The two checkpoints not yet scored** (`d4e8a030…` and `0d707e01b3ca82a6c31e`) get the bf16 check first, and the
  fallback only if it fails.
* **The six checkpoints scored in the first launch** passed the bf16 check there. That check is re-run, and its numbers
  recorded, before the format check.
* **Reporting:** the deviation is recorded in `docs/hw_followup_report.md` (second addendum) with the failing numbers
  and the diagnosis.
