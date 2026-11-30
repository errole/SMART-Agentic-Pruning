# Study 2 confirmation: handoff (paused 2026-11-30, resume Saturday 2026-12-05)

The same note is in the run folder: `~/cap-prune-runs/study2/confirm/HANDOFF.md`.

## State

* **Branch** `research/study2-confirm` (pushed).
* **Code:** the confirmation code is commit `2d34078`. This note is committed on top of it and changes only this file.
* **Plan:** `docs/study2_plan.md` is the registered version, unchanged.
* **Freeze list:** `3600b644…`.
* **Arm A** was not run (the user, 2026-11-29). H4 is "not evaluated".

## What is done

| step | result | record |
|---|---|---|
| CPU tests (step 1b) | 14 confirmation tests; the full suite at `2d34078` passed (234 tests, exit 0) | `~/cap-prune-runs/_tests/2026-11-29_2d3407851a1b/record.json` |
| Dry run (step 1c) | Qwen3-8B seed 0 on the 9,927 feasibility items. Every per-item result equals the feasibility run's. All 8 mask hashes are equal, and the claim is 20 %. No sealed item was read. | `~/cap-prune-runs/study2/dryrun/check.json` |
| Qwen3-4B | claims 32.5 / 32.5 / 30 % (seeds 0, 1, 2); 3.73 h | `~/cap-prune-runs/study2/confirm/qwen3-4b/confirm.json` |
| Qwen3-8B | claims 32.5 / 32.5 / 30 %; 5.53 h | `~/cap-prune-runs/study2/confirm/qwen3-8b/confirm.json` |
| Qwen3-14B | claims 35 / 35 / 35 %; 9.37 h | `~/cap-prune-runs/study2/confirm/qwen3-14b/confirm.json` |
| Granite-3.3-8B-Instruct | **not started**; its sealed set is unread | — |

Each finished model has the same checks:
* the sealed set was read once (`invocations.jsonl`: one `items_read` event, one `finished` event), on a clean tree at `2d34078`, after the first regenerated mask matched its frozen hash;
* all 36 masks equal the freeze list;
* no batch was shrunk.

**The pause.** The chain was stopped before Granite on 2026-11-29 at 19:06, by the user's decision. Qwen3-14B then ran to the end in its one invocation, so there is no deviation from plan §5. Because the driver loop was ended, `driver.log` has no "end qwen3-14b" line. The completion is recorded in `qwen3-14b/invocations.jsonl` and `confirm.json`.

## Start Granite (about 7 GPU hours)

Before starting:
* the tree is clean (`git status` prints nothing);
* `HEAD` is on `research/study2-confirm`;
* no other Python process is on the GPU.

From the repository root, in Git Bash:

```bash
.venv/Scripts/python.exe -m capprune study2 confirm --config configs/study2.yaml --model granite-3.3-8b >> ~/cap-prune-runs/study2/confirm/granite-3.3-8b.log 2>&1; echo "exit $?"
```

* **It reads Granite's sealed set once.** Do not interrupt it.
* **Crashes.** A crash is resumable from its cache, but the restart would be a second sealed read. Stop and decide before re-running.
* **Which commit is recorded.** Granite's records will show the commit of this note, not `2d34078`. The two differ only in this file (check with `git diff --stat 2d34078 HEAD`); the report states it.

## After Granite

1. **Check Granite's records:** one `items_read` event and one `finished` event, the masks equal to the freeze list, `confirm.json` present.
2. **Analysis:** `python -m capprune study2 analyze --config configs/study2.yaml` (CPU). It writes `~/cap-prune-runs/study2/confirm/analysis.json` and `analysis.md`: the claims re-derived, S1–S7, and H1–H3.
3. **Report:** `docs/study2_report.md`, covering:
   * H1–H3 against the plan §7 criteria, and H4 as not evaluated;
   * the per-run claims and every secondary;
   * the deviations;
   * every number citing its run file.

   Then update the README row.
4. **Carry into the report:**
   * Qwen3-4B seed 1 passes 32.5 % at 2.998 points (Other: upper 0.029980), a near miss;
   * 4B and 8B claim the same level in every seed;
   * the pause, and Granite's separate session and commit.
5. **Full test suite**, with the exit code checked and the documented record written.
6. **Push, then open a PR to `main`. Do not merge it.**
7. **The documented backup:** `python -m capprune backup --stage E:/cap-prune-backups --dest E:/cap-prune-backups --dest "<OneDrive project folder>/CAP-Prune-backups"`
