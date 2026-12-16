# Gemma 128-agent benchmark handoff

**Stopped after round 12 of 32 on 13 December 2026 at 10:51 Bogotá (UTC−5).** Seed 101, dual learning, has **1,536 decisions saved at tick 384**. Resume from disk at round 13, tick 385. This trial has 20 rounds left, followed by eight more trials. The noon check was canceled. No automatic restart or Qwen launch is scheduled.

## Resume from disk on the original Mac

The worker [paused at the checkpoint](../results/gemma-128.RrEJ5a/recovery/pause-384.log) and was then [shut down to release its 23 GiB footprint](../results/gemma-128.RrEJ5a/recovery/release-384.log). The supervisor and timing process exited and the queue lock was released. The supervisor recorded this deliberate stop as `failed`. The old trial’s live JSON still says `running` because it records the last completed round. Both checkpoint copies matched the verified SHA-256. After shutdown, a CPU restore check recovered all 1,536 decisions and identified round 13 as next.

From the repository root, check that the queue is still stopped. The last two commands should show no lock holder or active campaign process. If a new trial is already running or replaying, leave it alone.

```sh
D=results/gemma-128.RrEJ5a
T="$D/101-dual-reconstructed"
jq '{status,trial,completed}' "$D/status.json"
jq '{tick,rounds:(.timeline|length)}' "$T/live_status_1_dual_lora_lean.json"
wc -l "$T/decisions.jsonl"
ls -l "$T/round-state.pt" "$D/recovery/round-12-384.pt"
/usr/sbin/lsof "$D/lock"
ps -axww -o pid,ppid,stat,command | grep '[g]emma-128[.]RrEJ5a/.*[.]py'
```

When ready, connect AC power and launch the [recovery supervisor](../results/gemma-128.RrEJ5a/continue_run.py) once. This resumes the **whole queue**. Avoid the original `run.py`, which can repeat a partial trial from scratch.

```sh
D=results/gemma-128.RrEJ5a
nohup /usr/bin/caffeinate -s /usr/bin/nice -n 12 .venv/bin/python -B -u \
  "$D/continue_run.py" >> "$D/continuation.log" 2>&1 </dev/null &
```

The supervisor’s selection check chose `101-dual-reconstructed/round-state.pt` and the fresh output directory `101-dual-reconstructed-retry2`. After model initialization, check the new trial log for `Restored 1536 decisions through tick 384, next round 13` and then tick 385. A live restart is still pending. Future sampling can vary on Metal.

**Keep the entire local results directory.** Git ignores it and the model files. The working tree includes uncommitted changes on top of `5fdbb56`. Preserve all attempts and report session timings separately. See [Gemma recovery](reproduction.md#restarting-single-world-gemma).

## What the checkpoint establishes

- Round 12 finished training and eight apprentice crossovers. Shared rank stayed at four. [CPU restore](../results/gemma-128.RrEJ5a/recovery/cpu-384.log) checked the decision history, random states, optimizer metadata across 258 projections and sampled tensors. The archive passed its integrity check. The [retained copy](../results/gemma-128.RrEJ5a/recovery/round-12-384.pt) has the same SHA-256 and survives replacement of the live checkpoint. A [fresh Lean and physics replay](../results/gemma-128.RrEJ5a/recovery/verify-384.log) verified all 1,536 actions, rewards and round summaries, with **294 passes from 1,416 Lean checks** and one discovery. This replay does not test future sampling.
- The original `101-dual` exhausted Metal memory before tick 319. All 1,152 decisions through round nine survived byte for byte. The original checkpoint held only samples, so we reconstructed learning and reran round ten from tick 289. Sampled shared updates had cosine similarity 0.761. Only 28 of 79 responses logged in both attempts matched. **Report this trial separately.** See the [recovery record](../results/gemma-128.RrEJ5a/101-dual-recovery.md).
- Releasing unused Metal memory between waves got the run past the failure. The resumed process peaked at 31.29 GiB through the pause. Later rounds remain unverified. New processes also retry cleanup once under high allocator overhead. We tested that retry with simulated counters only.

## Why progress may have stalled

Kael-098 made the only accepted discovery at decision 98, before any training. The first shared update came in round two. This verifies the learning path but leaves the benefit of sharing open.

In [rounds 3–12](../results/gemma-128.RrEJ5a/recovery/exploration-384.json), all 1,280 actions targeted Zone III. Of these, 262 reached physics. **Every simulation yielded 17.2692 W/m² against a target of 520.** Of the simulated designs, 212 paired quartz with piezo basalt. No proposal used the luminescent spore available since tick 3. In the [solver](../reference/Principia/principia/world/continuum_pde.py#L181), changing the Bragg pair count cannot tune the spectrum without a luminescent mechanism. The [scripted control](../results/gemma-128.RrEJ5a/recovery/strict-control.log) passed with a known design.

All 36 personal updates in rounds 10–12 came from below-target designs earning about +0.140 each. They covered 23 distinct agents. The [reward rule](../reference/Principia/principia/world/archipelago.py#L501) awards +0.18 for passing Lean and deducts about 0.04 for this physics result. This could reinforce repetition. The first nine rounds lack per-agent update logs.

After the baseline, test a single exploration change. When an outcome repeats, ask agents to try an unused parent mechanism without naming the solution. Keep the world, verification, learning settings, seeds and decision budget fixed. Measure distinct parent mechanisms, distinct simulated outcomes and verified discoveries against the unchanged baseline.

## Finish the Gemma comparison

1. Keep the [single-world profile](../profiles/gemma-128.toml) unchanged. Each of 128 agents acts once per round in waves of four. That gives 32 ticks per round, a meeting every two rounds and 4,096 decisions in 32 rounds. The 512-token cap matches the paper. Replies can end earlier. The [paper used 256 agents and waves of 16](reproduction.md#how-the-gemma-pilot-differs-from-the-paper), so this is a scaled experiment.
2. Check all nine entries in `$D/summary.json` against the [schedule](../results/gemma-128.RrEJ5a/schedule.json) and each replay log. The queue rotates `dual`, `personal` and `frozen` across seeds 101, 202 and 303. Allow several days for 36,864 decisions. Track memory at training and meetings, and allow about 35 GiB free for checkpoint replacement in the active trial. Prior trials retain their own files.
3. For each seed report Lean passes and checks, accepted novel discoveries, zones unlocked, distinct simulated results, agents updated, first shared update and peak memory. Compare personal learning with frozen inference first. Compare dual with personal only after the shared weights change. Matching seeds can produce different trajectories. Run a separate clean 101 dual trial for a fully uninterrupted comparison.

## Qwen follow-up

Both local Qwen3.5 MLX 4-bit models passed [all 21 file checks](../results/gemma-128.RrEJ5a/recovery/qwen-checksums.log). Only the [settings previews](../results/gemma-128.RrEJ5a/recovery/qwen-previews.jsonl) ran for this handoff. In earlier [scripted learning probes](../results/learning-check.8J6aqk/summary.json) across both sizes, seven of 32 responses reached physics and none passed. The [six autonomous 4B trials](../evidence/communities/summary.json) produced zero acceptances in 576 decisions. The [optimisation report](optimisations.html) measures performance. Whether either model improves discovery remains open.

Keep Qwen separate from the Gemma queue. Run one model at a time on a quiet Mac. First check the scripted learning controls with `RUN_QWEN_FIXTURES=1 .venv/bin/python -m pytest -q -s test_local.py`. Then try four rounds per size so agents act both before and after the first meeting. These commands **only preview** the settings.

```sh
for model in qwen3.5-4b qwen3.5-9b; do
  PYTHONHASHSEED=101 .venv/bin/python -B swarm.py --model "$model" --backend mlx \
    --mode principia --agents 128 --wave 4 --batch 4 --rounds 4 --tokens 512 \
    --arm dual --seed 101 --scoring selected --mlx-cache-mib 512 \
    --score-cache off --lean-filenames stable --dry-run
done
```

For each real pilot, set `model` to one size, set `out` to a new directory and run the command inside the loop with `--out "$out"` in place of `--dry-run`. After completion, run `PYTHONHASHSEED=101 .venv/bin/python evidence/check_evidence.py "$out"`. Check all 512 decisions, finite losses, actual updates, memory and exploration.

Keep direct MLX settings fixed across arms, including frozen. Stable mode replaces the random part of Lean filenames with zeros in Qwen prompts only. Qwen trains seven final-block projections versus Gemma’s 258, so compare arms within each model.

Before committing to 32-round Qwen runs, add and test MLX round recovery. The current launcher accepts `--round-checkpoints` and `--resume-from` only for single-world Gemma. Test interruption across a meeting, including model and optimizer state, random streams, decision history and world replay. Then repeat the three-arm, three-seed comparison for each size. Use [the launcher](../swarm.py) for arms. [The benchmark driver](../benchmark.py) varies community structure.
