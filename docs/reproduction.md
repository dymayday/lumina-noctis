# Reproducing the experiments

[← Lumina Noctis](../README.md)

There are three different questions you can ask of this repository. The commands below run from the repository root.

| Question | Setup | Run |
| --- | --- | --- |
| Do the recorded decisions lead to the reported outcomes? | `./setup.sh replay` | `.venv/bin/python evidence/check_evidence.py` |
| What will a fresh group of agents do? | `./setup.sh` | `.venv/bin/python swarm.py --agents 8 --wave 2 --rounds 4 --tokens 512 --arm dual --seed 101` |
| Do the published alloy models score as reported on cached data? | `./setup.sh refit` | `.venv/bin/python refit.py` |

Only the second command generates new decisions. The first two use the PRINCIPIA world in §2.7 of the [paper](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery). The third is a separate §2.6 experiment.

## Installation

All setup modes require a native arm64 terminal on an Apple Silicon Mac. You need `git`, `uv`, `curl`, `shasum`, `tar` and `zstd`. The refit skips Lean and model weights, but uses the same Python dependency lock. We tested on macOS, not Linux or Windows.

`setup.sh` uses `uv` to create a local Python 3.12 environment and sync [pinned packages](../requirements.lock). It fetches [selected files](../reference.sha256) from two pinned releases into `reference/`. The paper is linked below and is not needed for setup. Replay adds Lean 4.36.0 under `.local/lean/` and builds the PRINCIPIA kernel. The default live setup also fetches the [Gemma files](../gemma.sha256) into `.local/gemma/`. The scripts use the workspace Lean binaries even if you have another version installed globally.

Rerun setup to resume partial downloads if the server supports it. A partial file that fails its SHA-256 check is discarded; rerun setup to start it over. If an existing file fails verification, inspect it and move it aside before trying again. The refit checks four input digests before loading NumPy objects or evaluating saved Python laws. Do not substitute untrusted code or data.

## Persistent learning

The [research principle](../README.md#our-research-principle) governs the primary experiment. We ask whether a population starting with the same policy becomes more capable through experience, whether its members specialize, and whether they reach the published discoveries. The result can be zero verified discoveries.

### Paper rules comparison

Use `--paper` for a fresh, sequential MLX comparison. Run setup once for each set of weights before starting any model.

```bash
./setup.sh gemma
./setup.sh qwen3.5-4b-bf16
./setup.sh qwen3.5-4b
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u study.py --paper
```

The [Gemma BF16](../profiles/paper-gemma.toml), [Qwen BF16](../profiles/paper-bf16.toml) and [Qwen 4-bit](../profiles/paper-4bit.toml) studies occupy `gemma/`, `qwen/` and `qwen-4bit/` under the printed root. All three start with a new world and new adapters. The controller snapshots and locks every study at launch. Only one model runs at a time. Training and independent world replay must succeed before the next study starts. All 32 rounds count for both comparisons in `precision-comparison.md`.

Each study uses 256 agents, 16 per wave, four responses per batch, 512 output tokens, seed 101 and the same learning settings. Gemma adapts 258 projections across 42 layers. Both Qwen runs adapt 176 across 32 layers. The simulation uses the [pinned PRINCIPIA release](https://github.com/lamm-mit/Principia/tree/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db). The Mac uses MLX, BF16 personal storage, FP32 active training slices and the published 16 reference directions. The release code hardcodes six directions. Tokenization, batching, hardware and random sampling can change trajectories.

The single-world default is `--protocol paper` (coordination 7, simulator 1). It uses the released prompt and notebook, public compiler feedback, JSON extraction, action defaults, seed checks, parent ordering, formal verification, physical solver, novelty, royalties and rewards. The released trainer includes every accepted breakthrough in shared training, while the novelty count uses the world's own flag. The extra prediction theorem, wired-source test and counterfactual tests belong to [simulator 2](#simulator-integrity). An accepted result under the paper rules can fail those separate checks.

We retain local execution safeguards. Generated Lean repairs can use the released default or behavioral `decide` or `omega` tactics. An empty repair queue receives the released no-ticket outcome. When a repair would run, the launcher blocks arbitrary helper code. It excludes malformed compiler inputs, nonfinite JSON numbers and unsupported target identifiers. To limit numerical overflow, the four physical settings must have magnitude below one million after conversion. As in the release, nested settings take precedence over top-level values and nonnumeric settings fall back to the baseline. Each decision log preserves the raw response, the extracted object and the normalized action. A successful replay checks choices, rewards, outcomes, physics and verification counts. It cannot establish that independent generation will reproduce the paper's results.

For a technical interruption, set `ROOT` to the three-study directory and use `.venv/bin/python -B -u study.py --resume-paper "$ROOT"`. This checks the stored source and replays completed studies before continuing. A partial first round starts again in a new attempt if no checkpoint was saved. A version-2 checkpoint cannot seed a paper-rules study.

#### Scoring and personal updates

The three default profiles use eager scoring and the released cap of 12 personal updates throughout. The December 15 comparison `paper-20261215-170320` has a separate amendment at the end of Gemma round 15. Its world, reward thresholds and decision budget stay fixed.

- **Scoring.** With `--scoring selected`, the trainer scores the raw response under the unchanged policy only when the response qualifies for an update. This uses the original prompt and a separate inference pass before the optimizer step. It never substitutes the gradient-traced score. The amended schedule starts selected scoring in round 16 for Gemma and round 1 for both Qwen precisions. The report omits the full-run Gemma versus Qwen timing comparison because their scoring histories differ.
- **Learning.** With `--top13-from-round 16`, every population can update up to 12 agents in rounds 1–15 and up to 13 in rounds 16–32. This departs from the paper and can change future decisions. The [trainer patch](../trainer.patch) applies to a separate copy of the pinned trainer. At 13 selections it divides the summed losses by 13, giving the last response the same weight as each member of a pair. With fewer qualifying responses the released loss calculation stays unchanged.

Both options apply to all-layer MLX Dual runs under the paper rules. The cap counts eligible responses after rewards and royalties settle. A round can have zero updates. The checkpoint loader accepts the change from the original eager Gemma configuration only on the specified round boundary. The saved source, schedule and recovery record identify the settings for continuation.

### Standalone Qwen study

After `./setup.sh qwen3.5-4b`, preview or launch the standalone Dual campaign.

```bash
.venv/bin/python swarm.py --config profiles/persistent.toml --arm dual --round-checkpoints --dry-run
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u study.py
```

The [fixed profile](../profiles/persistent.toml) uses Qwen3.5-4B on direct MLX, seed 101, one shared world, 256 persistent identities, 16 agents per wave and batch, 16 waves per round and 32 rounds. Each decision has a 512-token output cap. The entire budget is 8,192 decisions. Agents in each wave see the same world snapshot before any of their actions execute. The simulator processes the submitted actions in player order. Later waves see the resulting world.

The [runner](../study.py) schedules Dual only. All agents retain private notebooks, learn from their own experience and share a public registry and measurements. Mentors transfer personal weights. The shared adapter can change at a meeting after an accepted breakthrough. This single campaign cannot isolate the causal effect of shared weights.

The released trainer selects at most 12 qualifying actions after each round. Relative advantage includes royalties. A zero-reward action can qualify if the group did worse. Mentorship compares cumulative rewards every two rounds. The research question includes how these rules behave when agents struggle. They stay fixed throughout the run.

### Earlier queue protocol · Gemma followed by Qwen

Install both models with `./setup.sh` and `./setup.sh qwen3.5-4b`. For two fresh, sequential Dual campaigns, run

```bash
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u study.py --pair
```

The controller creates separate `gemma` and `qwen` studies under the printed directory and locks both. It saves both profiles and source snapshots before training. Each study waits for four consecutive five-second readings with at least 55% idle CPU and one-minute load below the logical core count. In pair mode, the controller repeats the ten-minute quiet check until it passes. It starts Qwen only after Gemma exits successfully and its world replay passes. A training or replay failure stops the sequence. Use the individual study paths with the [observer](#swarm-observatory) or [recovery instructions](#progress-and-interruptions). Resuming one study runs that study only. If Gemma was interrupted, verify its completed replay before using the saved Qwen controller with `--continue-study` to start the untouched second study.

The [Gemma profile](../profiles/pair-gemma.toml) and [Qwen profile](../profiles/pair-qwen.toml) each use 256 agents, 16 per wave, 32 rounds, 8,192 decisions and seed 101. Both use the published schedule of 16 ticks per round and one meeting every 32 ticks. The dashboard shows the decision budgets separately when opening smaller studies.

Both start with fresh weights for their adapters and share no history. Gemma 4 E4B uses the full 258 projections on Metal. Qwen3.5-4B uses seven final-block projections on MLX. They also differ in precision, tokenization, sampling and gradient computation. A difference in outcomes cannot be attributed solely to the base model.

Gemma generates four responses at a time to limit activation memory. The runner builds all 16 prompts before sampling and waits for all 16 responses before applying any action. The four groups share one world snapshot and one tick. Each wave contributes one wave leader to the sample log. The model sees the same information at the same points in the schedule, but grouping can change the random draws and numerical results.

For Gemma populations above 128 or waves above four, the Mac stores each personal B matrix and its AdamW moments in BF16, as in the released CUDA implementation. The active training slices and optimizer calculations use FP32. Smaller Gemma configurations retain the previous FP32 storage and checkpoint format. Reserve space for two complete checkpoints during replacement.

Both profiles set `protocol = "queue"` (version 6). It adds the released runner’s current `QueueState` line to version 5. Below two registered parents, the line asks agents to formalize visible phenomena first. It then describes available actions, or requests a composition when the open zones are exhausted. It chooses no parents, coefficients or settings. The simulator, rewards, private feedback and learning rules stay fixed.

### Matched Qwen precision comparison

The following describes the earlier version-6 schedule for `pair-20261215-132953`. Gemma stopped after round 7 at tick 112 with 1,792 decisions. The checkpoint was archived and neither queued Qwen run started. The fresh paper comparison uses the same model order with new weights for every adapter. In the retired schedule, Gemma 4 E4B continued from its round-4 checkpoint on MLX. Its replay was to gate [Qwen3.5-4B BF16](../profiles/precision-bf16.toml) in `qwen/`. Successful BF16 replay gates [Qwen3.5-4B 4-bit](../profiles/precision-4bit.toml) in `qwen-4bit/`. Each Qwen campaign starts with a fresh world and fresh adapters. The original seven-projection Qwen schedule and source are preserved in `migration/qwen-original/`. The default `--pair` profiles remain available for their original experiment.

Both Qwen profiles use the same Dual schedule, queue protocol, seed 101, 256 agents, 32 rounds, 16 decisions per wave, four per batch, and 512 generated tokens per decision. They share temperature 0.75, top-k 64, top-p 0.92, eager scoring, and the same chat template with thinking disabled. They differ only in the frozen backbone precision. Both use BF16 personal adapters and optimizer storage, with FP32 active slices and AdamW calculations.

The [all-layer MLX implementation](../gemma_mlx.py) trains the corresponding projections across all 32 Qwen layers. Eight full-attention blocks each have separate query, key, value and output projections. The other 24 blocks each use a fused QKV projection and an output projection. All 32 blocks contribute three feed-forward projections. This gives 176 trainable adapter sites. Qwen-specific recurrent gates and convolutions stay frozen. The linear attention layers use MLX-LM's differentiable recurrence for training and its inference kernel for generation and old-policy scoring. Layer recomputation limits retained activations.

Install both pinned models with `./setup.sh qwen3.5-4b-bf16` and `./setup.sh qwen3.5-4b`. The [BF16](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-bf16/tree/475632ded9a95863da4e4b235ab9ccbc5d3cc6bf) and [4-bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/tree/32f3e8ecf65426fc3306969496342d504bfa13f3) exports have identical tokenizer and template files. On the M3 Max with MLX 0.32.5, applying affine 4-bit quantization in groups of 64 on the GPU to the BF16 language weights reproduced all 747 packed, scale and bias tensors exactly. All 177 unchanged language tensors matched too. CPU rounding differed in this check.

Use `.venv/bin/python -B -u study.py --follow-qwen-4bit "$PAIR"` once when the matched BF16 study is already queued under the pair lock or has completed. The follower waits for the lock, checks the profiles and successful replay, then runs the second Qwen campaign. For an interrupted follower, use its saved `source/study.py --continue-study`. Both entry points check the BF16 prerequisite. Each dashboard identifies the model precision and adapter count.

After all three replays, [the comparison script](../compare_precision.py) writes the data for `precision-comparison.md`. To print it again, run `.venv/bin/python -B compare_precision.py "$PAIR"`. Gemma and Qwen BF16 are compared over rounds 5–32, with 7,168 decisions each. Gemma retains four rounds of MPS history. Different architectures, tokenizers, and earlier decisions limit interpretation of model differences. The full Qwen comparison covers 8,192 decisions per precision. Later prompts can differ as histories diverge. One matched seed measures the realized difference in these campaigns, with no estimate of variation across seeds. Times include simulation and training. They are sensitive to other workloads on the Mac.

### Earlier simulator-2 prompts

For the earlier private-feedback experiment use `--protocol syntax` (`coordination_version = 5`, `simulator_version = 2`). The [prompt builder](../coordination.py) takes the two formula fields directly from the [released prompt](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L227-L241). The examples show `0.4*x + 0.6*y` for the real prediction and `2*p.1 + 5*p.2` for the integer expression. These illustrate notation. They carry no guarantee of passing either check. The local schema leaves the physical settings blank and explains the optional whole-expression integer divisor.

When the parser rejects a formula, the submitting agent sees the applicable rule alongside the original submission in its next private notebook. For example, a slash in `lean_expr_int` produces an explanation of the separate divisor field. For an unresolved two-input domain proof, the local message describes the obligation to keep outputs in range. It omits raw compiler text and temporary paths, including any clipped goal. The released world instead quotes a short diagnostic. The system supplies no corrected expression, parent choice, parameter value or retry. The public ticket still shows only its ID and a failure label.

The December 14 study used `--protocol neutral` (version 4). It keeps its original prompts, including the status-only syntax feedback. Both versions show the physical constraints, full ranges for the active challenge, public registry and assay observations. They give no search assignment, role or peer draft summary. The private notebook shows up to ten recent parsed submissions with their outcomes. It keeps the latest entry whole and drops older entries one at a time to fit a 3,200-character display budget. The full history remains in the decision log. Resume a study with its saved source and start a new directory for a protocol change.

The launcher accepts one JSON object. It rejects malformed or ambiguous JSON, missing physical controls and unspecified repair tactics. It keeps the chosen parent order even when the original assembly builder would swap the inputs. The parser accepts equivalent notation such as implicit multiplication and translates integer variables into Lean projections. Agents can submit their own proof tactics. The original statement stays locked. No generated action gets a retry, and the simulator never searches for better parameters.

### What counts as evidence

- Check the first successful design, first nonzero shared update and subsequent actions separately. If the shared adapter stays at zero, this run never tests its effect on decisions.
- Read the per-round action counts, personal updates by outcome, separate cumulative seed, proposal and repair verification counts, simulations and accepted designs in the campaign’s `behavior.json`. A recognized action counts as an attempt even if later rejected. Use `decisions.jsonl` to inspect the individual trajectories. Inspect `summary.json` for crossovers, distinct learners, novelty and the first round with nonzero shared weight norm.
- To measure behavioral persistence, pair each agent’s choices in rounds 1–16 with all of their choices in rounds 17–32. Count the fraction of pairs with the same recognized action, then subtract the exact expected fraction if the second half’s identities were randomly permuted within each 16-agent wave. Unclassified actions contribute no matches. The comparison preserves both wave position and group-wide shifts. If everyone repeats the same action, the excess is zero. A positive value suggests individual consistency. It can arise from differences in notebooks or opportunities, and requires separate evidence of skill or learning. It does not reproduce the paper’s clustering of neural weights.
- This is a single-seed adaptation of §2.7. The original used Gemma across 258 projections. The earlier simulator-2 standalone study adapted seven projections in Qwen’s last block and used [additional verification rules](#simulator-integrity). Do not compare raw Lean pass counts across the two protocols or infer a general effect from one seed.

### Progress and interruptions

The output directory under `results/` holds a source snapshot, the schedule and source hashes, `status.json`, the campaign log and a summary after independent world replay. Training starts only after four consecutive five-second readings with at least 55% CPU idle and one-minute load below the logical core count. A standalone study stops after ten minutes without a quiet window, on process failure or on failed replay. Quiet starts do not guarantee a quiet machine throughout a run.

Use the saved source only after confirming the original process has stopped. Set `STUDY` to the directory printed by the launcher. Only resume your own trusted study.

```bash
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u "$STUDY/source/study.py" --continue-study
```

The worker and controller hold the same lock so a surviving worker prevents a second launch in that directory. The runner rechecks a finished campaign without regenerating it. For an interrupted campaign it resumes the latest complete nonfinal round in a new directory, preserving prior attempts. It stops if no checkpoint exists for a started campaign. A partial round runs again. On the same backend the checkpoint restores the optimizer, weights, random streams and history. For MLX checkpoints, the loader also reconstructs prompts before applying each wave and checks their token digest. Session timings exclude earlier sessions. A disappointing result never triggers a restart.

#### Continuing Gemma on MLX before Qwen starts

For a stopped pair with a completed large Gemma Dual checkpoint and untouched Qwen study, set `PAIR` to the pair directory. Use the same command for a subsequent interruption during the MLX portion of Gemma.

```bash
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u study.py --continue-mlx-pair "$PAIR"
```

The controller preserves the original source and schedule, saves a separate runtime snapshot under `gemma/mlx`, and runs the next `dual-resume-N` attempt in the same Gemma study. Qwen keeps its original source and starts only after Gemma and world replay succeed. The two dashboard paths stay the same.

[Gemma on MLX](../gemma_mlx.py) loads the pinned Google BF16 weights and tokenizer directly with MLX-LM and Transformers. MLX runs the text model, completion scoring and gradients on the GPU. PyTorch on the CPU holds the adapter state and performs optimizer steps, SVD and crossover. The loader restores all 258 projections, reference directions, shared factors, BF16 personal factors and AdamW moments, plus the canon and world history. It saves an MLX checkpoint before sampling again. Gemma keeps four responses per batch, eager old-policy scoring, the three end tokens, top-k 64, temperature 0.75 and top-p 0.92.

The live report, final report and study summary label the full campaign `mixed`. Their `recovery` field records the previous and current backends, the transition tick and the MLX seed derived from the first eight bytes of the SHA-256 digest of the saved MPS random state. The current configuration and checkpoint specify `mlx`. The CPU random state carries over. The MPS checkpoint has no prompt digest, so the first MLX save establishes one from the reconstructed history. Floating-point kernels and random draws differ across backends.

In `pair-20261215-132953`, MPS completed rounds 1–4 through tick 64 with 1,024 decisions. The MLX continuation starts at tick 65. This pair uses an earlier saved worker that labels the current session `mlx` in live and final reports. Its `recovery` field records the switch. The updated summary reader recognizes both report formats. Gemma MLX requires the large checkpoint layout, used above 128 agents or above four agents per wave.

### Swarm observatory

Set `STUDY` to the directory printed by [study.py](../study.py). In a second terminal run the observer and open the printed HTML path in a current browser. No web server or model is needed.

```bash
.venv/bin/python -B observatory.py "$STUDY" --watch
```

The [observer](../observatory.py) reads local logs and, when available, a trusted local round checkpoint. It writes a separate dashboard directory. The watcher checks for new data every eight seconds. The page checks for a new file every ten seconds. Stopping the watcher leaves the study untouched. Omit `--watch` for a self-contained snapshot. Both outputs include agent responses and can include derived adapter statistics. The page receives no model weights. Keep the dashboard local if the underlying research is private.

Wave samples update the decision counter. The three maps share a slider that stops at the last **complete round**. Play the history, select an agent or follow a link to see the underlying decisions. The top counters show current progress even during playback.

- **Milestones** shows each agent’s highest category to date. Rings identify personal updates in the displayed round.
- **Specializations** groups agents by their observed roles. Rings identify agents whose role changed in that round. Open a star to inspect the evidence, pick an earlier period in its history or browse the roster by role.
- **Knowledge network** shows directed links. References go from a registered author to an agent naming the work as a parent or support. Each distinct visible ID counts once per draft, including rejected drafts. Only registry items in the last 32 entries before the wave are eligible. Lineage links require an accepted design and point from direct parent authors to its creator. Neither view includes self-links. Mentorship links show reconstructed transfers, including repeated transfers between the same two agents. Hover to isolate links or select an agent to inspect incoming and outgoing activity.

The [observer’s analysis](../observations.py) replays saved actions in a separate world to recover authorship, action counters and exact cumulative rewards including royalties. Use the replay setup with Lean available. The observer caches the analysis until completed decisions change. Milestones remain usable if replay is unavailable. At each meeting the observer applies the [released ranking and reward-gap rule](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L518-L538). If the number of reconstructed pairs differs from the logged transfer count, the observer withholds that meeting’s pairs. A transfer alone cannot show that the apprentice improved.

**How the stars move.** Play begins with a visual spread and animates the recorded rounds. The Milestones and Specializations orbits use progressively smaller bands for each action that registers a seed, crafts an instrument or completes an accepted design. In a successful proof repair, the burst and inward move belong to the agent completing the repair. Registry lineage still follows the original design author. A gold burst marks a new accepted design, including one that misses the novelty test. Rejected and replicated designs earn neither the burst nor the inward move.

Within each band, agents cluster by observed role and by their most frequent ordered pair of other agents’ visible parent records for the same challenge. A pair must lead outright with at least two drafts. Hover to see agents who share it. This is evidence of a repeated choice, even when drafts fail. Within-group spacing and the transition between rounds are illustrative. Grid keeps fixed seats. The network puts sources inside and other agents outside.

Glow increases logarithmically with distinct peers who referenced an agent’s work, used it in an accepted lineage or received mentorship from that agent. The first two views pulse from mentor to apprentice only for the selected round. The network pulses along the selected kind of link, with dense flows isolated on hover. Repeating pulses show the same events. Reduced-motion settings preserve the markers and stop animation.

**Reading the two figures.** Exchange across roles groups all agents by observed behavior. It adapts the paper’s wide network graphic without assigning experimental guilds. Links count unique directed pairs through the displayed round. Diamonds mark contributors and circles scale with peer reach.

**Exploring exchanges.** Select an agent to keep it as A. B starts as its most frequent peer under the active filter, counting events in both directions and breaking ties by agent ID. **Pin A** limits the arrows, slider and **Tour** to that agent’s connected peers, in the same order. Unpinned navigation follows agent ID, including everyone in All and only linked agents for an individual filter. Select a name to open the agent’s history.

The filters count distinct directed pairs. The two timeline rows count events by round for the selected pair. Light travels from author to referencing agent, mentor to apprentice, or parent author to the creator of an accepted design. Each visible parent or support ID counts separately, even in a rejected draft. A design can have both a reference and a lineage event. Repeated pulses replay the same connection.

The circular tree follows the [published adapter analysis](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/scripts/plot_principia_publication_suite.py#L463-L534). The observer checks the checkpoint’s schedule, timeline and decision prefix, then measures each personal B matrix’s Frobenius norm across all seven projections for last-layer Qwen or every sixth adapted projection for all-layer studies. This samples 43 of 258 Gemma projections and 30 of 176 Qwen projections. For agents whose norm vector has length above 10⁻⁷, Ward clustering uses the square root of one minus cosine similarity between norm vectors. Branch lengths indicate nesting depth. Spokes show the closest average-linkage merge distance on a relative scale. The inner ring gives quartiles of the proposal proxy. The outer ring gives the observed role. Roles never enter the distance calculation.

**Exploring a pair.** The initial selection is the first leaf in tree order and its closest neighbor. Hover over a leaf to preview it. Select it to keep the comparison. **Pin A** holds that agent fixed while you choose B. The slider, arrow buttons and **Tour** move through agents at one checkpoint. Select a name for that agent’s history through the dashboard’s selected round.

The observer includes each active agent’s normalized projection norms in the page. The bars show squared components as percentages. Last-layer Qwen uses query, key, value, output, gate, up and down order. All-layer studies label every sixth projection starting at 1, ending at 253 for Gemma and 175 for Qwen. The vertical scale stays fixed across the checkpoint. The displayed distance uses the unrounded profiles. It equals the Euclidean distance between the two unit vectors divided by √2. A distance of zero means identical relative norm profiles. The underlying weights, total change and behavior can still differ.

Nearest-neighbor agreement compares each active agent’s role with that of its closest adapter profile. The exact expected agreement under random reassignment of the same roles is the sum of `nᵣ(nᵣ − 1)` over roles divided by `N(N − 1)`. This descriptive comparison cannot establish learned specialization. Mentorship can activate a personal adapter without a direct optimizer step. The observer shows the tree only at or after its labeled checkpoint and never fills in earlier weights. The runner overwrites the previous round checkpoint and can finish with a checkpoint one round behind the log.

**How roles are inferred.** We apply the authors’ [Figure S11 classification](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/scripts/plot_principia_publication_suite.py#L309-L332) to each complete round using only history available then. The paper applied it at the end. We verified the rule against the published Dual artifacts and recovered 94 Delvers, 111 Alchemists, 11 Artificers and 40 Philosophers. The simulator’s raw dominant-action label uses a different calculation.

The first matching rule determines the role.

1. Accepted composition creators are Crossover Alchemists.
2. Agents who crafted an instrument, caused an unstable simulation or attempted to repair a queued proof are Continuum Artificers.
3. Seed authors are Frontier Delvers.
4. Agents with cumulative reward of at least 2.20 after rounding to four decimal places are Lean Philosophers. This matches the released player records. Mentorship uses the full reward precision.
5. Agents whose counted composition actions minus Lean rejections reach seven are Crossover Alchemists. This proxy can include syntax failures. The detail panel shows actual proposals that passed Lean separately.
6. All others are default Frontier Delvers, drawn with hollow marks.

Confidence is a local stability score. Each of the last five rounds carrying the same role with supporting evidence adds 20 points. Rounds before the study began and default assignments earn zero. Default Delvers display no score. A consistent label is no guarantee of skill. None of this analysis is visible to the agents or used for training.

The December 14 launch listed three campaigns. Both follow-ups were withdrawn during Dual, as recorded in its `amendment.json`. Version 4 stopped intentionally after the round 29 checkpoint at tick 464 (7,424 decisions). Its controller reports a signal interruption. The local `early-stop.json` records the checkpoint and decision digests. The original controller could also stop at the withdrawn Personal directory after a completed Dual replay. Check the final report and `summary.json` before claiming completion. Compare only completed rounds and keep the two histories separate.

### Checking the paper

[paper_check.py](../paper_check.py) fetches the published Dual summary and generation samples from the same pinned release as setup, verifies SHA-256 digests and runs in an isolated process. No weights or prompts are transferred to the live campaign.

```bash
.venv/bin/python -B paper_check.py
.venv/bin/python -B paper_check.py --run "$STUDY/dual" --rounds 11
```

The [reference result](../evidence/paper-dual.json) recovers the recorded prerequisites from the seed log and instrument events. It replays the two winning proposals in their original order and checks all recorded upstream physics fields. The release logs 5,864 sampled generations for 8,192 decisions. This test cannot reconstruct the authors’ entire training trajectory.

- **Bridge at tick 10.** Both versions accepted the recorded design and computed 3,287.3625 kN·m².
- **Optical relay at tick 501.** The upstream version accepted 940.5621 W/m². The corrected simulator rejected the temperature input before Lean. The published design pairs endothermic salt with a spore, lacks a connected Bragg source and uses zero times its second real input. The original assembly name supplied the Bragg flag. Explicit source and prediction checks matter when interpreting this difference.

The [11-round comparison](../evidence/paper-replay-r11.json) holds the first 2,816 generated responses fixed and replays them in order through each world, with local proof restrictions in both. The original parser, default handling, treatment of the divisor and subsequent world state can differ. The original rules sent 44 compositions to physics, including 18 unstable designs and 26 other failures. The corrected world rejected 36 for missing mechanisms and eight at Lean. Neither accepted a design. This does not predict what new agents would generate with the original feedback.

At that point, 104 of 110 personal updates followed unsuccessful or repeated actions, including 63 attempts to repair an empty proof queue. The other six registered seeds or crafted instruments. The shared adapter stayed at zero. The published Dual campaign had already accepted its bridge in round one, before any personal update. These results separate the initial generation gap from later learning. The choice of model, prompt, adapter coverage and verification rules all differ.

### Where the persistent study differs from Campaign II

This table documents the earlier simulator-2 study. The [paper protocol](#paper-rules-comparison) supersedes its prompt, authorship, verification, physics and learning rules. The comparison target is the Dual run in [§§2.7 and 4.7, Table 4 and Tables S9–S12](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery). The [pinned runner](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py) and [published results](../evidence/paper-dual.json) provide implementation and outcome evidence. The partial generation log cannot establish the exact prompt or every launch setting used for the published run.

**What matches.** The [persistent profile](../profiles/persistent.toml) keeps one world with 256 agents, 16 per tick, 32 rounds, an 8,192-token input limit, a 512-token output limit, temperature 0.75 and top-p 0.92. It uses personal rank 8, shared increments of 4 up to rank 24, the released top-12 update rule every 16 ticks, and ranked mentorship and shared learning every 32 ticks. Agents communicate through the registry, public events, assays and weight transfers. The experiment runs Dual only, so it cannot measure the paper’s relative gain over the other arms.

| Area | Published method or released implementation | Persistent study |
| --- | --- | --- |
| Model and trainable weights | Gemma-4-E4B-it in BF16 on CUDA, 258 adapted projections across 42 language layers | [4-bit Qwen3.5-4B on MLX](../qwen_mlx.py), seven projections in the final block. Different tokenizer, chat template, sampling and gradient implementation. Qwen thinking is disabled. |
| Prompt and memory | Released runner gives two formulas, example settings, queue guidance, up to ten clipped notebook entries and a public compiler excerpt | Version 4 removed the examples and detailed syntax feedback. Version 5 restores the formula examples and adds private explanations. Full recent entries replace clipped ones. Both omit the release’s queue guidance, example settings and public compiler excerpts. |
| Authorship | Release extracts a JSON object from text, can tolerate trailing commas, supplies defaults and may swap parents | [Launcher](../swarm.py) requires a single unambiguous object, explicit choices and active controls. It preserves parent order and restricts repair tactics. Both use the original strict formula parsers. Local certification further limits `expr_real` to addition, subtraction, multiplication and division by nonzero numeric constants. Local `lean_divisor` extends the integer representation. |
| Formal verification | Lean 4.36.0 checks typed wiring, integer bounds and behavior. The simulator evaluates the separate real prediction. Repairs lock the statement hash. | [Additional theorem](../integrity.py) binds the prediction to the integer result at the operating point and checks that both inputs contribute. Duplicate seeds skip verification. The locked repair statement also binds the prediction and operating parameters. |
| Physics and novelty | Released solvers infer mechanisms from map names and use an uncoupled model score and domain counts for novelty | [Simulator 2](#simulator-integrity) follows connected sources, checks the operating input and measures the effect of removing mechanisms. The published bridge passes. The published optical relay fails before Lean. |
| Learning signal | The released training loop saves each accepted breakthrough for distillation. The world separately records novel designs. | [Campaign loop](../campaign.py) trains shared weights only on accepted designs passing the local interaction test. The same personal selection rule can favor unsuccessful actions over larger penalties. Old-policy scoring is deferred to selected actions. |
| Measurements | The paper uses 576 probes across nine projections and a 43-projection tree. The release samples wave leaders and selected outcomes. | The same sketch code samples seven projections (448 probes). The [tree](../observations.py) uses all seven. Local decisions are logged in full. Compare matched ticks and distinguish acceptance, novelty, proof checks and successful simulations. |

**The paper and the release also differ.** The [released CLI](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/cli.py#L108-L128) takes the runner defaults for temperature (0.80), personal and shared learning rates (0.0002 and 0.00015) and KL weight (0.03). The [reference capture](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L349-L362) requests six directions. The local profile follows the paper on all five values (0.75, 0.0003, 0.0004, 0.02 and 16). The upstream command below inherits the release defaults.

**Why the syntax change matters.** Through round 20 of the December 14 study, the original formula parsers rejected 3,190 of 4,766 proposals. Of 2,406 integer rejections, 2,287 contained a slash. In 2,645 of the 3,190 cases the same agent had submitted the identical rejected completion earlier. At the same 5,120 decisions, the published Dual timeline recorded 4,843 Lean checks. The released world counts at most one check per decision and rejects syntax before Lean. That leaves at most 277 syntax failures, including room for all other unchecked actions. The sampled file alone cannot supply the exact count. The [earlier prompt trials](#agent-coordination) changed multiple fields at once. A fresh version 5 run is needed to measure whether the swarm improves.

### Original upstream baseline

Keep the unmodified [pinned release](https://github.com/lamm-mit/Principia/tree/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db) separate. The original world and prompt remain in `reference/Principia` after setup. Use the release’s environment, Gemma 4 E4B weights, Lean 4.36.0 and CUDA hardware for its full baseline. From that directory the release accepts

```bash
python3 -m principia.cli real-gemma --device cuda --n-players 256 --ticks 512 \
  --players-per-wave 16 --day-ticks 16 --convocation-ticks 32 --max-new-tokens 512 \
  --arms 1_dual_lora_lean --seed 101 --work-dir results/upstream
```

The local replay checker uses the upstream simulator for the original unversioned archives. The paper protocol uses the released world with local execution safeguards. Earlier numbered protocols continue to use their original simulator.

## Simulator integrity

Coordination versions 1–6 record `simulator_version = 2` in the config, live status and final report. The launcher [builds a separate copy](../prepare_simulator.py) from the pinned sources and [the local patch](../simulator.patch). The files in `reference/` remain unchanged. Replay matches simulator 1 to coordination version 7, and simulator 2 to versions 1–6. Unversioned archives keep their original replay path. It rejects unknown versions. Older training checkpoints have different settings and cannot resume under version 2.

Two earlier Qwen3.5-9B proposals paired a reed with a spore. The original simulator inferred cooling from the generated beam assembly name and an optical cavity from the generated collimator name. Renaming those assemblies alone dropped their simulated results below threshold. The original Lean statements also stayed identical when the real prediction changed. [Regression tests](../test_integrity.py) preserve both examples.

Applying the 256 historical actions in their original order under version 2 rejected Nova-170 for missing cooling and left Kepler-214’s frontier locked. Testing the two designs directly in the corrected solvers yielded 777.78 kN·m² against 2,400 and 70.69 W/m² against 520. This check held the old actions fixed. The fresh Qwen runs below generated new actions.

These [additional rules](../integrity.py) apply only to simulator 2.

1. **Sources.** Follow typed wires to the final output. Match the source maps against the trusted seed catalog using interfaces, formulas, parameters and physical domain. Names, unattached maps, bridges and tuning parameters confer no mechanisms. Only the final assembly sets the operating parameters. Cross-domain adapters evaluate the donor at its own input witness. The final collider also takes `support_ids` in beam, optical order. Both must be previously verified, passing designs in the local registry.
2. **Verification.** Lean still checks integer domains and the threshold. An additional theorem translates the real assembly into rational arithmetic at the actual parent wire values. Both formulas must give zero at the origin, decrease when either input is removed and reach the threshold. The integer result must agree with the real prediction within the challenge tolerance. The rational result must match the evaluated prediction within 10⁻⁹. The statement hash covers the formula and the design, including operating parameters. Repair can change tactics only.
3. **Simulation.** The design must supply the required mechanisms, survive the simulation, meet its target and predict the simulated metric within 22% for the beam and optics, 24% for power or 25% for the collider. The simulation remains the empirical check. Lean's prediction theorem covers one operating point and assumes the supplied parent values. It provides no guarantee about the physics, unit conversions or generalization to other inputs.
4. **Interaction.** For a passing design, repeat the simulation without each of the two tested mechanisms and without both. The additive prediction equals the two single-removal results summed together minus the result without both. All three measurements and the additive prediction must fall below the target for `is_novel_u_perp` to be true. The diagnostics expose all four values. This replaces the old R² field. It measures interaction within the benchmark. Only a newly registered design with this flag enters shared training.

| Challenge | Required mechanisms | Tested pair |
| --- | --- | --- |
| Magma rift | Grading and cooling | Grading and cooling |
| Prism caverns | Luminescence and Bragg reflection | Luminescence and Bragg reflection |
| Piezo peaks | Piezoelectricity and induction | Piezoelectricity and induction |
| Horizon collider | All six above plus superconductivity | Superconductivity and cooling |

The power challenge illustrates why the run without both mechanisms matters. At `shunt_q = 3.2`, the combined design delivers 2,517.75 kW, above the 2,500 kW target. The electrical surge alone delivers 2,531.50 kW. The design can pass the engineering challenge, but it earns no novelty credit or shared training example.

Agents can use `+`, `-`, `*` and division by a nonzero numeric literal in `expr_real`. The integer expression uses `+`, `-` and `*`. An optional positive integer `lean_divisor` scales the whole integer expression by integer division. This allows a high-output parent to feed a lower-range assembly. The prompts explain these constraints. The new rules change the task, so comparisons with earlier runs mix changes in model behavior and verification.

## Agent coordination

The [earlier 4B round](../evidence/simulator-v2/4B/decisions.jsonl) exposed a problem with the prompt. Its sample JSON included a 10° angle and a cooling gain of 0.5. After the [failed beam in wave 4](../evidence/simulator-v2/4B/decisions.jsonl#L54), 160 of the 161 later reed-and-salt drafts repeated those settings. One draft omitted them. None reached a second simulation. The old public log showed the failed settings and output but omitted the two formulas that passed Lean. The agents also had no personal update until all 256 had acted.

This section documents earlier **guided** experiments. Use `--protocol guided` for version 3. It is separate from both autonomous protocols. The [coordination code](../coordination.py) changes the information agents receive and checks their explicit choices. The underlying Lean, physics and novelty gates stay the same.

- **Explore.** Prompts give the allowed ranges for the active challenge and show placeholders for formulas and settings. Each lab rotates suggestions across quarters of the ranges. A 16-agent beam wave covers all 16 suggested combinations of angle and cooling quarters. Agents can ignore the suggestions. No setting is filled in to force diversity.
- **Share.** All prompts in a wave are built before its first action executes. Later waves see local counts for proposals with registered parents, common outcomes and the most frequently proposed pair. These are draft counts. Since version 2, agents also see up to three pairs most often rejected for missing mechanisms. Version 3 limits the public repair ticket to an ID and a failure label. Only designs with a simulator result supply public formulas, measured outputs and settings. The latest such record is attributed to its author. It can inform a retry even when the design failed. Sharing a failure grants no discovery credit or shared training example.
- **Follow up.** Some agents are encouraged to look for missing phenomena or instruments. After a simulation, some are asked to consider preserving the formulas and varying one setting. Agents choose the next action. Other labs see only the verified records transferred at meetings. Burning the library clears the local notes.
- **Check authorship.** The launcher rejects unavailable phenomena, missing instrument choices, unknown actions and missing physical settings. It does not substitute another seed or run additional trials for the agent. The decision log records the generated completion and the resulting status. Training uses the original rollout. Each new campaign begins with an empty board, independent of earlier runs and offline diagnostics.

The [first coordination trial](../evidence/coordination-v1/summary.json) removed both the numeric examples and some of the syntax guidance. In that trial, 156 actions were rejected for invalid Lean syntax. Version 2 gives the arithmetic rules next to each formula field. Both fields can use `x` and `y` for the parent values. The existing parser translates them into `p.1` and `p.2` in the integer expression. No example coefficients or equations appear in the action template.

**Why version 3 changed the prompts.** Versions 1 and 2 inherited a public proof ticket that included raw compiler output. In version 2 the compiler printed the rejected expression from [decision 97](../evidence/coordination-v2/4B/decisions.jsonl#L97). Of the next 144 decisions after that wave, 62 integer formulas included both 56 and 1000. [Decision 117](../evidence/coordination-v2/4B/decisions.jsonl#L117) contained the compiler expression verbatim. This undermines the independence of those attempts. Reconstructing the same 144 ticket prompts with version 3 removed the diagnostics from all of them. The original ticket stays intact for the verifier. Version 3 also adds the optional `lean_divisor` field to the action template, without supplying a value. Neither previous trial used it as a JSON field.

The replay checker uses the original behavior for older runs without a coordination version. A checkpoint must match the current settings. Guilds require guidance. The community benchmark profile explicitly selects guided version 3 for all three modes.

### What changed in the 256-agent runs

We compared four separate Qwen3.5-4B rounds using [the same profile](../profiles/qwen-256.toml), seed 101 and a 256-token response limit. Each run started from an empty registry and fresh adapters. The earlier prompt included the fixed sample settings described above. None of the coordination trials used those examples, prior decisions or offline controls. We retained both intermediate trials, including the syntax regression and exposed diagnostics.

| Measure | [Earlier prompt](../evidence/simulator-v2/4B/decisions.jsonl) | [Coordination 1](../evidence/coordination-v1/summary.json) | [Coordination 2](../evidence/coordination-v2/summary.json) | [Coordination 3](../evidence/coordination-v3/summary.json) |
| --- | ---: | ---: | ---: | ---: |
| Reed-and-salt drafts in waves 5–16 | 161 | 34 | 148 | 131 |
| Drafts specifying both controls | 160 | 34 | 140 | 127 |
| Distinct angle and gain pairs | 1 | 34 | 64 | 70 |
| Drafts using the most common pair | 160 | 1 | 13 | 13 |
| Distinct explicit pairs reaching Lean in the same window | 1 | 2 | 36 | 29 |
| Invalid Lean syntax across all waves | 5 | 156 | 138 | 128 |
| Proposals reaching Lean across all waves | 142 | 3 | 48 | 49 |
| Proposals reaching physics across all waves | 1 | 0 | 0 | 0 |
| Accepted designs | 0 | 0 | 0 | 0 |

The first five rows use the same ordered parents and wave window as the original repetition finding. The first four include drafts later rejected for syntax or other reasons. Each explicit pair counts once for diversity, without filling in omissions. Row five counts only settings on proposals that reached Lean. In the [second trial](../evidence/coordination-v2/4B/decisions.jsonl), the old example occurred once in that window. Of 138 invalid integer expressions across the round, 134 contained a division sign. The verifier requires division to be specified separately. None of the 48 proposals sent to Lean passed.

In [version 3](../evidence/coordination-v3/4B/decisions.jsonl), the old example settings occurred just once in the comparison window. Across all waves, 245 actions contained a top-level `lean_divisor` field. However, 127 of 128 rejected integer expressions still contained `/`. All 49 proposals that reached Lean failed. Reconstructing the round showed that all 192 prompts with pending tickets contained only a ticket ID and failure label in the public ticket field.

The software deliberately guided exploration. Of the beam drafts with both settings in range, 68 of 223 in version 1, 60 of 231 in version 2 and 66 of 240 in version 3 landed in both suggested quarters. This counts all parents and waves. We split each range into four equal intervals, assigning internal boundaries to the higher interval. The broader coverage reflects guided search. It does not show that the agents learned to diversify on their own.

These runs show no improvement in verified discoveries. None of the coordination trials exercised sharing a completed simulation in live generation. The [scripted test](../test_coordination.py) covers that path. Each agent acted once, before any weight updates, so this comparison measures prompt behavior at one seed. It cannot establish a benefit from shared training or isolate which prompt change caused the difference.

All three coordination runs replayed all 256 decisions. Rebuilding the prompts at wave boundaries reproduced the original token digests. To check outcomes and rewards without model weights, run

```bash
.venv/bin/python evidence/check_evidence.py evidence/simulator-v2/4B evidence/coordination-v{1,2,3}/4B
```

## Qwen3.5 on Apple Silicon

Choose one of the **mlx-community** 4-bit conversions. These are community conversions of the post-trained Qwen models, not original Alibaba weight files. Each setup checks every file against the matching SHA-256 manifest and skips Gemma. Run one experiment at a time.

```bash
./setup.sh qwen3.5-4b
.venv/bin/python swarm.py --model qwen3.5-4b --agents 4 --rounds 2

./setup.sh qwen3.5-9b
.venv/bin/python swarm.py --model qwen3.5-9b --agents 4 --rounds 2
```

- [4B conversion, 32f3e8e](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/tree/32f3e8ecf65426fc3306969496342d504bfa13f3) · [4B checksums](../qwen3.5-4b.sha256)
- [9B conversion, 938d891](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [9B checksums](../qwen3.5-9b.sha256)

**Online learning (`dual`, `personal`).** Direct MLX runs the quantized language model on the GPU. The oMLX completion API does not return gradients or update per-agent weights. The launcher therefore uses MLX directly for these arms and rejects an explicit `--backend omlx` rather than turning learning off.

The original [Qwen adapter](../qwen_mlx.py) trains seven projections in the final full-attention decoder block (Q, K, V, output and three MLP projections). The earlier 31 blocks stay frozen, so gradients need not cross Qwen’s recurrent layers. MLX computes completion log probabilities and their gradients. The pinned PRINCIPIA code handles GRPO, AdamW, mentorship and shared SVD updates using CPU tensors. This is why the PyTorch `device` field reads `cpu`. The model still runs on Metal. The runner disables thinking in Qwen’s chat template.

**Inference only (`frozen`).** By default the launcher checks an already running oMLX server on `127.0.0.1:8000` for the selected model. To use the pinned files with an isolated [oMLX](https://github.com/jundot/omlx) server (tested with 0.8.6rc1), run this in a separate terminal from the repository root:

```bash
omlx serve --headless --host 127.0.0.1 --port 18172 --base-path "$PWD/.local/omlx" --model-dir "$PWD/.local/mlx" --no-cache --no-hf-cache
```

```bash
.venv/bin/python swarm.py --model qwen3.5-4b --arm frozen --omlx-port 18172
```

Use Ctrl-C to stop the server. The launcher checks the model ID. It cannot check the server’s file hashes. In `auto` mode, an unavailable server, missing model or failed request switches the current decision and the rest of the run to direct MLX. The client is loopback-only and does not send credentials.

For comparisons, force `--backend mlx` or `--backend omlx` to prevent mixing. Use the isolated oMLX server above and disable **Force Sampling** both globally and for the model so it honors the requested temperature, top-p and top-k. In the final report `backend` is `mlx`, `omlx` or `mixed`. The field `omlx_decisions` counts decisions served before any fallback. Token counts include padding and oMLX output is re-tokenized locally, which limits their usefulness for timing comparisons.

These runs change the backbone, precision and adapter coverage relative to §2.7. They are not a live port of the Qwen3 alloy experiments. Gemma remains the default for the recorded experiment. After installing both Qwen sizes, run `RUN_QWEN_FIXTURES=1 .venv/bin/python -m pytest -q -s test_local.py` for the scripted controls. They substitute known actions for generation and check personal updates and a verified shared update. The two-community controls for 4B and Gemma also check that a second lab can use a verified result without receiving discovery credit.

## 256 agents with simulator version 2

We ran Qwen3.5-9B followed by Qwen3.5-4B on the same 64 GiB M3 Max. Both used the [256-agent profile](../profiles/qwen-256.toml), 4-bit MLX weights, seed 101, a 256-token response limit, 16 waves and a GPU batch of 16. Only model and output directory differed. Each process started after four consecutive five-second readings with at least 55% idle CPU and one-minute load below 16. The highest sampled loads were 5.30 for 9B and 4.25 for 4B.

| One round | 4B | 9B |
| --- | ---: | ---: |
| Wall time including initialization | 470.77 s | 530.11 s |
| Decisions per minute | 32.63 | 28.98 |
| Peak process footprint | 9.806 GB | 12.330 GB |
| Generation including prompts | 413.97 s | 489.38 s |
| Verification and world actions | 27.47 s | 1.74 s |
| Input tokens | 293,504 | 206,544 |
| Unpadded output tokens | 24,207 | 28,007 |
| Newly registered seeds | 4 | 2 |
| Composition Lean passes / checks | 1 / 142 | 0 / 0 |
| Proof repair passes / checks | 0 / 23 | 0 / 0 |
| Simulated proposals | 1 | 0 |
| Accepted designs | 0 | 0 |

4B registered the cooling salt in [wave 3](../evidence/simulator-v2/4B/decisions.jsonl#L36). [Kepler-054](../evidence/simulator-v2/4B/decisions.jsonl#L54) predicted 3,498.5 kN·m². Lean accepted the claim at the given inputs. The simulated beam delivered only 1,163.7 against a target of 2,400, and its deflection exceeded the 0.45 m limit.

9B built a calorimeter in [wave 1](../evidence/simulator-v2/9B/decisions.jsonl#L9) but only registered reed and spore. All 224 composition attempts used that pair. Syntax checks rejected 108, another 109 lacked a required mechanism and seven used the wrong operating input. The two successful Lean checks were seed registrations.

Both runs parsed 256 decisions and updated 12 personal adapters. The first shared meeting takes place after two rounds. Neither run reached it. The work per decision differed, so these observations compare two complete runs at one seed. They cannot isolate the effect of model size or establish a discovery advantage.

The [measurement summary](../evidence/simulator-v2/summary.json) records source hashes at timing and lists subsequent changes under `replay_changes_sha256`. The run directories contain preflight samples, five-second load readings and excerpts from macOS `/usr/bin/time -l`. Peak footprint uses decimal GB and excludes separate Lean processes.

After timing, we restricted the registry signature to inputs used by the target solver and required the run without both mechanisms to miss the target for novelty. Neither timed run produced a passing design, so neither change affected its decisions or rewards. We also removed trailing spaces in patch context lines and verified that the generated simulator modules stayed byte-identical. Both decision logs replayed, and rebuilding the prompts with each tokenizer reproduced the original token digests.

```bash
.venv/bin/python evidence/check_evidence.py evidence/simulator-v2/4B evidence/simulator-v2/9B
```

## Sizing a swarm

Direct MLX uses `mlx_cache_mib = 512` for its process-wide cache of free GPU buffers. This leaves the model, active tensors and live attention state intact. The limit does not cap total memory. Use `--mlx-cache-mib -1` in a fresh process to leave MLX at its library default, or 0 to disable this cache. The setting does not control a separate oMLX server.

Final-layer Qwen defaults to `scoring = "selected"`. The original GRPO trainer ranks decisions after royalties settle. Only when it reads an eligible decision’s old-policy score does the runner evaluate that response under the unchanged personal weights, before the optimizer step. It retains a separate forward pass with the original prompt and completion text. To compare against scoring every response at generation time, use `--scoring eager`. The cumulative count is `old_policy_scores` in the timeline and final report. Frozen runs need no old-policy scores.

### Reusing frozen layers in Qwen scoring

Set `score_cache = "reference"` in TOML or pass `--score-cache reference` with a trainable Qwen arm and selected scoring. The default is `off`. This switch is independent of `mlx_cache_mib`.

For each selected response, the reference pass saves the full sequence entering the last decoder block. The old-policy pass can reuse it when the input token IDs match exactly. Both passes run final attention with the causal mask, then normalization and the output head with their own adapter settings. A mismatch falls back to a full forward pass. The current policy always runs the full model under gradient tracing. In local checks, MLX attention produced different values under tracing even with identical inputs. Sharing the reference pass with the current policy changed the update.

The cache holds up to two sequences, one training microbatch. A 1,024-token sequence uses 5 MiB on 4B or 8 MiB on 9B for the saved BF16 activations. Longer sequences need proportionally more. The runner discards entries as it scores the old policy and clears leftovers when training ends. No activations are shared with generation or trunk distillation.

Use the paired benchmark to check both settings on the same schedule.

```bash
.venv/bin/python benchmark.py --compare-score-cache --seeds 101 202 --quiet-start
```

Each mode and seed runs twice in fresh processes. The first setting alternates by mode and reverses for the second seed. For both settings the paired benchmark adds `--lean-filenames stable`. Lean chooses random temporary certificate filenames. When verification fails, those names can appear in later agents’ prompts. Stable mode replaces the random characters with zeros in prompt text only. The certificates and Lean checks are unchanged. Ordinary Qwen runs use `lean_filenames = "raw"` by default.

Check `summary.json` for cache hits, phase timings and SHA-256 hashes of the generation prompt IDs, decision log and final personal B matrices. The prompt hash covers each unpadded sequence in order, prefixed by its length, as little-endian 32-bit integers. A warning identifies pairs with different hashes. Treat them as different trajectories. The model-backed `test_reference_cache_preserves_grpo_step` checks individual scores, gradients, loss and updated weights on both Qwen sizes with nonzero personal and shared adapters.

The Qwen timeline reports cumulative wall seconds in `phase_seconds`. The final report and benchmark summary include the totals.

| Field | Work included |
| --- | --- |
| `generation` | Building prompts, tokenization, sampling and decoding |
| `verification` | Parsing, world actions, Lean and physics checks, and action logging |
| `reference_scoring` | Reference scores with personal adapters disabled |
| `old_scoring` | Old-policy scores, whether eager or selected |
| `training` | Personal training including current-policy scoring, gradients, AdamW and decision logging |
| `mentorship` | Meetings including community exchange, crossover and any shared adapter training |

These intervals exclude startup, checkpoint writes, reporting and shutdown. The two scoring times are subtracted from the enclosing generation or training interval. End-to-end seconds and peak process memory come from macOS `/usr/bin/time -l`.

### Paired cache results

The [12 recorded runs](../evidence/performance/score-cache.json) used Qwen3.5-4B on a 64 GiB M3 Max. Each run used the [benchmark profile](../profiles/benchmark.toml) with 32 agents, three rounds, eight agents per wave and seeds 101 or 202. We ran one process at a time at reduced priority (`nice -n 12`). The initial quiet-start check timed out before any timed trial, so these runs omit `--quiet-start`. The record includes five-second CPU idle samples. The mean idle fraction per run varied from 26% to 50%.

Each row sums both seeds, giving 192 decisions per setting. Scoring combines reference and old-policy time. The last two columns include the whole process.

| Mode | Cache hits / eligible | Scoring, cache off (s) | Scoring, cache on (s) | Total, cache off (s) | Total, cache on (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Principia | 12 / 12 | 23.92 | 12.35 | 511.95 | 565.32 |
| Archipelago | 63 / 63 | 149.17 | 77.73 | 725.57 | 670.72 |
| Guilds | 65 / 65 | 147.69 | 77.72 | 731.18 | 780.69 |
| **All modes** | **140 / 140** | **320.78** | **167.80** | **1,968.70** | **2,016.73** |

All six pairs matched on generation prompt IDs, decision logs, reported per-round losses and final personal B weights. All 1,152 decisions parsed. No live run registered a discovery or changed the shared adapter. The nonzero shared adapter checks use scripted inputs.

Old-policy scoring fell from 161.11 to 8.20 seconds. Combined scoring fell 47.7% across the six pairs and improved in each pair. Cached runs took 2.4% longer overall. Generation and verification together took 169.71 seconds longer with caching, outweighing the 152.98 seconds saved in scoring. Peak process footprints reached 6.912 GB with caching off and 6.913 GB with it on. The varying load and two seeds leave the end-to-end effect uncertain, so caching stays opt-in.

### Earlier measurements and hardware profiles

We compared selected scoring and the 512 MiB free-buffer limit together in [two matched pairs](../evidence/performance/matched-16.json) on the 64 GiB M3 Max. Each trial ran Qwen3.5-4B with 16 agents, one round, seed 101, waves and batches of eight, and a 256-token limit. The original runner went first in pair one and second in pair two.

| Runner | Old scores | Wall time (pair 1, pair 2) | Peak process GB (pair 1, pair 2) |
| --- | ---: | ---: | ---: |
| Original with the default MLX cache | 16 | 44.15 s, 32.81 s | 13.91, 13.91 |
| Selected scoring with a 512 MiB cache | 4 | 34.48 s, 26.83 s | 6.60, 6.61 |

Mean peak footprint fell 52.5% and mean elapsed time fell 20.3%. All four runs had identical [decision logs](../evidence/performance/decisions-16.jsonl), selected scores, loss, gradient hashes and final personal B weight hashes. In the records, `selected` holds zero-based player indices, `old` holds the scores by player and `gradients`, `B` and `decisions` hold SHA-256 digests. These results cover one short workload. They do not isolate the effect of either change or guarantee a speedup on longer runs.

Start from [laptop.toml](../profiles/laptop.toml) for 32 agents or [large.toml](../profiles/large.toml) for an experimental 128-agent run. Both use the same 4B checkpoint. The larger profile schedules 512 decisions. Preview the resolved settings with `--dry-run` before committing to a long run.

We tested the laptop profile on an M3 Max with 64 GiB. The [64-agent run](../evidence/performance/field-64.json) below peaked at 6.93 GB of process memory over two rounds and computed six old scores for 128 decisions. A historical run peaked at 21.58 GB. The replies differed starting at decision 17, so these runs cannot establish a speedup. Automatic sizing adjusts generation width only, so it cannot guarantee a fit on a smaller Mac.

```bash
.venv/bin/python swarm.py --config profiles/laptop.toml --dry-run
.venv/bin/python swarm.py --config profiles/laptop.toml --agents 64
.venv/bin/python swarm.py --config profiles/large.toml --model qwen3.5-9b --batch 4 --dry-run
```

Use a flat TOML file. Set `protocol` to `paper`, `queue`, `syntax`, `neutral` or `guided`. Command-line overrides take priority. Set `model`, `arm`, `agents`, `wave`, `rounds`, `tokens`, `seed`, `temperature`, `kl_beta`, `lr_personal` and `lr_trunk` to define the experiment. Use `batch`, `backend`, `omlx_port`, `scoring`, `score_cache`, `lean_filenames`, `mlx_cache_mib` and `threads` for the local runtime. The thread count applies to PyTorch CPU work. Pass `--out` on the command line. The output directory records the resolved settings in `config.json`.

- **Population** counts distinct agents. Every agent acts once per round. Both launchers allow 4–256 agents with waves of 1–16. Gemma generates at most four responses per batch. A wave must divide the population evenly. The upper bounds are configuration limits. Available memory and run time depend on the workload.
- **Wave size** controls when agents see each other’s results. All prompts in a wave use one snapshot. The world applies the responses in player order after generation finishes. A wider wave gives agents fewer opportunities to react.
- **Batch size** controls direct MLX generation inside a wave. Each row uses its own personal adapter in trainable arms. For example, `wave = 8` and `batch = 3` run batches of 3, 3 and 2. If memory is tight, lower the batch first. Different batch sizes change sampling and floating-point behavior even with the same seed. oMLX receives individual requests and manages its own batching. Gemma uses batches of at most four regardless of the MLX setting. With 16 agents per wave, it generates four batches from one snapshot before applying any decisions.
- **Learning** uses the released trainer. At most 12 qualifying decisions receive a personal gradient update per round in Principia. Each independent community applies that cap locally. Shared updates use accepted breakthroughs. Simulator 2 also requires the interaction test.

With `batch = "auto"`, the launcher reads Metal’s recommended working set once. For 4B it starts at 1 and selects 4, 8 or 16 at 22, 40 or 72 GiB respectively, capped at the wave size. For 9B it uses 60% of the same budget to leave more headroom. This heuristic cannot see what other apps will allocate. It never changes the model, population, wave, token limit or rounds. Run one campaign at a time. Use a fixed numeric batch for timing comparisons.

## Scientific communities

`mode` determines who shares scientific results. The separate `arm` setting controls whether agents learn from them. With the default `principia` mode all players use the same registry, instruments, observations, reward comparison group and mentor pool. This is the original organizational baseline. A Qwen run still differs from the paper's Gemma experiment.

Use the same [benchmark profile](../profiles/benchmark.toml) to change one setting at a time.

```bash
.venv/bin/python swarm.py --config profiles/benchmark.toml --mode principia
.venv/bin/python swarm.py --config profiles/benchmark.toml --mode archipelago --communities 8
.venv/bin/python swarm.py --config profiles/benchmark.toml --mode guilds --communities 8
```

In `archipelago`, all agents begin as generalists. In `guilds`, each community also gets a strategy in its prompt. This is guidance. All agents can choose any valid action. Both use the same Lean and simulator checks. The following settings can be added to a copy of the benchmark profile. Omit `guilds` when using another mode.

```toml
mode = "guilds"
communities = 8
exchange_every = 2
guilds = ["conservative", "conservative", "parameters", "parameters", "equations", "equations", "repair", "free"]
```

The list above is the eight-group default. The strategies favor small changes, unexplored physical parameters, alternative equations and proof repair. The `free` group gets the guided prompt without a guild strategy. To override the list from the command line, pass `--guilds` followed by the names separated by commas. Choose equal groups of at least two agents. Without an explicit count the launcher picks the largest valid divisor up to eight. Use at least four agents per group for disjoint mentor and apprentice pools. With two agents the released pairing rule compares each agent with itself, so no mentorship occurs.

Agents join groups in round-robin order. With eight groups, players 1, 9, 17 and 25 share a laboratory. Each group has a local registry, frontier, instruments, public board, proof queue, royalties and simulator history. Notebooks and personal weights belong to individual agents. The groups share one resident model, so generation can batch across groups. Personal training compares rewards within each group. Per-group selection can change the total number of gradient updates at a fixed decision budget.

At the end of every `exchange_every` rounds, each group imports missing Lean-verified seeds and accepted compositions with passing physics results. Imports unlock the corresponding frontier. They carry no new reward, discovery count or training example. If groups independently found the same composition, each keeps its own record. Version 2 skips compositions with the same challenge and solver inputs even when IDs differ. Seeds keep their original PRINCIPIA signatures. Imported records start with zero local citations and child counts. Failed experiments, instruments and notebooks stay local. Mentorship runs within each group at the meeting. In `dual`, the original shared adapter is updated once from eligible examples across the population. Schedule at least one further round after a meeting to see its effects. No extra meeting is inserted at shutdown.

Run `.venv/bin/python benchmark.py --seeds 101 202 --quiet-start` for six separate processes with reversed mode order on the second seed. `--quiet-start` waits for four consecutive five-second readings with at least 55% CPU idle and one-minute load below the logical core count before each trial. It stops after ten minutes without a quiet window. Waiting time is excluded. The default profile fixes Qwen3.5-4B, 32 agents, eight per wave and batch, three rounds, 256 completion tokens and the dual arm. Choose a different common TOML file with `--config`. Leave mode-specific fields and the seeds to the benchmark CLI.

The benchmark checks all three configurations before running the first model. Its output folder contains `summary.json`, one log per process and one complete run directory per seed and mode.

- **Cost.** Time includes process startup, model loading, generation, verification, training and shutdown. Peak process footprint comes from macOS `/usr/bin/time -l` in decimal GB. It excludes any separate oMLX server.
- **Learning.** `agents_updated` counts distinct agents who received an optimizer step. `crossovers` counts mentorship events. The original Gemma runner omits some counters, shown as `null` in the summary.
- **Exploration.** `distinct_replies` counts distinct saved completion strings. `simulations` counts all attempts that reached physics. `distinct_physics_outcomes` groups them by challenge, simulated metric and field diagnostics at the simulator’s recorded precision. Different predictions can refer to the same physical outcome.
- **Verification.** `accepted` counts successful registrations in their original labs. `novel` counts distinct accepted compositions meeting the simulator’s novelty criterion. Version 2 identifies a design by its challenge and the mechanisms and operating parameters that its solver reads. Changing the wording, adding an unused mechanism or varying an unused parameter cannot earn another discovery. The older archives used PRINCIPIA’s composition signature.
- **Sharing.** The `exchanges` field in each final report records the IDs imported per group. The final report includes one record per verified signature across the labs, even when the last round falls between meetings. The first group in schedule order with that signature supplies the record.

Replay one or more runs by passing their directories to `.venv/bin/python evidence/check_evidence.py`. Replay verifies recorded actions, rewards, group assignments, simulator outputs and exchanges. It does not regenerate text or recompute training.

### Six runs on one Mac

We ran the [benchmark profile](../profiles/benchmark.toml) on the 64 GiB M3 Max with direct MLX and Qwen3.5-4B. Each run gave 32 agents three turns each. The community modes used eight groups of four, with one exchange after round two. Seed 101 ran in table order and seed 202 in reverse. Each process started after a quiet window. Other work on the Mac could still affect timings.

| Mode | Seconds per run (101, 202) | Highest peak GB | Agents updated (101, 202) | Old scores / 192 | Simulations | Distinct physics outcomes | Accepted |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Principia | 169.41, 184.51 | 6.897 | 6, 6 | 12 | 1 | 1 | 0 |
| Archipelago | 278.13, 237.07 | 6.935 | 26, 25 | 71 | 5 | 2 | 0 |
| Guilds | 281.75, 285.44 | 6.890 | 21, 23 | 64 | 10 | 6 | 0 |

Counts in the last four columns pool both seeds. We deduplicated physical outcomes across the two runs of each mode. All 576 replies parsed. The shared adapter stayed at zero in every run.

Principia finished fastest on both seeds. More agents received personal updates in Archipelago and Guilds because each group selected its own learners. Across the six runs, only 147 of 576 decisions needed old-policy scores. Equal decision budgets still produced different amounts of training, generation and verification work.

Guilds reached the simulator most often. Its stiffest beam reached [2,165 kN·m²](../evidence/communities/101-guilds/decisions.jsonl#L55), below the 2,400 target. Another agent [predicted its beam within 5.2%](../evidence/communities/202-guilds/decisions.jsonl#L84), but that beam reached just 1,391 kN·m². These short trials show differences in exploration. Two seeds and zero accepted proposals leave the effect on discovery rates open.

The [per-run summary](../evidence/communities/summary.json) links each measurement to its seed and mode. Each [run directory](../evidence/communities/) includes the recorded decisions, reports and a `measurements.txt` excerpt with the pre-run CPU samples, elapsed seconds and peak bytes. After `./setup.sh replay`, check all six runs without downloading the weights.

```bash
.venv/bin/python evidence/check_evidence.py evidence/communities/*-*/
```

## Reading a live run

A **round** gives each agent one decision. A **wave** is the group acting on one snapshot of their respective worlds. With eight agents in waves of two, one round takes four ticks. The agents update personal adapters after each round in the trainable modes. At meetings, every two rounds by default, the runner can pair mentors with apprentices and, in `dual`, consolidate eligible solutions into the shared adapter, called the **trunk**.

| `--arm` | Personal learning | Shared trunk learning |
| --- | --- | --- |
| `dual` (default) | Yes | Only with verified examples |
| `personal` | Yes | No |
| `frozen` | No | No |

The shared registry of explicit results is distinct from the shared neural weights. A registry entry alone is not evidence that the trunk learned anything.

`swarm.py` defaults to Gemma, 4 agents, waves of 2, 2 rounds, a 256-token completion limit and seed 101. Direct Qwen generation defaults to a batch of one without a profile. See `.venv/bin/python swarm.py --help`. The token limit can range from 64 to 512.

The default directory is `results/<timestamp>-<arm>/` for Gemma and `results/<timestamp>-<model>-<arm>/` for Qwen. `--out results/my-run` accepts a **new** directory only. Ctrl-C stops a run. The `.pt` file contains sampled telemetry and cannot resume training.

- `config.json` holds the run settings. `decisions.jsonl` contains every action logged at collection-round boundaries. The upstream `llm_generations_*.jsonl` is only a sample.
- `live_status_*.json` updates each training round. Check `status: completed` in `final_*.json` before interpreting the final state.
- `final_summary.verification` separates Lean checks and passes for seeds, proposals and repairs. Under paper rules a repeated seed runs through Lean again and returns `already_known_or_failed`. Simulator 2 returns `seed_already_known` without another check. Use the proposal and repair counts to measure how often compositions reach physics. `pde` holds each simulation result. Archives without a version include repeat seed checks in their Lean totals and check only the integer surrogate and interfaces.
- Look for `final_summary.novel_u_perp_discoveries`, `accepted_registry`, and `timeline[].convocation.trunk_rank` at the two-round meetings. The final shared weight norm is `final_lora_phylogeny.trunk_frob`. Do not infer a shared learning benefit from a run in which the trunk stayed at zero.

## What happened on one Mac with Gemma

M3 Max, 64 GiB unified memory, macOS 27.2.1, Python 3.12.16. All four autonomous runs used seed 101, waves of two and four rounds. Times below include model initialization inside the launcher, not environment setup.

| Run | Decisions | Launcher time | Lean passes / checks | Simulations | New verified discoveries |
| --- | ---: | ---: | ---: | ---: | ---: |
| [8 agents, dual, original simulator](../evidence/eight-paper/final_1_dual_lora_lean.json) | 32 | 362.9 s | 12 / 29 | 4 | 0 |
| [8 agents, dual, earlier pilot](../evidence/eight/final_1_dual_lora_lean.json) | 32 | 327.4 s | 12 / 29 | 4 | 0 |
| [4 agents, dual, earlier pilot](../evidence/dual/final_1_dual_lora_lean.json) | 16 | 111.9 s | 8 / 13 | 0 | 0 |
| [4 agents, frozen, earlier pilot](../evidence/frozen/final_3_frozen_rag.json) | 16 | 52.5 s | 8 / 13 | 0 | 0 |

The [archived pilot](../evidence/eight-paper/config.json) took 366.84 seconds for the whole process. macOS reported a 20.59 GB peak process footprint. This is **not** a minimum unified memory requirement. Other applications were running and the system was using swap. The final JSON’s `elapsed_sec` measures the runner loop, excluding initialization.

All [32 decisions](../evidence/eight-paper/decisions.jsonl) parsed. Eight of the 12 Lean passes were seed checks. Four proposals reached the simulator, representing two distinct beam designs. Two evaluations cleared the rigidity threshold. Lyra’s equation came closest: 1,477.75 versus 3,287.3625 kN·m², a relative error of 55.05% against the [22% limit](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L161). The acceptance rule uses the [80-sweep benchmark](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L114), not the fully converged value of 4,088.6 kN·m² reported in Figure 17f.

Mentorship ran twice. Personal weights changed, but the trunk stayed at rank zero.

The three earlier pilots used the release’s KL coefficient of 0.03, its [hard-coded six reference directions](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L361) and a 256-token limit. The older configs do not record `k_ref`. Five of 32 completions differed between the two eight-agent runs, but their world outcomes matched and both produced 2,842 tokens. Neither reached its completion cap. These are not independent trials. The two four-agent runs registered four seeds each and crafted two instruments; all Lean passes were seed checks.

### What the checks establish

**Replay.** The [archive](../evidence/) preserves the original decision lines and copies of the config, final report and last live status with machine-specific model paths converted to relative paths. [The checker](../evidence/check_evidence.py) applies the actions in order and compares status, reward, simulator output and key final counts. It does not rerun generation, training or timing. By default, four `PASS` lines cover the 96 actions in the Gemma pilots.

**Tests.** After `./setup.sh replay`, run the local checks and pinned upstream suite together:

```bash
.venv/bin/python -m pytest -q test_*.py reference/Principia/tests/test_principia_suite.py
```

After full setup, include the Gemma controls for Principia and Archipelago.

```bash
RUN_GEMMA_FIXTURE=1 .venv/bin/python -m pytest -q -s test_*.py reference/Principia/tests/test_principia_suite.py
```

The [controls](../test_local.py) substitute four known actions from the upstream `test_04` scenario for generation. In Archipelago, the second lab attempts proof repairs while the first lab runs those actions. Gemma still computes token probabilities and gradients. Lean and the simulator accept the known Zone II solution and the shared trunk reached rank 4 in testing. This checks that shared learning can occur. It is **not an autonomous discovery**. The pinned Transformers version can warn about the runner’s deprecated gradient checkpointing API.

**Cached alloy refit.** The [refit launcher](../refit.py) runs the official evaluator on 208 cached training cells and 280 held-out defect and strain cells. It writes `results/refit.json` and exits nonzero if either comparison fails. [All saved metrics](../evidence/refit.json) matched the release at its reported precision. The refit for Table S8’s 128-agent/48-round run retained three law terms and gave R² 0.7513 and stress MAE 1.8227 GPa. The 256-agent/32-round refit retained four terms and gave 0.7419 and 1.5371 GPa. These are not fresh atomistic simulations, live Qwen3 swarms or the 0.98 GPa result selected by cross-validation during live training.

## How the Gemma pilot differs from the paper

The §2.7 / Table 4 full-length configuration used 256 agents, 16 per tick, 32 rounds and 512 completion tokens on an NVIDIA GB10. Our 8 × 4 pilot used 32 of those 8,192 decisions per full-length arm. No local run establishes the paper’s reported 4.61× verification gain.

- The [launcher](../swarm.py) retains 42 language layers, 258 wrapped projections, rank-8 personal adapters and a shared rank cap of 24. It checks that every projection gets 16 reference directions. The KL coefficient is 0.02, temperature 0.75, top-p 0.92, and the personal and shared learning rates are 0.0003 and 0.0004. Pass `--tokens 512` for the paper’s output cap.
- One frozen BF16 backbone runs on Metal. We remove the vision and audio towers, keep the per-layer token lookup on CPU, and reseed sampling after adapter initialization. The small Mac pilot stored personal LoRA B weights and their AdamW moments in FP32 on Metal. The 256-agent Gemma profile uses BF16 like the released CUDA path. Numerical trajectories can differ.
- The released live prompt and candidate builder use crossover only. The paper also describes addition and substitution. Strict authoring is enabled. Local proof repairs are limited to `decide` or `omega` in the behavioral slot. The pilot and simulator 2 reject helper code, custom names, malformed parameters and challenge IDs with trailing explanations. The current paper protocol allows safe map names and reads the first word of the challenge ID, as in the release.

The experimental [128-agent Gemma profile](../profiles/gemma-128.toml) keeps 32 rounds and 512 output tokens. Four agents act per tick, so each run covers 1,024 ticks and 4,096 decisions. The paper used 16 agents per tick and twice as many decisions per arm. Here agents see fresh results after every four decisions. The 12-update limit covers up to 9.4% of the population per round, compared with 4.7% in the paper. Keep the single shared world for all three arms.

On Metal, the 128 personal adapters alone occupy about 6.46 GiB across the 258 projections. A trainable arm adds about 73.5 MiB per agent with live AdamW moments, up to another 9.19 GiB. Crossover clears the apprentice’s moments. These estimates exclude the model, temporary buffers and activations. Monitor memory during training and meetings even if generation fits.

```bash
.venv/bin/python swarm.py --config profiles/gemma-128.toml --arm dual --seed 101 --round-checkpoints --out results/first --dry-run
```

Remove `--dry-run` to start one trial. The full comparison rotates `dual`, `personal` and `frozen` across seeds 101, 202 and 303, running one process at a time. Budget several days for the 36,864 decisions on a laptop. Retain and report every attempt, and investigate failures after any accepted discovery before retrying.

Report each seed separately, including Lean passes and checks, accepted discoveries, and the first round with nonzero shared weights. Matching seeds do not guarantee matching trajectories. Both learning arms train only personal adapters until the dual arm consolidates a verified discovery at a meeting. If the shared weights stay zero throughout, any difference between `dual` and `personal` cannot be attributed to shared learning.

### Restarting single-world Gemma

Gemma releases unused Metal buffers after each generation batch, before each scoring microbatch, after training and after meetings. At a generation batch, training or meeting boundary, it tries a second cleanup if driver allocation still exceeds active tensor memory by more than 1 GiB. The difference can include memory that the allocator cannot free. The launcher logs Metal driver allocation before and after cleanup. Those samples exclude transient peaks. Keep the default MPS memory guard enabled.

With `--round-checkpoints`, the launcher atomically replaces `round-state.pt` after each nonfinal round, following training and any scheduled meeting. Allow space for two copies during replacement, roughly 35 GiB free for a single 128-agent run with all optimizer slots active. The small `lora_ckpt_*.pt` files contain samples and cannot restart a run.

After confirming the prior process has stopped, use a **new output directory** and the same model, code and settings. Only load your own trusted checkpoints. The file includes prior Lean results and diagnostics so world replay can restore the text the agents saw.

```bash
.venv/bin/python swarm.py --config profiles/gemma-128.toml --arm dual --seed 101 \
  --resume-from results/first/round-state.pt --out results/continued
```

The launcher checks the saved settings and replays completed decisions against their recorded outcomes, rewards and world summaries. It restores personal and shared weights, AdamW state, reference directions, accepted examples and PyTorch random states. It copies the recorded history, starts the next round and continues checkpointing. Any partial round runs again. Future sampling can still differ on Metal. Run the independent [evidence checker](../evidence/check_evidence.py) on the completed directory to recheck Lean and physics.

For a resumed trial, `resumed_from_tick` marks the last restored tick. Phase timers and process measurements cover the new session. The timeline retains prior elapsed time and excludes downtime. A `recovery.kind` of `reconstructed` identifies a special case where the original run lacked full checkpoints. The earlier decisions and timeline are original observations, and the learning state was recomputed with regenerated Lean diagnostic filenames. The reconstructed shared adapter can differ materially even when the actions replay exactly. Report that continuation separately and exclude it from pooled comparisons with uninterrupted trials.

## Pinned sources

- Markus J. Buehler, [*By Their Own Making* (v4)](https://pdfs.assets.alphaxiv.org/2611.shared-representations-scientific-discoveryv4.pdf), §§2.6–2.7, methods §§4.6–4.7 and code availability on p. 31.
- [PRINCIPIA, ab1cecc](https://github.com/lamm-mit/Principia/tree/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db) and its [real Gemma runner](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py), [Gemma weights, 4ecc2ba](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) and [Lean 4.36.0](https://github.com/leanprover/lean4/releases/tag/v4.36.0).
- [ByTheirOwnMaking, 3e4a019](https://github.com/lamm-mit/ByTheirOwnMaking/tree/3e4a019605c20de6060e20513fbe2cbe9c099dc0), its [static evaluator](https://github.com/lamm-mit/ByTheirOwnMaking/blob/3e4a019605c20de6060e20513fbe2cbe9c099dc0/scripts/reproduce_static_refit_840.py) and [reference metrics](https://github.com/lamm-mit/ByTheirOwnMaking/blob/3e4a019605c20de6060e20513fbe2cbe9c099dc0/results/static_refit_840_metrics.json).
