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

All setup modes require a native arm64 terminal on an Apple Silicon Mac. You need `uv`, `curl`, `shasum`, `tar` and `zstd`. The refit skips Lean and model weights, but uses the same Python dependency lock. We tested on macOS, not Linux or Windows.

`setup.sh` uses `uv` to create a local Python 3.12 environment and sync [pinned packages](../requirements.lock). It fetches [selected files](../reference.sha256) from two pinned releases into `reference/`. The paper is linked below and is not needed for setup. Replay adds Lean 4.36.0 under `.local/lean/` and builds the PRINCIPIA kernel. The default live setup also fetches the [Gemma files](../gemma.sha256) into `.local/gemma/`. The scripts use the workspace Lean binaries even if you have another version installed globally.

Rerun setup to resume partial downloads if the server supports it. A partial file that fails its SHA-256 check is discarded; rerun setup to start it over. If an existing file fails verification, inspect it and move it aside before trying again. The refit checks four input digests before loading NumPy objects or evaluating saved Python laws. Do not substitute untrusted code or data.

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

The [Qwen adapter](../qwen_mlx.py) trains seven projections in the final full-attention decoder block (Q, K, V, output and three MLP projections). The earlier 31 blocks stay frozen, so gradients need not cross Qwen’s recurrent layers. MLX computes completion log probabilities and their gradients. The pinned PRINCIPIA code handles GRPO, AdamW, mentorship and shared SVD updates using CPU tensors. This is why the PyTorch `device` field reads `cpu`. The model still runs on Metal. The runner disables thinking in Qwen’s chat template.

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

## Sizing a swarm

Direct MLX uses `mlx_cache_mib = 512` for its process-wide cache of free GPU buffers. This leaves the model, active tensors and live attention state intact. The limit does not cap total memory. Use `--mlx-cache-mib -1` in a fresh process to leave MLX at its library default, or 0 to disable this cache. The setting does not control a separate oMLX server.

Qwen defaults to `scoring = "selected"`. The original GRPO trainer ranks decisions after royalties settle. Only when it reads an eligible decision’s old-policy score does the runner evaluate that response under the unchanged personal weights, before the optimizer step. It retains a separate forward pass with the original prompt and completion text. To compare against scoring every response at generation time, use `--scoring eager`. The cumulative count is `old_policy_scores` in the timeline and final report. Frozen runs need no old-policy scores.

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

Use a flat TOML file. Command-line overrides take priority. Set `model`, `arm`, `agents`, `wave`, `rounds`, `tokens`, `seed`, `temperature`, `kl_beta`, `lr_personal` and `lr_trunk` to define the experiment. Use `batch`, `backend`, `omlx_port`, `scoring`, `score_cache`, `lean_filenames`, `mlx_cache_mib` and `threads` for the local runtime. The thread count applies to PyTorch CPU work. Pass `--out` on the command line. The output directory records the resolved settings in `config.json`.

- **Population** counts distinct agents. Every agent acts once per round. Qwen allows 4–256 agents with waves of 1–16. Gemma retains its 4–32 agents and waves of 1–4. A wave must divide the population evenly. The upper bounds are configuration limits. Larger runs can take hours.
- **Wave size** controls when agents see each other’s results. All prompts in a wave use one snapshot. The world applies the responses in player order after generation finishes. A wider wave gives agents fewer opportunities to react.
- **Batch size** controls direct MLX generation inside a wave. Each row uses its own personal adapter in trainable arms. For example, `wave = 8` and `batch = 3` run batches of 3, 3 and 2. If memory is tight, lower the batch first. Different batch sizes change sampling and floating-point behavior even with the same seed. oMLX receives individual requests and manages its own batching. Gemma uses its original wave batching.
- **Learning** uses the released trainer. At most 12 qualifying decisions receive a personal gradient update per round in Principia. Each independent community applies that cap locally. The shared update requires an accepted proposal.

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

The list above is the eight-group default. The strategies favor small changes, unexplored physical parameters, alternative equations and proof repair. The `free` group gets the original prompt. To override the list from the command line, pass `--guilds` followed by the names separated by commas. Choose equal groups of at least two agents. Without an explicit count the launcher picks the largest valid divisor up to eight. Use at least four agents per group for disjoint mentor and apprentice pools. With two agents the released pairing rule compares each agent with itself, so no mentorship occurs.

Agents join groups in round-robin order. With eight groups, players 1, 9, 17 and 25 share a laboratory. Each group has a local registry, frontier, instruments, public board, proof queue, royalties and simulator history. Notebooks and personal weights belong to individual agents. The groups share one resident model, so generation can batch across groups. Personal training compares rewards within each group. Per-group selection can change the total number of gradient updates at a fixed decision budget.

At the end of every `exchange_every` rounds, each group imports missing Lean-verified seeds and accepted compositions with passing physics results. Imports unlock the corresponding frontier. They carry no new reward, discovery count or training example. If groups independently found the same composition, each keeps its own record. Exchange skips matches by PRINCIPIA signature even when IDs differ. Imported records start with zero local citations and child counts. Failed experiments, instruments and notebooks stay local. Mentorship runs within each group at the meeting. In `dual`, the original shared adapter is updated once from eligible examples across the population. Schedule at least one further round after a meeting to see its effects. No extra meeting is inserted at shutdown.

Run `.venv/bin/python benchmark.py --seeds 101 202 --quiet-start` for six separate processes with reversed mode order on the second seed. `--quiet-start` waits for four consecutive five-second readings with at least 55% CPU idle and one-minute load below the logical core count before each trial. It stops after ten minutes without a quiet window. Waiting time is excluded. The default profile fixes Qwen3.5-4B, 32 agents, eight per wave and batch, three rounds, 256 completion tokens and the dual arm. Choose a different common TOML file with `--config`. Leave mode-specific fields and the seeds to the benchmark CLI.

The benchmark checks all three configurations before running the first model. Its output folder contains `summary.json`, one log per process and one complete run directory per seed and mode.

- **Cost.** Time includes process startup, model loading, generation, verification, training and shutdown. Peak process footprint comes from macOS `/usr/bin/time -l` in decimal GB. It excludes any separate oMLX server.
- **Learning.** `agents_updated` counts distinct agents who received an optimizer step. `crossovers` counts mentorship events. The original Gemma runner omits some counters, shown as `null` in the summary.
- **Exploration.** `distinct_replies` counts distinct saved completion strings. `simulations` counts all attempts that reached physics. `distinct_physics_outcomes` groups them by challenge, simulated metric and field diagnostics at the simulator’s recorded precision. Different predictions can refer to the same physical outcome.
- **Verification.** `accepted` counts successful registrations in their original labs. `novel` counts distinct accepted compositions meeting the simulator’s novelty criterion, using PRINCIPIA’s composition signature. This criterion applies within the benchmark.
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
- `final_summary.total_lean_passes` includes seed checks, including repeats. A Lean pass checks interfaces and an integer surrogate, **not** the accuracy of the real-valued equation. `pde` in the decision log contains the simulator result when one ran.
- Look for `final_summary.novel_u_perp_discoveries`, `accepted_registry`, and `timeline[].convocation.trunk_rank` at the two-round meetings. The final shared weight norm is `final_lora_phylogeny.trunk_frob`. Do not infer a shared learning benefit from a run in which the trunk stayed at zero.

## What happened on one Mac with Gemma

M3 Max, 64 GiB unified memory, macOS 27.2.1, Python 3.12.16. All four autonomous runs used seed 101, waves of two and four rounds. Times below include model initialization inside the launcher, not environment setup.

| Run | Decisions | Launcher time | Lean passes / checks | Simulations | New verified discoveries |
| --- | ---: | ---: | ---: | ---: | ---: |
| [8 agents, dual, current settings](../evidence/eight-paper/final_1_dual_lora_lean.json) | 32 | 362.9 s | 12 / 29 | 4 | 0 |
| [8 agents, dual, earlier pilot](../evidence/eight/final_1_dual_lora_lean.json) | 32 | 327.4 s | 12 / 29 | 4 | 0 |
| [4 agents, dual, earlier pilot](../evidence/dual/final_1_dual_lora_lean.json) | 16 | 111.9 s | 8 / 13 | 0 | 0 |
| [4 agents, frozen, earlier pilot](../evidence/frozen/final_3_frozen_rag.json) | 16 | 52.5 s | 8 / 13 | 0 | 0 |

The [current run](../evidence/eight-paper/config.json) took 366.84 seconds for the whole process. macOS reported a 20.59 GB peak process footprint. This is **not** a minimum unified memory requirement. Other applications were running and the system was using swap. The final JSON’s `elapsed_sec` measures the runner loop, excluding initialization.

All [32 decisions](../evidence/eight-paper/decisions.jsonl) parsed. Eight of the 12 Lean passes were seed checks. Four proposals reached the simulator, representing two distinct beam designs. Two evaluations cleared the rigidity threshold. Lyra’s equation came closest: 1,477.75 versus 3,287.3625 kN·m², a relative error of 55.05% against the [22% limit](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L161). The acceptance rule uses the [80-sweep benchmark](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L114), not the fully converged value of 4,088.6 kN·m² reported in Figure 17f.

Mentorship ran twice. Personal weights changed, but the trunk stayed at rank zero.

The three earlier pilots used the release’s KL coefficient of 0.03, its [hard-coded six reference directions](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L361) and a 256-token limit. The older configs do not record `k_ref`. Five of 32 completions differed between the two eight-agent runs, but their world outcomes matched and both produced 2,842 tokens. Neither reached its completion cap. These are not independent trials. The two four-agent runs registered four seeds each and crafted two instruments; all Lean passes were seed checks.

### What the checks establish

**Replay.** The [archive](../evidence/) preserves the original decision lines and copies of the config, final report and last live status with machine-specific model paths converted to relative paths. [The checker](../evidence/check_evidence.py) applies the actions in order and compares status, reward, simulator output and key final counts. It does not rerun generation, training or timing. By default, four `PASS` lines cover the 96 actions in the Gemma pilots.

**Tests.** After `./setup.sh replay`, run the local checks and pinned upstream suite together:

```bash
.venv/bin/python -m pytest -q test_local.py test_modes.py reference/Principia/tests/test_principia_suite.py
```

After full setup, include the Gemma controls for Principia and Archipelago.

```bash
RUN_GEMMA_FIXTURE=1 .venv/bin/python -m pytest -q -s test_local.py test_modes.py reference/Principia/tests/test_principia_suite.py
```

The [controls](../test_local.py) substitute four known actions from the upstream `test_04` scenario for generation. In Archipelago, the second lab attempts proof repairs while the first lab runs those actions. Gemma still computes token probabilities and gradients. Lean and the simulator accept the known Zone II solution and the shared trunk reached rank 4 in testing. This checks that shared learning can occur. It is **not an autonomous discovery**. The pinned Transformers version can warn about the runner’s deprecated gradient checkpointing API.

**Cached alloy refit.** The [refit launcher](../refit.py) runs the official evaluator on 208 cached training cells and 280 held-out defect and strain cells. It writes `results/refit.json` and exits nonzero if either comparison fails. [All saved metrics](../evidence/refit.json) matched the release at its reported precision. The refit for Table S8’s 128-agent/48-round run retained three law terms and gave R² 0.7513 and stress MAE 1.8227 GPa. The 256-agent/32-round refit retained four terms and gave 0.7419 and 1.5371 GPa. These are not fresh atomistic simulations, live Qwen3 swarms or the 0.98 GPa result selected by cross-validation during live training.

## How the Gemma pilot differs from the paper

The §2.7 / Table 4 full-length configuration used 256 agents, 16 per tick, 32 rounds and 512 completion tokens on an NVIDIA GB10. Our 8 × 4 pilot used 32 of those 8,192 decisions per full-length arm. No local run establishes the paper’s reported 4.61× verification gain.

- The [launcher](../swarm.py) retains 42 language layers, 258 wrapped projections, rank-8 personal adapters and a shared rank cap of 24. It checks that every projection gets 16 reference directions. The KL coefficient is 0.02, temperature 0.75, top-p 0.92, and the personal and shared learning rates are 0.0003 and 0.0004. Pass `--tokens 512` for the paper’s output cap.
- One frozen BF16 backbone runs on Metal. We remove the vision and audio towers, keep the per-layer token lookup on CPU, and reseed sampling after adapter initialization. The released adapter code stores personal LoRA B weights and their AdamW moments in FP32 on Metal versus BF16 on CUDA. Numerical trajectories can differ.
- The released live prompt and candidate builder use crossover only. The paper also describes addition and substitution. Strict authoring is enabled. Local proof repairs are limited to `decide` or `omega` in the behavioral slot. The launcher rejects helper code, custom names, malformed parameters and challenge IDs with trailing explanations.

For a longer comparison, try `--agents 8 --wave 2 --rounds 8 --tokens 512` with `dual`, `personal` and `frozen` sequentially, then repeat across seeds. This is a suggested experiment, not a measured result. Keep the decision budget fixed and report whether the shared path activated before comparing outcomes.

## Pinned sources

- Markus J. Buehler, [*By Their Own Making* (v4)](https://pdfs.assets.alphaxiv.org/2611.shared-representations-scientific-discoveryv4.pdf), §§2.6–2.7, methods §§4.6–4.7 and code availability on p. 31.
- [PRINCIPIA, ab1cecc](https://github.com/lamm-mit/Principia/tree/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db) and its [real Gemma runner](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py), [Gemma weights, 4ecc2ba](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) and [Lean 4.36.0](https://github.com/leanprover/lean4/releases/tag/v4.36.0).
- [ByTheirOwnMaking, 3e4a019](https://github.com/lamm-mit/ByTheirOwnMaking/tree/3e4a019605c20de6060e20513fbe2cbe9c099dc0), its [static evaluator](https://github.com/lamm-mit/ByTheirOwnMaking/blob/3e4a019605c20de6060e20513fbe2cbe9c099dc0/scripts/reproduce_static_refit_840.py) and [reference metrics](https://github.com/lamm-mit/ByTheirOwnMaking/blob/3e4a019605c20de6060e20513fbe2cbe9c099dc0/results/static_refit_840_metrics.json).
