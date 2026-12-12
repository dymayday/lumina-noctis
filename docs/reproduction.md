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

These runs change the backbone, precision and adapter coverage relative to §2.7. They are not a live port of the Qwen3 alloy experiments. Gemma remains the default for the recorded experiment. After installing both Qwen sizes, run `RUN_QWEN_FIXTURES=1 .venv/bin/python -m pytest -q -s test_local.py` for the two scripted controls. These substitute known actions for generation and check personal updates and a verified shared update.

## Sizing a swarm

Direct MLX uses `mlx_cache_mib = 512` for its process-wide cache of free GPU buffers. This leaves the model, active tensors and live attention state intact. The limit does not cap total memory. Use `--mlx-cache-mib -1` in a fresh process to leave MLX at its library default, or 0 to disable this cache. The setting does not control a separate oMLX server.

Qwen defaults to `scoring = "selected"`. The original GRPO trainer ranks decisions after royalties settle. Only when it reads an eligible decision’s old-policy score does the runner evaluate that response under the unchanged personal weights, before the optimizer step. It retains a separate forward pass with the original prompt and completion text. To compare against scoring every response at generation time, use `--scoring eager`. The cumulative count is `old_policy_scores` in the timeline and final report. Frozen runs need no old-policy scores.

Start from [laptop.toml](../profiles/laptop.toml) for 32 agents or [large.toml](../profiles/large.toml) for an experimental 128-agent run. Both use the same 4B checkpoint. The larger profile schedules 512 decisions. Preview the resolved settings with `--dry-run` before committing to a long run.

We tested the laptop profile on an M3 Max with 64 GiB. The 64-agent command below peaked at 21.58 GB of process memory over two rounds. This measurement depends on the workload. Automatic sizing adjusts generation width only, so it cannot guarantee a fit on a smaller Mac.

```bash
.venv/bin/python swarm.py --config profiles/laptop.toml --dry-run
.venv/bin/python swarm.py --config profiles/laptop.toml --agents 64
.venv/bin/python swarm.py --config profiles/large.toml --model qwen3.5-9b --batch 4 --dry-run
```

Use a flat TOML file. Command-line overrides take priority. Set `model`, `arm`, `agents`, `wave`, `rounds`, `tokens`, `seed`, `temperature`, `kl_beta`, `lr_personal` and `lr_trunk` to define the experiment. Use `batch`, `backend`, `omlx_port` and `threads` for the local runtime. The thread count applies to PyTorch CPU work. Pass `--out` on the command line. The output directory records the resolved settings in `config.json`.

- **Population** counts distinct agents. Every agent acts once per round. Qwen allows 4–256 agents with waves of 1–16. Gemma retains its 4–32 agents and waves of 1–4. A wave must divide the population evenly. The upper bounds are configuration limits. Larger runs can take hours.
- **Wave size** controls when agents see each other’s results. All prompts in a wave use one snapshot. The world applies the responses in player order after generation finishes. A wider wave gives agents fewer opportunities to react.
- **Batch size** controls direct MLX generation inside a wave. Each row uses its own personal adapter in trainable arms. For example, `wave = 8` and `batch = 3` run batches of 3, 3 and 2. If memory is tight, lower the batch first. Different batch sizes change sampling and floating-point behavior even with the same seed. oMLX receives individual requests and manages its own batching. Gemma uses its original wave batching.
- **Learning** still follows the released runner. At most 12 qualifying decisions receive a personal gradient update per round, even with 256 agents. This is separate from mentorship. The shared update requires an accepted proposal.

With `batch = "auto"`, the launcher reads Metal’s recommended working set once. For 4B it starts at 1 and selects 4, 8 or 16 at 22, 40 or 72 GiB respectively, capped at the wave size. For 9B it uses 60% of the same budget to leave more headroom. This heuristic cannot see what other apps will allocate. It never changes the model, population, wave, token limit or rounds. Run one campaign at a time. Use a fixed numeric batch for timing comparisons.

## Reading a live run

A **round** gives each agent one decision. A **wave** is the group acting on one snapshot of the world. With eight agents in waves of two, one round takes four ticks. The agents update personal adapters after each round in the trainable modes. Every two rounds, the runner can pair mentors with apprentices and, in `dual`, consolidate eligible solutions into the shared adapter, called the **trunk**.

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

**Replay.** The [archive](../evidence/) preserves the original decision lines and copies of the config, final report and last live status with the absolute model path replaced by `.local/gemma`. [The checker](../evidence/check_evidence.py) applies the actions in order and compares status, reward, simulator output and key final counts. It does not rerun generation, training or timing. Four `PASS` lines cover 96 actions, not 96 discoveries.

**Tests.** After `./setup.sh replay`, run the local checks and pinned upstream suite together:

```bash
.venv/bin/python -m pytest -q test_local.py reference/Principia/tests/test_principia_suite.py
```

After full setup, include the optional model-backed positive control:

```bash
RUN_GEMMA_FIXTURE=1 .venv/bin/python -m pytest -q -s test_local.py reference/Principia/tests/test_principia_suite.py
```

The [control](../test_local.py) substitutes four known actions from the upstream `test_04` scenario for generation. Gemma still computes token probabilities and gradients. Lean and the simulator accept the known Zone II solution and the shared trunk reached rank 4 in testing. This checks that shared learning can occur. It is **not an autonomous discovery**. The pinned Transformers version can warn about the runner’s deprecated gradient checkpointing API.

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
