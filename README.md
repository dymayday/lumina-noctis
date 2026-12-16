<h1 align="center">
  <img src="docs/images/lumina-noctis.png" width="80" height="80" alt=""><br>
  Lumina Noctis
</h1>

<p align="center"><em>Many minds. A constellation of discoveries.</em></p>

![Eight stars form a constellation above a valley lit by eight small fires and a hillside observatory.](docs/images/night-valley.png)

> We do not seek to banish the darkness all at once.<br>
> We light a thousand small fires, and let them find one another.

*Lumina Noctis* means *lights of the night*. A single light tells you where someone has been. It takes a second, some distance away, to show you the shape of the valley between them.

**What could a group of AI scientists learn together that none would find alone?**

Lumina Noctis is an independent **Apple Silicon port** of [PRINCIPIA](https://github.com/lamm-mit/Principia), one of the experiments in Markus J. Buehler’s *By Their Own Making*. You can run a small swarm on your Mac and follow a proposal from the equation an agent writes to the simulation that puts it to the test.

[Original paper](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery) · [Buehler’s post on X](https://x.com/ProfBuehlerMIT/status/2130806624248021194) · [Watch the original video (12:03)](https://x.com/ProfBuehlerMIT/status/2130806624248021194/video/1) · [Direct MP4 (1080p)](https://video.twimg.com/amplify_video/2130802673804853248/vid/avc1/1920x1080/omDc3PtwkyfsEa_n.mp4?tag=29)

## Our research principle

**We define the world. The agents decide how to explore it.** We want to know whether persistent experience lets scientists develop different skills and discover more together. A run that produces no discoveries is a valid result.

- **Give every scientist the same rules.** Show the challenge, observations, full legal ranges and action format. Agents choose their experiments, equations, settings and proof tactics. Never supply a solution, assign a search region or role, correct an answer, or tell an agent how to improve a failed design.
- **Let experience accumulate.** Keep identities, private notebooks and the shared world across rounds. Where learning is enabled, keep individual weights and allow mentorship. The released trainer adds every accepted breakthrough to the shared training data. Novelty is reported separately. Measure specialization from what agents do over time.
- **Protect the experiment.** Fix the rules, seed and budget before launch. Keep every attempt, including failures. Never intervene mid-run or restart to get a better result. Keep guided experiments, scripted tests and the original upstream baseline separate.

The [paper-rules comparison](docs/reproduction.md#paper-rules-comparison) runs **Gemma 4 E4B BF16, Qwen3.5-4B BF16 and Qwen3.5-4B 4-bit**, one at a time on MLX. Each starts a fresh world with 256 agents for 32 rounds. The next model starts only after the previous model exits and its world replay passes.

**First measure whether the swarm can reach the paper’s milestones on its own.** The [observatory](docs/reproduction.md#swarm-observatory) compares progress at the same tick against the published Dual run. Switch between **Milestones**, **Specializations** and **Knowledge network** to follow one agent across rounds and trace its sources and mentors. These views are observational. The [offline replay](docs/reproduction.md#checking-the-paper) checks what our simulator accepts when given the authors’ recorded designs. Keep these two results separate. Gemma is the paper’s model. Qwen is a local comparison.

**Future experiments**

- [Can agents learn from failed experiments without human hints?](docs/learning-from-failures.md)
- [Can rewarding smaller prediction errors help agents make discoveries?](docs/continuous-prediction-rewards.md)

## Why bring it to a Mac?

This port is for the moment you finish a paper and think, *What if I changed just one thing?*

The original experiment ran 256 agents on an NVIDIA GB10. We wanted to know whether **eight agents could still learn together**. On one Mac you can replay every decision from our pilot without downloading a model, then load Gemma and try giving the same eight agents twice as many rounds.

![One full PRINCIPIA run per experimental arm: 256 agents × 32 rounds = 8,192 decisions. Our Mac pilot: 8 agents × 4 rounds = 32 decisions.](docs/images/swarm-scale.png)

Our pilot loads **one frozen copy of Gemma**. Each agent has its own small set of trainable weights. The agents act two at a time in our pilot and can read one another’s results. Before a new formula can update the group’s shared weights, it must pass two tests: Lean checks the formal rules, and a physics simulator checks both the design and the agent’s prediction.

Our pilot used **1/256 of the paper’s per-arm decision budget**. That’s enough to follow a single idea all the way to rejection. It’s too little to establish the paper’s reported benefit from shared learning.

## The beam that held

This pilot and the default single-world protocol use the released simulator. The [stricter simulator](docs/reproduction.md#simulator-integrity) remains available with `--protocol queue`.

On [tick 13](evidence/eight-paper/decisions.jsonl#L25), an agent named Lyra combined a reed with a heat-absorbing salt. The challenge was to design a beam stiff enough to span a volcanic rift **and predict how stiff it would be**.

![Lyra’s simulated 18-metre beam after 80 sweeps. Temperature rises from 320 K to a peak of 706 K, then falls to 360 K at the far end.](docs/images/lyra-beam.png)

*We replayed Lyra’s proposal through the [original solver](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L99-L132). The colors show the simulated temperature at 64 points along the beam.*

Lean accepted the formal part of Lyra’s proposal. After 80 sweeps, the benchmark simulator put the beam’s rigidity at 3,287 kN·m², well above the target of 2,400. But Lyra’s equation predicted just 1,478. The error was **55%**. The limit was **22%**.

The beam held. The explanation didn’t.

That was the closest prediction in our eight-agent run. In just over six minutes, the agents made 32 decisions and sent four proposals to the simulator. **No new discovery was accepted.** The agents’ individual weights changed, but the shared weights did not. We publish the misses so you can see where the search stopped and try a different path.

## Try it locally

Setup requires an Apple Silicon Mac. You’ll need `git`, `uv`, `curl`, `shasum`, `tar` and `zstd` for the full setup. We tested on an M3 Max with 64 GiB of unified memory. No API key or inference server is required.

```bash
git clone https://github.com/dymayday/lumina-noctis.git
cd lumina-noctis
```

**Replay the evidence first.** This installs the Python environment, the research code and data, and Lean 4. It skips the model weights. Expect four `PASS` lines covering 96 decisions. Replay checks the saved actions against the world, not the model that generated them.

```bash
./setup.sh replay
.venv/bin/python evidence/check_evidence.py
```

**Try Qwen3.5 on MLX.** Start with four agents for two rounds. Pick one of the pinned 4-bit conversions from [mlx-community](https://huggingface.co/mlx-community): [4B](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) (about 3 GB) or [9B](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) (about 6 GB). Neither requires Gemma.

```bash
./setup.sh qwen3.5-4b
.venv/bin/python swarm.py --model qwen3.5-4b
```

Replace `qwen3.5-4b` with `qwen3.5-9b` in both commands for the larger model. Trainable agents use direct MLX. For an inference-only comparison, add `--arm frozen`: the launcher tries a local oMLX server first and falls back to MLX. [Backend setup and limitations](docs/reproduction.md#qwen35-on-apple-silicon).

This is a new experiment in the PRINCIPIA world. It changes the model and trains adapters only in the final decoder block. It does not reproduce the paper’s Qwen3 alloy swarm.

**Give more agents a turn.** The [laptop profile](profiles/laptop.toml) runs 32 agents for two rounds on Qwen3.5-4B. The first command shows what your Mac would run. The second doubles the population to 64.

```bash
.venv/bin/python swarm.py --config profiles/laptop.toml --dry-run
.venv/bin/python swarm.py --config profiles/laptop.toml --agents 64
```

Eight agents see the same world at a time. Direct MLX can generate their answers together or in smaller batches. Use `--batch 2` to reduce peak generation memory while keeping the same schedule. [Choosing a profile and batch size](docs/reproduction.md#sizing-a-swarm).

**Run the persistent study.** After installing Qwen3.5-4B, run the full Dual campaign on one Mac. Allow several hours. The [study runner](study.py) waits for a quiet start, saves round checkpoints and replays the completed campaign.

```bash
/usr/bin/caffeinate -s nice -n 12 .venv/bin/python -B -u study.py
```

Fresh single-world runs default to `--protocol paper`. They use the released prompt, parser, simulator and rewards. Use `--protocol syntax` for version 5 with private formula feedback. The [comparison with Campaign II](docs/reproduction.md#where-the-persistent-study-differs-from-campaign-ii) documents the remaining differences. Use `--protocol neutral` for the original version 4 prompt without examples. Earlier [guided trials](docs/reproduction.md#agent-coordination) used `--protocol guided` to suggest search regions.

**Run 256 agents for one round.** The [256-agent profile](profiles/qwen-256.toml) shares one Qwen3.5-4B model across 16 waves of 16 agents. It enables reference caching and stabilizes Lean filenames in prompts.

```bash
PYTHONHASHSEED=101 nice -n 12 .venv/bin/python -B -u swarm.py --config profiles/qwen-256.toml
PYTHONHASHSEED=101 nice -n 12 .venv/bin/python -B -u swarm.py --config profiles/qwen-256.toml --model qwen3.5-9b
```

Install the matching weights before each command and run one model at a time. The [earlier 4B run](evidence/performance/qwen-256.json) used the original simulator. The revised prompt and verification rules change which proposals reach Lean and physics, so keep those results separate.

On a 64 GiB M3 Max, [two simulator version 2 runs before the coordination changes](evidence/simulator-v2/summary.json) completed all 256 decisions each. **4B took 7 min 51 s and peaked at 9.81 GB. 9B took 8 min 50 s and peaked at 12.33 GB.** The only composition to pass Lean came from 4B and failed the beam simulation. Both runs updated 12 personal adapters. [What the agents tried and how to replay the comparison](docs/reproduction.md#256-agents-with-simulator-version-2).

**Separate guided experiments.** The community benchmark uses guided prompts in every mode. Keep the same 32 agents, model and decision budget while changing how knowledge travels.

| Mode | What an agent sees | How it specializes |
| --- | --- | --- |
| `principia` | One shared world and registry | Through experience |
| `archipelago` | A local registry with periodic exchanges | Through experience inside its community |
| `guilds` | The same local registries and exchanges | A research strategy guides each group |

```bash
.venv/bin/python swarm.py --config profiles/benchmark.toml --mode archipelago --communities 8
.venv/bin/python benchmark.py --seeds 101 202 --quiet-start
```

The first command runs one guided campaign. The second runs all three modes for two seeds. Both community modes are experimental extensions of the paper. [How communities learn and exchange results](docs/reproduction.md#scientific-communities).

For trainable Qwen runs, `--score-cache reference` lets two scoring passes reuse the frozen layers. The gradient pass stays independent. In [six matched pairs](docs/reproduction.md#paired-cache-results), scoring took 47.7% less time, while total runtime rose 2.4% under varying host load. Caching stays off by default. [Run the comparison and check the results](docs/reproduction.md#reusing-frozen-layers-in-qwen-scoring).

In [six runs on the M3 Max](docs/reproduction.md#six-runs-on-one-mac), Principia finished fastest. It updated six agents per run, while the community modes updated 21–26 under the same decision budget. Across two seeds, Guilds produced six distinct physical outcomes, Archipelago two and Principia one. **None of the 576 decisions led to an accepted discovery.** [Browse the recorded decisions](evidence/communities/).

Open the [optimisation report](docs/optimisations.html) locally in a browser to compare cache timings by mode and seed, inspect memory and batching results, or download the measurements. The page works offline.

**Try Gemma on the released simulator.** Allow at least 25 GiB of free disk, plus room for swap. The default setup reuses existing downloads and adds [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) (about 16 GB).

```bash
./setup.sh
.venv/bin/python swarm.py --agents 4 --wave 2 --rounds 2
```

To try the population and budget from Lyra’s story under the current rules, run

```bash
.venv/bin/python swarm.py --agents 8 --wave 2 --rounds 4 --tokens 512 --arm dual --seed 101
```

Each run writes a new directory under `results/`. Start with `decisions.jsonl` to follow the agents, then look at `final_*.json` to see what the group kept. The same seed doesn’t guarantee identical generations.

**CPU-only refit on Apple Silicon.** A separate experiment refits alloy models from two published runs using cached simulations. It runs without language model weights, Lean or live agents.

```bash
./setup.sh refit
.venv/bin/python refit.py
```

## Join the experiment

Follow an agent’s private history, the designs other agents can see, and the first nonzero shared update. Check what the swarm does differently after that meeting. Report a failure to reach the first discovery too.

[Open an issue](https://github.com/dymayday/lumina-noctis/issues) with the commit, chip, memory, command, and what happened. Please report failed runs as well as successful ones. Remove local paths and keep weights and raw run directories out of pull requests.

[Reproduction guide](docs/reproduction.md) · [Recorded runs](evidence/) · [Local launcher](swarm.py) · [Tests](test_local.py)

## Origins and license

Markus J. Buehler, [*By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science*](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery), §2.7 (PRINCIPIA) and §2.6 (alloy refit).

The original [PRINCIPIA](https://github.com/lamm-mit/Principia) project supplies the world, learning algorithms and verifiers. [ByTheirOwnMaking](https://github.com/lamm-mit/ByTheirOwnMaking) supplies the alloy data and evaluator. Lumina Noctis adds the Metal launcher, scaled schedules, local proof restrictions and replayable traces.

[Apache License 2.0](LICENSE) · [Attribution](NOTICE). Setup downloads the research materials, toolchain and model separately under their respective terms.
