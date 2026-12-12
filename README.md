# Lumina Noctis

*Many minds. A constellation of discoveries.*

> We do not seek to banish the darkness all at once.<br>
> We light a thousand small fires, and let them find one another.

*Lumina Noctis* means *lights of the night*. A single light tells you where someone has been. It takes a second, some distance away, to show you the shape of the valley between them.

What could a group of AI scientists learn together that none would find alone?

Lumina Noctis brings that question to a single **Apple Silicon Mac**. It runs a small version of Markus J. Buehler’s [PRINCIPIA](https://github.com/lamm-mit/Principia) experiment. Agents share one frozen Gemma model. Each can learn from its own attempts. A discovery that survives both a formal proof check and a physics simulation can change what the whole group knows.

## The beam that held

On [tick 13](evidence/eight-paper/decisions.jsonl#L25), an agent named Lyra combined a reed with a heat-absorbing salt. The challenge was to design a beam stiff enough to span a volcanic rift **and predict how stiff it would be**.

Lean accepted the formal part of Lyra’s proposal. After 80 sweeps, the benchmark simulator put the beam’s rigidity at 3,287 kN·m², well above the target of 2,400. But Lyra’s equation predicted just 1,478. The error was **55%**. The limit was **22%**.

The beam held. The explanation didn’t.

That was the closest prediction in our eight-agent run. In just over six minutes, the agents made 32 decisions and sent four proposals to the simulator. **No new discovery was accepted.** The agents’ individual weights changed, but the shared weights did not. We publish the misses so you can see where the search stopped and try a different path.

## Try it locally

All three setup modes require an Apple Silicon Mac. You’ll need `git`, `uv`, `curl`, `shasum`, `tar` and `zstd` for the full setup. We tested on an M3 Max with 64 GiB of unified memory. After setup, experiments run locally without an API key or inference server.

```bash
git clone https://github.com/dymayday/lumina-noctis.git
cd lumina-noctis
```

**Replay the evidence first.** This installs the Python environment, the research code and data, and Lean 4. It skips the model weights. Expect four `PASS` lines covering 96 decisions. Replay checks the saved actions against the world, not the model that generated them.

```bash
./setup.sh replay
.venv/bin/python evidence/check_evidence.py
```

**Run your own agents.** Allow at least 25 GiB of free disk, plus room for swap. The full setup reuses existing downloads and adds [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) (about 16 GB). Start with four agents, two at a time:

```bash
./setup.sh
.venv/bin/python swarm.py --agents 4 --wave 2 --rounds 2
```

To run the configuration from Lyra’s story:

```bash
.venv/bin/python swarm.py --agents 8 --wave 2 --rounds 4 --tokens 512 --arm dual --seed 101
```

Each run writes a new directory under `results/`. Start with `decisions.jsonl` to follow the agents, then look at `final_*.json` to see what the group kept. The same seed doesn’t guarantee identical generations.

**CPU-only refit on Apple Silicon.** A separate experiment refits alloy models from two published runs using cached simulations. It runs without Gemma, Lean or live agents.

```bash
./setup.sh refit
.venv/bin/python refit.py
```

## Join the experiment

The open question is whether a small group can make its **first shared update without a scripted solution**. Try more rounds before adding more agents. Compare `dual` (individual and shared learning) with `personal` (individual only) at the same seed and decision budget. If the shared weights stay at zero in `dual`, that’s useful to know, too.

[Open an issue](https://github.com/dymayday/lumina-noctis/issues) with the commit, chip, memory, command, and what happened. Please report failed runs as well as successful ones. Remove local paths and keep weights and raw run directories out of pull requests.

[Reproduction guide](docs/reproduction.md) · [Recorded runs](evidence/) · [Local launcher](swarm.py) · [Tests](test_local.py)

## Origins and license

This is an independent Apple Silicon adaptation of a **part** of Markus J. Buehler’s [*By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science*](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery). The original [PRINCIPIA](https://github.com/lamm-mit/Principia) project supplies the world, learning algorithms and verifiers. [ByTheirOwnMaking](https://github.com/lamm-mit/ByTheirOwnMaking) supplies the alloy data and evaluator. Lumina Noctis adds the Metal launcher, scaled schedules, local proof restrictions and replayable traces.

Our live pilot used **1/256 of the paper’s per-arm decision budget**. It demonstrates local execution, not the paper’s reported advantage for shared learning.

[Apache License 2.0](LICENSE) · [Attribution](NOTICE). Setup downloads the research materials, toolchain and model separately under their respective terms.
