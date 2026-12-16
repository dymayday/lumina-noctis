<h1 align="center">
  <img src="docs/images/lumina-noctis.png" width="64" height="64" alt=""><br>
  Lumina Noctis
</h1>

<p align="center"><strong>When one AI scientist makes a discovery, what do the other 255 learn?</strong></p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/swarm-orbit-still.webp">
  <img src="docs/images/swarm-orbit.webp" alt="Selected rounds of a Gemma run. Each star is an agent. Maxwell and Curie turn gold as their designs pass. After 32 rounds, 8,192 decisions led to 1,225 simulations and two accepted designs.">
</picture>

<p align="center">
  <a href="#explore-the-run">Explore the run</a> ·
  <a href="#run-your-own-swarm">Run your own swarm</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a> ·
  <a href="https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery">Paper</a>
</p>

We ported [PRINCIPIA](https://github.com/lamm-mit/Principia) from NVIDIA’s GB10 to **Apple Silicon** so you can run 256 AI scientists on one Mac, inspect every failure and swap models.

<a name="our-research-principle"></a>

**Each star is an agent.** They share a frozen model. Each keeps a private notebook and a small set of trainable weights. Every two rounds, mentors pass weights to apprentices and accepted designs can update a shared adapter.

## A bridge, a light relay and 59 misses

Agents choose their own experiments. Lean checks the formal rules. The simulator tests **both the design and the prediction**.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/frontiers-small.webp">
  <img src="docs/images/frontiers.webp" alt="Maxwell’s bridge passed with 9.17% prediction error. Curie’s light relay passed with 1.54% error. At Piezo Peaks, 59 proposals beat the power target but missed by at least 68%.">
</picture>

Before the first training update, Maxwell bridged a volcanic rift with reed and cooling salt. Curie paired salt with a glowing spore to send light through fog.

Then the swarm beat the 2,500 kW power target **59 times**. Every prediction was too low. The closest missed by **68%** against a **24%** limit. [Would rewarding smaller errors help?](docs/continuous-prediction-rewards.md)

[Gemma 4 E4B · M3 Max · 64 GiB](evidence/gemma-256/summary.json) · 8,192 decisions replayed · Released simulator · [Training change after round 15](docs/reproduction.md#scoring-and-personal-updates)

## Did Curie learn from Maxwell?

Curie cited Maxwell’s bridge in eight drafts. **Seven came after the relay passed.** The relay itself drew directly on the original materials.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/knowledge-small.webp">
  <img src="docs/images/knowledge.webp" alt="The observatory maps citations, mentorship and design lineage across 256 agents. The round 31 tree compares 150 active personal adapters, highlighting Curie and Maxwell as mutual nearest neighbors.">
</picture>

In round 31, their [adapter profiles](docs/reproduction.md#swarm-observatory) were each other’s closest match. Whether sharing helped either agent remains open.

## What does quantization cost?

We compare the paper’s [Gemma](profiles/paper-gemma.toml) with [Qwen3.5-4B](profiles/paper-bf16.toml) at 16 bits (BF16). [4-bit quantization](profiles/paper-4bit.toml) cuts Qwen’s weight files to **a third the size**. Personal adapters stay in BF16.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/model-sizes-small.webp">
  <img src="docs/images/model-sizes.webp" alt="Weight files on disk. Gemma 4 E4B BF16 takes 15.99 GB. Qwen3.5-4B takes 9.08 GB in BF16 and 3.03 GB at 4 bits. Qwen3.5-9B at 4 bits takes 5.95 GB.">
</picture>

Does it still discover as much? [Both Qwen3.5-4B runs](docs/reproduction.md#paper-rules-comparison) get 8,192 decisions each. [Qwen3.5-9B](docs/reproduction.md#qwen35-on-apple-silicon) is a separate experiment.

## What the port adds

- **Less memory.** Selective scoring and a smaller MLX cache cut mean peak memory from **13.91 to 6.61 GB** in [two paired 16-agent Qwen tests](docs/reproduction.md#earlier-measurements-and-hardware-profiles). Decisions matched.
- **Stricter physics.** An [optional simulator](docs/reproduction.md#simulator-integrity) removes components to test which ones matter.
- **Independent labs.** [Archipelago and Guilds](docs/reproduction.md#scientific-communities) let groups explore separately and exchange results.

## Explore the run

Open the [observatory](evidence/gemma-256/observatory.html) locally, press **Play** and pick a star to follow its decisions. No model required.

```bash
git clone https://github.com/dymayday/lumina-noctis.git
cd lumina-noctis
open evidence/gemma-256/observatory.html
```

## Run your own swarm

From the cloned repository, try four agents for two rounds. [Apple Silicon, `uv` and `zstd` required](docs/reproduction.md#installation). No API key needed.

```bash
./setup.sh qwen3.5-4b
.venv/bin/python swarm.py --model qwen3.5-4b
```

[Scale to 256 agents](docs/reproduction.md#paper-rules-comparison) · [Replay the pilots](docs/reproduction.md#what-the-checks-establish) · [Report a result](https://github.com/dymayday/lumina-noctis/issues)

![Eight fires below the constellation of Lumina Noctis.](docs/images/night-valley.png)

Based on Markus J. Buehler’s [*By Their Own Making*](https://www.alphaxiv.org/pdf/2611.shared-representations-scientific-discovery) · [PRINCIPIA §2.7](https://github.com/lamm-mit/Principia) · [Alloy refit §2.6](refit.py)

[Original video](https://x.com/ProfBuehlerMIT/status/2130806624248021194/video/1) · [Apache 2.0](LICENSE) · [Attribution](NOTICE) · Downloads retain their own terms.
