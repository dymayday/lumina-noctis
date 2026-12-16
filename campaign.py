# Campaign loop adapted from PRINCIPIA real_gemma4_runner.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import json
import time
from contextlib import contextmanager

import torch

from principia.evolution import real_gemma4_runner as engine
from benchmark import campaign_backend
from communities import Communities
from coordination import PROTOCOLS


class PhaseTimes:
    def __init__(self):
        self.seconds = dict(generation=0., verification=0., training=0., mentorship=0.)

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - start

    def snapshot(self, runner):
        phases = self.seconds.copy()
        scores = getattr(runner.model, 'score_seconds', None)
        if scores is not None:
            phases.update(scores)
            phases['training'] -= scores['reference_scoring']
            phases['generation' if runner.cfg.scoring == 'eager' else 'training'] -= scores['old_scoring']
        return {name: round(seconds, 6) for name, seconds in phases.items()}


class Rollout(dict):
    def __init__(self, runner, player, prompt, text):
        super().__init__(player=player, prompt_fmt=prompt, completion=text.strip() or '{}')
        self.runner = runner
        self.raw_text = text

    @torch.no_grad()
    def __missing__(self, key):
        if key != 'old_lp' or self.runner.cfg.scoring != 'selected':
            raise KeyError(key)
        score = self.runner.model.logprob(self['prompt_fmt'], self.raw_text, self['player'].player_idx, 0)
        self[key] = score.item()
        return self[key]


@torch.no_grad()
def generate_wave(runner, players, prompts):
    cfg = runner.cfg
    ids = torch.tensor([p.player_idx for p in players], device=runner.dev)
    enc = runner.tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=8192).to(runner.dev)
    for module in runner.lora_modules:
        module.active_player_ids = ids
    try:
        output = runner.model.generate(
            **enc, max_new_tokens=cfg.max_new_tokens, do_sample=True,
            temperature=cfg.temperature, top_p=0.92, pad_token_id=runner.tok.pad_token_id,
        )
    finally:
        for module in runner.lora_modules:
            module.active_player_ids = None
    tokens = output[:, enc.input_ids.shape[1]:]
    runner.total_tokens_generated += int(tokens.numel())
    if runner.unpadded_tokens is not None:
        runner.unpadded_tokens += int((tokens != runner.tok.pad_token_id).sum().item())
    texts = runner.tok.batch_decode(tokens, skip_special_tokens=True)
    rows = [Rollout(runner, *row) for row in zip(players, prompts, texts, strict=True)]
    if cfg.scoring == 'eager' and cfg.arm != '3_frozen_rag':
        for start in range(0, len(rows), 2):
            chunk = slice(start, start + 2)
            scores = runner._compute_completion_logprobs(prompts[chunk], texts[chunk], ids[chunk])
            for row, score in zip(rows[chunk], scores, strict=True):
                row['old_lp'] = score.item()
    return rows


def generate_batches(runner, players, prompts):
    width = getattr(runner.cfg, 'generation_batch_size', len(players))
    rows = []
    for first in range(0, len(players), width):
        batch = slice(first, first + width)
        rows.extend(generate_wave(runner, players[batch], prompts[batch]))
        runner.release_wave_memory()
    return rows


def apply_wave(runner, network, rows):
    paper = getattr(runner.cfg, 'coordination_version', None) == PROTOCOLS['paper']
    path = runner.work_dir / f'llm_generations_{runner.cfg.arm}.jsonl'
    with path.open('a') as log:
        for index, row in enumerate(rows):
            player = row['player']
            row.update(community=network.index(player) + 1, guild=network.role(player))
            text = row.raw_text.strip()
            parsed = runner.world.parse_decision(text)
            if paper:
                row['choice'] = parsed
            row['valid_json'] = parsed is not None
            runner.total_decisions += 1
            before = player.direct_reward_day
            if parsed is None:
                player.direct_reward_day -= 0.08
                player.cumulative_reward -= 0.08
                outcome = {'status': 'invalid_json'}
            else:
                runner.valid_json_count += 1
                outcome = network.site(player).execute_player_decision(player, parsed)
            row['step_reward'] = player.direct_reward_day - before
            status = outcome['status']
            if status == 'breakthrough_accepted' and (paper or outcome['pde']['is_novel_u_perp']):
                runner.canon_text_pairs.append((row['prompt_fmt'], json.dumps(parsed)))
            if index == 0 or status in ('breakthrough_accepted', 'ood_contraption_explosion', 'lean_rejected_safe_block'):
                print(json.dumps(dict(tick=runner.world.tick, arm=runner.cfg.arm, player=player.player_id,
                                      raw_completion=text[:640], valid_json=row['valid_json'], outcome=status)), file=log)


def run_campaign(runner, checkpoint=None):
    cfg = runner.cfg
    world = runner.world
    network = Communities(world, cfg)
    phases = PhaseTimes()
    start = time.perf_counter()
    common = dict(arm=cfg.arm, n_players=cfg.n_players, total_ticks=cfg.total_ticks, mode=cfg.mode,
                  simulator_version=cfg.simulator_version, coordination_version=cfg.coordination_version)
    switch = getattr(cfg, 'top13_from_round', 0)
    if hasattr(cfg, 'top13_from_round'):
        common.update(top13_from_round=switch, scoring=cfg.scoring)
    if getattr(cfg, 'adapter_scope', None) == 'all':
        common.update(backend=cfg.backend, precision=cfg.precision, adapter_scope=cfg.adapter_scope,
                      adapter_projections=len(runner.lora_modules))
    if getattr(cfg, 'backend', None) == 'mlx' and hasattr(cfg, 'personal_storage'):
        common.update(backend=campaign_backend(cfg.backend, getattr(runner, 'recovery', None)),
                      adapter_projections=len(runner.lora_modules))
    status_path = runner.work_dir / f'live_status_{cfg.arm}.json'

    def publish():
        engine._atomic_write_json(status_path, dict(common, status='running', model=cfg.hf_model_id,
                                  tick=world.tick, latest=runner.timeline[-1], timeline=runner.timeline))

    scored = 0
    if runner.timeline:
        start -= runner.timeline[-1]['elapsed_sec']
        common.update(resumed_from_tick=world.tick, recovery=runner.recovery)
        scored = runner.timeline[-1]['old_policy_scores']
        publish()
    else:
        runner.unpadded_tokens = 0
    for first in range(world.tick, cfg.total_ticks, cfg.day_ticks):
        rows = []
        for offset in range(cfg.day_ticks):
            world.tick = first + offset + 1
            network.start_tick(world.tick)
            idx = offset * cfg.players_per_wave
            players = world.players[idx:idx + cfg.players_per_wave]
            with phases.measure('generation'):
                prompts = [runner._format_chat_prompt(network.prompt(p)) for p in players]
                wave = generate_batches(runner, players, prompts)
            with phases.measure('verification'):
                apply_wave(runner, network, wave)
            rows.extend(wave)
        steps = runner.lora_modules[0]._adam_step if runner.lora_modules else {}
        before = steps.copy()
        with phases.measure('training'):
            loss = runner.step_real_token_grpo_(rows)
        updated = [p.player_id for p in world.players if steps.get(p.player_idx, 0) > before.get(p.player_idx, 0)]
        scored += sum('old_lp' in row for row in rows)
        for player in world.players:
            player.reset_day_returns()
        meeting = None
        if world.tick % cfg.convocation_ticks == 0:
            with phases.measure('mentorship'):
                meeting = network.meet(runner)
                runner.release_wave_memory()
            runner.save_checkpoint(world.tick)
        snapshot = network.summary()
        if hasattr(cfg, 'top13_from_round'):
            snapshot.update(update_limit=13 if switch and len(runner.timeline) + 1 >= switch else 12, scoring=cfg.scoring)
        snapshot['phase_seconds'] = phases.snapshot(runner)
        if 'resumed_from_tick' in common:
            snapshot['phases_after_tick'] = common['resumed_from_tick']
        if meeting:
            snapshot['convocation'] = meeting
        phylo = engine.compute_lora_phylogeny_metrics(runner.lora_modules)
        snapshot.update(grpo_loss=round(loss, 5), personal_updates=updated,
                        json_parse_rate=round(runner.valid_json_count / runner.total_decisions, 4),
                        total_tokens_generated=runner.total_tokens_generated, elapsed_sec=round(time.perf_counter() - start, 1),
                        old_policy_scores=scored, lora_phylogeny={k: v for k, v in phylo.items()
                                                                if k not in ('cos_matrix_sample', 'player_norms')})
        runner.timeline.append(snapshot)
        if checkpoint and world.tick < cfg.total_ticks:
            checkpoint(runner)
        publish()
        print(f'Tick {world.tick}/{cfg.total_ticks} · {runner.total_decisions} decisions · {scored} old scores', flush=True)

    return dict(common, status='completed', hf_model_id=cfg.hf_model_id, device=cfg.device,
                phase_seconds=snapshot['phase_seconds'],
                total_tokens_generated=runner.total_tokens_generated, old_policy_scores=scored,
                json_parse_rate=snapshot['json_parse_rate'], elapsed_sec=round(time.perf_counter() - start, 2),
                final_summary=network.summary(), final_lora_phylogeny=phylo, timeline=runner.timeline,
                exchanges=network.exchanges, unpadded_tokens=runner.unpadded_tokens,
                accepted_registry={r.comp.comp_id: r.to_dict() for r in network.verified_by_signature().values()},
                player_phenotypes=[dict(player_id=p.player_id, archetype=p.dominant_archetype,
                                        action_counts=[round(float(x), 3) for x in p.action_counts],
                                        discoveries_made=int(p.discoveries_made),
                                        cumulative_reward=round(float(p.cumulative_reward), 4),
                                        royalty_reward=round(float(p.royalty_reward_day), 4)) for p in world.players])
