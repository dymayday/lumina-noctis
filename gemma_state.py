import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from communities import Communities
from coordination import PROTOCOLS, paper_action
from principia.formal import lean_verifier

FACTORS = ('A_pers', 'B_pers', 'V_in_ref', 'A_trunk_frozen', 'B_trunk_frozen', 'Q_trunk_out')


def settings(cfg):
    values = asdict(cfg)
    del values['work_dir']
    values['hf_model_id'] = str(Path(cfg.hf_model_id).resolve())
    if not values.get('top13_from_round'):
        values.pop('top13_from_round', None)
    return values


def layer_state(module):
    return dict(factors={name: getattr(module, name).detach() for name in FACTORS},
                first=module._adam_m1, second=module._adam_m2, steps=module._adam_step)


def save_round(runner):
    tick = runner.world.tick
    if (tick != len(runner.timeline) * runner.cfg.day_ticks or not tick
            or runner.total_decisions != tick * runner.cfg.players_per_wave):
        raise ValueError('A completed round is required')
    root = runner.work_dir
    state = dict(
        version=1, config=settings(runner.cfg), tick=tick,
        layers=[layer_state(m) for m in runner.lora_modules],
        cpu=torch.get_rng_state(),
        timeline=json.dumps(runner.timeline), canon=runner.canon_text_pairs,
        distilled=runner._last_distilled_canon_len,
        stamina=[p.stamina for p in runner.world.players],
        verified={key: asdict(v) for key, v in lean_verifier._VERIFICATION_CACHE.items()},
        decisions=(root / 'decisions.jsonl').read_bytes(),
        generations=(root / f'llm_generations_{runner.cfg.arm}.jsonl').read_bytes(),
        unpadded=getattr(runner, 'unpadded_tokens', None),
        recovery=getattr(runner, 'recovery', None),
    )
    if getattr(runner.cfg, 'backend', None) == 'mlx':
        import mlx.core as mx

        high, low = mx.random.state[0].tolist()
        state.update(mlx_key=(high << 32) | low, prompt_ids=runner.model.prompt_digest.hexdigest(),
                     cache_hits=runner.model.cache_hits)
    else:
        state['metal'] = torch.mps.get_rng_state()
    tmp = root / 'round-state.tmp'
    try:
        torch.save(state, tmp)
        tmp.replace(root / 'round-state.pt')
    finally:
        tmp.unlink(missing_ok=True)


def replay_action(world, player, row):
    if row['tick'] != world.tick or row['player'] != player.player_id:
        raise ValueError('Decision order differs from the configured schedule')
    prior = player.direct_reward_day
    parsed = world.parse_decision(row['completion'].strip())
    if 'choice' in row and (row['choice'] != parsed or row.get('action') != paper_action(parsed)):
        raise ValueError('Recorded action differs from the generated completion')
    if parsed is None or (row['completion'] == '{}' and row['status'] == 'invalid_json'):
        player.direct_reward_day -= 0.08
        player.cumulative_reward -= 0.08
        result = {'status': 'invalid_json'}
        parsed = None
    else:
        result = world.apply_action(player, parsed)
    if (result['status'] != row['status'] or result.get('pde') != row['pde']
            or not math.isclose(player.direct_reward_day - prior, row['reward'], abs_tol=1e-10)):
        raise ValueError(f'World replay diverged at tick {world.tick} for {player.player_id}')
    player.last_rollout = result
    return parsed


def check_settings(cfg, state):
    expected = settings(cfg)
    mlx = expected.get('backend') == 'mlx'
    migrate = mlx and 'personal_storage' in expected and 'metal' in state and 'mlx_key' not in state
    amend = False
    if migrate:
        del expected['backend']
        expected['device'] = 'mps'
    elif (mlx and 'personal_storage' in expected and 'mlx_key' in state
          and cfg.coordination_version == PROTOCOLS['paper'] and expected.get('top13_from_round')
          and state['tick'] == (cfg.top13_from_round - 1) * cfg.day_ticks
          and 'top13_from_round' not in state['config']):
        del expected['top13_from_round']
        expected['scoring'] = 'eager'
        amend = True
    if state['version'] != 1 or state['config'] != expected:
        raise ValueError('Checkpoint settings do not match this campaign')
    return migrate, amend


@torch.no_grad()
def load_round(runner, path):
    cfg = runner.cfg
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    migrate, amend = check_settings(cfg, state)
    mlx = getattr(cfg, 'backend', None) == 'mlx'
    timeline = json.loads(state['timeline'])
    rows = state['decisions'].splitlines()
    tick = state['tick']
    if (not 0 < tick < cfg.total_ticks or tick != len(timeline) * cfg.day_ticks
            or len(rows) != tick * cfg.players_per_wave or timeline[-1]['tick'] != tick):
        raise ValueError('Expected a complete, nonfinal checkpoint round')
    world = runner.world
    if any(hashlib.sha256(v['certificate_code'].encode()).hexdigest() != key
           for key, v in state['verified'].items()):
        raise ValueError('Checkpoint certificate digest mismatch')
    lean_verifier._VERIFICATION_CACHE.clear()
    lean_verifier._VERIFICATION_CACHE.update({
        key: lean_verifier.LeanVerificationResult(**v) for key, v in state['verified'].items()
    })
    network = Communities(world, cfg)
    for i, line in enumerate(rows):
        world.tick = i // cfg.players_per_wave + 1
        if i % cfg.players_per_wave == 0:
            network.start_tick(world.tick)
            if mlx:
                start = i % cfg.n_players
                wave = world.players[start:start + cfg.players_per_wave]
                prompts = [runner._format_chat_prompt(network.prompt(p)) for p in wave]
                runner.model.record_prompts(runner.tok(prompts, truncation=True, max_length=8192).input_ids)
        player = world.players[i % cfg.n_players]
        parsed = replay_action(world, player, json.loads(line))
        runner.valid_json_count += int(parsed is not None)
        if (i + 1) % cfg.n_players == 0:
            for p in world.players:
                p.reset_day_returns()
            expected = timeline[i // cfg.n_players]
            if any(expected[k] != v for k, v in json.loads(json.dumps(world.snapshot_summary())).items()):
                raise ValueError(f'World summary differs at tick {world.tick}')
    for player, stamina in zip(world.players, state['stamina'], strict=True):
        player.stamina = stamina
    for m, saved in zip(runner.lora_modules, state['layers'], strict=True):
        if saved['first'].keys() != saved['steps'].keys() or saved['second'].keys() != saved['steps'].keys():
            raise ValueError('Incomplete optimizer state')
        for name in FACTORS:
            tensor = saved['factors'][name]
            if name in ('A_pers', 'B_pers'):
                target = getattr(m, name)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError('Personal adapter shape or precision mismatch')
                target.copy_(tensor)
            else:
                setattr(m, name, tensor.to(runner.dev))
        m._adam_m1 = {pid: t.to(runner.dev) for pid, t in saved['first'].items()}
        m._adam_m2 = {pid: t.to(runner.dev) for pid, t in saved['second'].items()}
        m._adam_step = saved['steps']
    runner.canon_text_pairs = state['canon']
    runner._last_distilled_canon_len = state['distilled']
    runner.total_tokens_generated = timeline[-1]['total_tokens_generated']
    runner.total_decisions = len(rows)
    runner.unpadded_tokens = state['unpadded']
    runner.recovery = state['recovery']
    runner.timeline = timeline
    (runner.work_dir / 'decisions.jsonl').write_bytes(state['decisions'])
    (runner.work_dir / f'llm_generations_{cfg.arm}.jsonl').write_bytes(state['generations'])
    torch.set_rng_state(state['cpu'].clone())
    if migrate:
        import mlx.core as mx

        seed = int.from_bytes(hashlib.sha256(bytes(state['metal'])).digest()[:8], 'big')
        mx.random.seed(seed)
        runner.recovery = dict(previous_backend='mps', backend='mlx', transition_tick=tick,
                               mlx_seed=seed, previous_recovery=state['recovery'])
        print(f'Gemma MPS to MLX at tick {tick}, MLX seed {seed}', flush=True)
    elif mlx:
        import mlx.core as mx

        if runner.model.prompt_digest.hexdigest() != state['prompt_ids']:
            raise ValueError('Restored generation prompts differ from the checkpoint')
        runner.model.cache_hits = state['cache_hits']
        mx.random.seed(state['mlx_key'])
        if amend:
            runner.recovery = dict(previous_scoring=state['config']['scoring'], scoring=cfg.scoring,
                                   transition_tick=tick, top13_from_round=cfg.top13_from_round,
                                   previous_recovery=state['recovery'])
    else:
        torch.mps.set_rng_state(state['metal'].clone())
    print(f'Restored {len(rows)} decisions through tick {tick}, next round {len(timeline) + 1}', flush=True)
