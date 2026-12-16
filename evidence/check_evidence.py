from collections import Counter
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

EVIDENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(EVIDENCE.parent))
from swarm import LocalActions, SIMULATOR_VERSION, SimulatorV2World, world_class
from principia.world.archipelago import PrincipiaWorld
from communities import Communities
from coordination import PROTOCOLS, paper_action, simulator_for


class ArchivedWorld(LocalActions, PrincipiaWorld):
    pass


def replay_world(cfg):
    if 'coordination_version' in cfg:
        if cfg.get('simulator_version') != simulator_for(cfg['coordination_version']):
            raise ValueError('Unsupported coordination or simulator version')
        return world_class(cfg['coordination_version'])
    if 'simulator_version' not in cfg:
        return ArchivedWorld
    if cfg['simulator_version'] != SIMULATOR_VERSION:
        raise ValueError('Unsupported simulator version')
    return SimulatorV2World


def replay(run):
    cfg = json.loads((run / 'config.json').read_text())
    arm = cfg['arm']
    final = json.loads((run / f'final_{arm}.json').read_text())
    live = json.loads((run / f'live_status_{arm}.json').read_text())
    assert cfg.get('simulator_version') == live.get('simulator_version') == final.get('simulator_version')
    assert cfg.get('coordination_version') == live.get('coordination_version') == final.get('coordination_version')
    assert live['status'] == final['status'] == 'completed'
    entries = (run / 'decisions.jsonl').read_text().splitlines()
    n, wave = cfg['n_players'], cfg['players_per_wave']
    assert len(entries) == cfg['total_ticks'] * wave
    world = replay_world(cfg)(n_players=n, require_lean_verification=True, seed=cfg['seed'], strict_llm_authoring=True)
    mode = cfg.get('mode', 'principia')
    network = Communities(world, SimpleNamespace(**{'mode': mode, 'burn_library_at_tick': None, **cfg}))
    stats = Counter()
    for i, line in enumerate(entries):
        entry = json.loads(line)
        world.tick = i // wave + 1
        if i % wave == 0:
            network.start_tick(world.tick)
        player = world.players[i % n]
        where = (run.name, world.tick, player.player_id)
        assert player.player_id == entry['player'] and world.tick == entry['tick'], where
        if mode != 'principia':
            assert entry['community'] == network.index(player) + 1 and entry['guild'] == network.role(player), where
        decision = world.parse_decision(entry['completion'].strip())
        if cfg.get('coordination_version') == PROTOCOLS['paper']:
            assert decision == entry['choice'] and paper_action(decision) == entry['action'], where
        old = player.direct_reward_day
        if decision is None or (entry['completion'] == '{}' and entry['status'] == 'invalid_json'):
            player.direct_reward_day -= 0.08
            player.cumulative_reward -= 0.08
            result = {'status': 'invalid_json'}
        else:
            result = network.site(player).apply_action(player, decision)
        assert result['status'] == entry['status'], (where, result['status'], entry['status'])
        assert math.isclose(player.direct_reward_day - old, entry['reward'], abs_tol=1e-10), where
        assert result.get('pde') == entry['pde'], where
        stats[result['status']] += 1
        if entry['pde']:
            d = entry['pde']
            print(*where, d['predicted_metric'], d['simulated_pde_metric'], d['target_threshold'],
                  d['rel_model_error'], d['passed'])
        if (i + 1) % n == 0:
            for p in world.players:
                p.reset_day_returns()
            if mode != 'principia' and world.tick % cfg['convocation_ticks'] == 0:
                network.exchange(world.tick)
    snap = network.summary()
    if 'simulator_version' in cfg:
        assert snap['verification'] == final['final_summary']['verification'], run.name
    if mode != 'principia':
        assert network.exchanges == final['exchanges'], run.name
        assert snap['communities'] == final['final_summary']['communities'], run.name
    for field in ('tick', 'total_lean_passes', 'total_lean_checks', 'novel_u_perp_discoveries',
                  'registry_size', 'unlocked_zones'):
        assert snap[field] == final['final_summary'][field], (run.name, field)
    print('PASS', run.name, len(entries), 'verified world decisions;', dict(stats),
          'Lean', snap['total_lean_passes'], snap['total_lean_checks'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O so checks run.')
    parser = argparse.ArgumentParser(description='Replay local or archived campaigns without model inference')
    parser.add_argument('runs', nargs='*', type=Path)
    for run in parser.parse_args().runs or [EVIDENCE / label for label in ('eight-paper', 'eight', 'dual', 'frozen')]:
        replay(run)
