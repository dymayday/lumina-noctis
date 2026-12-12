from collections import Counter
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

EVIDENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(EVIDENCE.parent))
from swarm import LocalWorld, engine
from communities import Communities


def replay(run):
    cfg = json.loads((run / 'config.json').read_text())
    arm = cfg['arm']
    final = json.loads((run / f'final_{arm}.json').read_text())
    live = json.loads((run / f'live_status_{arm}.json').read_text())
    assert live['status'] == final['status'] == 'completed'
    entries = (run / 'decisions.jsonl').read_text().splitlines()
    n, wave = cfg['n_players'], cfg['players_per_wave']
    assert len(entries) == cfg['total_ticks'] * wave
    world = LocalWorld(n_players=n, require_lean_verification=True, seed=cfg['seed'], strict_llm_authoring=True)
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
        decision = engine.extract_first_json_object(entry['completion'])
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
