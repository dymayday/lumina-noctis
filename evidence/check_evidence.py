from collections import Counter
import json
import math
from pathlib import Path
import sys

EVIDENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(EVIDENCE.parent))
from swarm import LocalWorld, engine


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
    stats = Counter()
    for i, line in enumerate(entries):
        entry = json.loads(line)
        world.tick = i // wave + 1
        player = world.players[i % n]
        where = (run.name, world.tick, player.player_id)
        assert player.player_id == entry['player'] and world.tick == entry['tick'], where
        decision = engine.extract_first_json_object(entry['completion'])
        assert decision is not None, where
        old = player.direct_reward_day
        result = world.apply_action(player, decision)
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
    snap = world.snapshot_summary()
    for field in ('tick', 'total_lean_passes', 'total_lean_checks', 'novel_u_perp_discoveries',
                  'registry_size', 'unlocked_zones'):
        assert snap[field] == final['final_summary'][field], (run.name, field)
    print('PASS', run.name, len(entries), 'verified world decisions;', dict(stats),
          'Lean', snap['total_lean_passes'], snap['total_lean_checks'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O so checks run.')
    for label in ('eight-paper', 'eight', 'dual', 'frozen'):
        replay(EVIDENCE / label)
