import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import swarm
from coordination import AUTONOMOUS_PROTOCOLS, paper_action, simulator_for
from evidence.check_evidence import ArchivedWorld

SOURCE = 'https://raw.githubusercontent.com/lamm-mit/Principia/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/results/real_v046_512_n256'
FINAL = 'final_1_dual_lora_lean.json'
SAMPLE = 'llm_generations_1_dual_lora_lean.jsonl'
HASHES = {
    FINAL: 'e10055759c62daea2603dde19d8db17dc0a701b85ac4a4e9b0fe87aedd4b0b45',
    SAMPLE: 'dc0ea46419565afe07acc4c8d4673d442f0da308d86bbdf226da9e5845025970',
}


def published(folder, name):
    path = folder / name
    if not path.is_file():
        from urllib.request import urlopen
        with urlopen(f'{SOURCE}/{name}', timeout=45) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'Unexpected paper artifact {name}')
    if not path.exists():
        path.write_bytes(data)
    return data


def world(cls):
    return cls(n_players=256, seed=101, require_lean_verification=True, strict_llm_authoring=True)


def act(lab, tick, player, choice):
    lab.tick = tick
    author = lab.players[int(player.split('-')[-1]) - 1]
    if author.player_id != player:
        raise ValueError(f'Unexpected author {player}')
    outcome = lab.apply_action(author, choice)
    return {k: outcome[k] for k in ('status', 'pde', 'comp_id') if k in outcome}


def reference_test(folder):
    report = json.loads(published(folder, FINAL))
    samples = [json.loads(row) for row in published(folder, SAMPLE).splitlines()]
    actions = [(row['tick'], row['player'], json.loads(row['raw_completion']), line)
               for line, row in enumerate(samples, 1) if row['outcome'] in ('seed_formalized', 'breakthrough_accepted')]
    for event in report['final_summary']['eureka_events']:
        if event['type'] == 'instrument':
            actions.append((event['tick'], event['author'], dict(action='craft_instrument', instrument=event['name']), None))
    labs = dict(upstream=world(swarm.PaperWorld), local=world(swarm.AutonomousWorld))
    tests = []
    for tick, author, choice, line in sorted(actions):
        outcomes = {key: act(lab, tick, author, choice) for key, lab in labs.items()}
        if choice['action'] != 'propose_composition':
            if any(result['status'] not in ('seed_formalized', 'instrument_crafted') for result in outcomes.values()):
                raise ValueError(f'Failed to rebuild registry at tick {tick}: {outcomes}')
            continue
        original = outcomes['upstream']
        if original['status'] != 'breakthrough_accepted':
            raise ValueError(f'Published proposal did not pass upstream at tick {tick}')
        archived = report['accepted_registry'][original['comp_id']]
        if archived['pde_outcome'] != original['pde']:
            raise ValueError(f'Published simulation differs at tick {tick}')
        tests.append(dict(tick=tick, author=author, line=line, proposal=choice, **outcomes))
    if len(tests) != 2:
        raise ValueError('Expected both published discoveries')
    return dict(source=SOURCE, sha256=HASHES, sample_rows=len(samples), discoveries=tests, rounds=[
        dict(tick=s['tick'], era=s['era'], discoveries=s['novel_u_perp_discoveries'], checks=s['total_lean_checks'],
             passes=s['total_lean_passes'], shared=s['lora_phylogeny']['trunk_frob'])
        for s in report['timeline']])


def compare(folder, baseline, count):
    cfg = json.loads((folder / 'config.json').read_text())
    version = cfg['coordination_version']
    if (version not in AUTONOMOUS_PROTOCOLS.values() or
            (cfg['n_players'], cfg['players_per_wave'], cfg['arm'], cfg['mode'], cfg['simulator_version'], cfg['seed'])
            != (256, 16, '1_dual_lora_lean', 'principia', simulator_for(version), 101)):
        raise ValueError('Expected a 256-agent persistent Dual run with seed 101')
    steps = json.loads((folder / f"live_status_{cfg['arm']}.json").read_text())['timeline'][:count]
    if len(steps) != count or not 1 <= count <= 32:
        raise ValueError('Choose a completed round')
    raw = (folder / 'decisions.jsonl').read_bytes().splitlines(keepends=True)[:count * 256]
    if len(raw) != count * 256:
        raise ValueError('Incomplete decision log')
    original, local = world(swarm.PaperWorld if cfg['simulator_version'] == 1 else ArchivedWorld), world(swarm.world_class(version))
    counts = Counter()
    selected = Counter()
    original_compositions = Counter()
    affected = Counter()
    for i, line in enumerate(raw):
        row = json.loads(line)
        tick = i // 16 + 1
        if tick != row['tick'] or row['player'] != local.players[i % 256].player_id:
            raise ValueError('Schedule mismatch')
        text = row['completion']
        decision = local.parse_decision(text.strip())
        now = dict(status='invalid_json') if decision is None else act(local, tick, row['player'], decision)
        if row['status'] != now['status'] or row['pde'] != now.get('pde'):
            raise ValueError(f'Local simulation diverged at decision {i + 1}')
        prior = original.parse_decision(text)
        old = dict(status='invalid_json') if prior is None else act(original, tick, row['player'], prior)
        counts[now['status']] += 1
        if row['player'] in steps[i // 256]['personal_updates']:
            selected[now['status']] += 1
        if paper_action(prior) == 'propose_composition':
            original_compositions[old['status']] += 1
            if 'pde' in old:
                affected[now['status']] += 1
        if (i + 1) % 256 == 0:
            for lab in (local, original):
                for player in lab.players:
                    player.reset_day_returns()
    last = steps[-1]
    if last['verification'] != local.verification:
        raise ValueError('Local verification counters diverged')
    return dict(run=folder.parent.name, tick=last['tick'], rounds=count, decisions=len(raw),
                sha256=hashlib.sha256(b''.join(raw)).hexdigest(), paper=baseline['rounds'][count - 1],
                local=dict(era=last['era'], checks=last['verification'], outcomes=counts,
                           shared=last['lora_phylogeny']['trunk_frob'], personal_updates=selected,
                           mentor_transfers=sum(s.get('convocation', {}).get('apprentices_crossed', 0) for s in steps),
                           discoveries=last['novel_u_perp_discoveries']),
                upstream_fixed_text=dict(compositions=original_compositions, local_outcomes_of_simulated=affected,
                                         era=original.current_era, checks=original.total_lean_checks,
                                         passes=original.total_lean_passes, discoveries=original.novel_u_perp_count))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Offline check of the two published Dual discoveries and local decisions')
    parser.add_argument('--artifacts', type=Path, default=Path('results/paper-audit'))
    parser.add_argument('--run', type=Path)
    parser.add_argument('--reference-out', type=Path)
    parser.add_argument('--rounds', type=int, default=1)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    paper = reference_test(args.artifacts)
    if args.reference_out:
        args.reference_out.write_text(json.dumps(paper, indent=2) + '\n')
    print(json.dumps(paper['discoveries'], indent=2), flush=True)
    if args.run:
        result = compare(args.run, paper, args.rounds)
        print(json.dumps(result, indent=2))
