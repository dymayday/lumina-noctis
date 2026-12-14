import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ('principia', 'archipelago', 'guilds')


def quiet_start(log):
    idle_samples = 0
    with subprocess.Popen(['/usr/sbin/iostat', '-w', '5', '-c', '121'], stdout=subprocess.PIPE, text=True) as proc:
        try:
            for i, line in enumerate(proc.stdout):
                fields = line.split()
                if i < 3 or len(fields) < 7 or not fields[-4].isnumeric():
                    continue
                print(time.strftime('%H:%M:%S'), line.strip(), file=log, flush=True)
                idle = int(fields[-4]) >= 55 and float(fields[-3]) < os.cpu_count()
                idle_samples = idle_samples + 1 if idle else 0
                if idle_samples == 4:
                    return
        finally:
            proc.terminate()
    raise RuntimeError('No quiet start in ten minutes. Partial results are in the output folder.')


def summarize(folder, measurements):
    cfg = json.loads((folder / 'config.json').read_text())
    report = json.loads((folder / f"final_{cfg['arm']}.json").read_text())
    rows = [json.loads(line) for line in (folder / 'decisions.jsonl').read_text().splitlines()]
    n = cfg['n_players']
    expected = cfg['total_ticks'] * cfg['players_per_wave']
    population = [p['player_id'] for p in report['player_phenotypes']]
    if (report['status'] != 'completed' or len(rows) != expected or len(set(population)) != n
            or [r['player'] for r in rows] != population * (expected // n)):
        raise ValueError(f'Incomplete campaign in {folder}')
    counts = Counter(r['status'] for r in rows)
    sims = [r['pde'] for r in rows if r['pde'] is not None]
    outcomes = {(s['challenge_id'], s['simulated_pde_metric'], tuple(sorted(s['field_diagnostics'].items())))
                for s in sims}
    timeline = report['timeline']
    learners = None
    if all('personal_updates' in step for step in timeline):
        learners = len({pid for step in timeline for pid in step['personal_updates']})
    seconds = float(re.search(r'^\s*([0-9.]+) real\s+', measurements, re.M)[1])
    peak = int(re.search(r'(\d+)\s+peak memory footprint', measurements)[1])
    extra = {}
    if 'phase_seconds' in report:
        extra['phase_seconds'] = report['phase_seconds']
    if 'score_cache' in report:
        extra.update(score_cache=report['score_cache'], score_cache_hits=report['score_cache_hits'],
                     lean_filenames=cfg['lean_filenames'], prompt_ids_sha256=report['prompt_ids_sha256'],
                     personal_b_sha256=report['personal_b_sha256'],
                     decisions_sha256=hashlib.sha256((folder / 'decisions.jsonl').read_bytes()).hexdigest())
    return dict(mode=cfg['mode'], seed=cfg['seed'], agents=n, communities=cfg['communities'],
                backend=report.get('backend', cfg['device']), arm=cfg['arm'], rounds=expected // n,
                decisions=len(rows), seconds=seconds, peak_process_gb=round(peak/1e9, 3),
                decisions_per_minute=round(60*len(rows)/seconds, 2),
                distinct_replies=len({r['completion'] for r in rows}),
                parsed=len(rows)-counts['invalid_json'], simulations=len(sims),
                distinct_physics_outcomes=len(outcomes), passed_simulations=sum(s['passed'] for s in sims),
                accepted=counts['breakthrough_accepted'], novel=report['final_summary']['novel_u_perp_discoveries'],
                old_scores=report.get('old_policy_scores'), unpadded_tokens=report.get('unpadded_tokens'),
                agents_updated=learners,
                crossovers=sum(step.get('convocation', {}).get('apprentices_crossed', 0) for step in timeline),
                exchanges=len(report.get('exchanges', [])),
                imported=sum(len(ids) for meeting in report.get('exchanges', []) for ids in meeting['imported']),
                trunk_norm=report['final_lora_phylogeny']['trunk_frob'], **extra)


def command(args, mode, seed, folder, cache=None):
    cmd = [sys.executable, '-B', str(ROOT / 'swarm.py'), '--config', str(args.config),
           '--mode', mode, '--seed', str(seed), '--out', str(folder)]
    if mode != 'principia':
        cmd += ['--communities', str(args.communities), '--exchange-every', str(args.exchange_every)]
    if mode == 'guilds' and args.guilds is not None:
        cmd += ['--guilds', args.guilds]
    if cache is not None:
        cmd += ['--score-cache', cache, '--lean-filenames', 'stable']
    return cmd


def trials(args):
    for i, seed in enumerate(args.seeds):
        for mode in (MODES if i % 2 == 0 else reversed(MODES)):
            name = f'{seed}-{mode}'
            if args.compare_score_cache:
                pair = ('off', 'reference')
                for cache in (pair if (i + MODES.index(mode)) % 2 == 0 else reversed(pair)):
                    yield args.out / f'{name}-{cache}', mode, seed, cache
            else:
                yield args.out / name, mode, seed, None


def main():
    parser = argparse.ArgumentParser(description='Compare the three swarm modes in fresh processes on macOS')
    parser.add_argument('--config', type=Path, default=ROOT / 'profiles/benchmark.toml')
    parser.add_argument('--communities', type=int, default=8)
    parser.add_argument('--exchange-every', type=int, default=2)
    parser.add_argument('--seeds', type=int, nargs='+', default=[101])
    parser.add_argument('--guilds')
    parser.add_argument('--quiet-start', action='store_true')
    parser.add_argument('--compare-score-cache', action='store_true',
                        help='Pair off and reference caching with alternating execution order')
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / time.strftime('%Y%m%d-%H%M%S-compare'))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error('Provide distinct 32-bit unsigned seeds.')
    for mode in MODES:
        check = command(args, mode, args.seeds[0], args.out,
                        'reference' if args.compare_score_cache else None) + ['--dry-run']
        if subprocess.run(check, stdout=subprocess.DEVNULL).returncode:
            parser.error(f'Invalid configuration for {mode}.')
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for folder, mode, seed, cache in trials(args):
        cmd = command(args, mode, seed, folder, cache)
        log = folder.with_suffix('.log')
        print(f'Starting {folder.name}', flush=True)
        with log.open('x') as stream:
            if args.quiet_start:
                quiet_start(stream)
            subprocess.run(['/usr/bin/time', '-l', *cmd], stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        row = summarize(folder, log.read_text())
        if args.compare_score_cache and len(results) % 2:
            for key in ('prompt_ids_sha256', 'decisions_sha256', 'personal_b_sha256'):
                if row[key] != results[-1][key]:
                    print(f'WARNING: {key} differs for {mode} seed {seed}', file=sys.stderr, flush=True)
        results.append(row)
        print(json.dumps(row), flush=True)
        pending = args.out / 'summary.tmp'
        pending.write_text(json.dumps(results, indent=2) + '\n')
        pending.replace(args.out / 'summary.json')


if __name__ == '__main__':
    main()
