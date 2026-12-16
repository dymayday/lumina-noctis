import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from benchmark import quiet_start, summarize
from coordination import AUTONOMOUS_PROTOCOLS, simulator_for

ROOT = Path(__file__).resolve().parent
PROFILE = 'profiles/persistent.toml'
ARMS = ('dual',)
BACKENDS = {'gemma': 'mps', 'qwen3.5-4b': 'mlx'}
PAIR = (('gemma', 'profiles/pair-gemma.toml'), ('qwen', 'profiles/pair-qwen.toml'))
PAPER = (('gemma', 'profiles/paper-gemma.toml'), ('qwen', 'profiles/paper-bf16.toml'),
         ('qwen-4bit', 'profiles/paper-4bit.toml'))
BF16_PROFILE = 'profiles/precision-bf16.toml'
FOUR_BIT_PROFILE = 'profiles/precision-4bit.toml'
ACTIONS = ('formalize_wild', 'craft_instrument', 'propose_composition', 'repair_lean_proof')
FILES = ('study.py', 'swarm.py', 'gemma_state.py', 'campaign.py', 'communities.py', 'coordination.py',
         'integrity.py', 'prepare_simulator.py', 'simulator.patch', 'trainer.patch', 'qwen_mlx.py', 'gemma_mlx.py', 'benchmark.py',
         'evidence/check_evidence.py', 'compare_precision.py', 'reference.sha256', 'requirements.lock')


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def action_persistence(rounds, wave):
    split = len(rounds) // 2
    n = len(rounds[0])
    pairs = n * split * (len(rounds) - split)
    if not pairs:
        return None
    matches = expected = 0
    for first in range(0, n, wave):
        left = [Counter(row[i] for row in rounds[:split]) for i in range(first, first + wave)]
        right = [Counter(row[i] for row in rounds[split:]) for i in range(first, first + wave)]
        for action in ACTIONS:
            matches += sum(a[action] * b[action] for a, b in zip(left, right, strict=True))
            expected += sum(a[action] for a in left) * sum(b[action] for b in right) / wave
    return dict(first_half_rounds=split, pairs=pairs, same_agent=matches / pairs,
                within_wave_shuffle=expected / pairs, excess=(matches - expected) / pairs)


def behavior(folder):
    cfg = json.loads((folder / 'config.json').read_text())
    report = json.loads((folder / f"final_{cfg['arm']}.json").read_text())
    rows = [json.loads(line) for line in (folder / 'decisions.jsonl').read_text().splitlines()]
    size = cfg['n_players']
    actions, history = [], []
    first_shared = None
    for index, step in enumerate(report['timeline']):
        chunk = rows[index * size:(index + 1) * size]
        labels = []
        updated = Counter()
        for row in chunk:
            if cfg.get('coordination_version') == AUTONOMOUS_PROTOCOLS['paper']:
                verb = row['action']
            else:
                verb = None if row['status'] == 'invalid_json' else json.loads(row['completion']).get('action')
            labels.append(verb if verb in ACTIONS else 'unclassified')
            if row['player'] in step['personal_updates']:
                updated[row['status']] += 1
        actions.append(labels)
        if first_shared is None and step['lora_phylogeny']['trunk_frob'] > 0:
            first_shared = index + 1
        history.append(dict(round=index + 1, actions=dict(Counter(labels)), updated_by_outcome=dict(updated),
                            simulations=sum(r['pde'] is not None for r in chunk),
                            accepted=sum(r['status'] == 'breakthrough_accepted' for r in chunk),
                            cumulative_verification=step['verification']))
    return dict(rounds=history, action_persistence=action_persistence(actions, cfg['players_per_wave']),
                first_nonzero_shared_round=first_shared,
                decisions_after_shared_update=(len(actions) - first_shared) * size if first_shared else 0)


def snapshot(out, profile=PROFILE, gemma_mlx=False):
    src = out / 'source'
    (src / 'profiles').mkdir(parents=True)
    shutil.copyfile(ROOT / profile, src / PROFILE)
    if gemma_mlx:
        with (src / PROFILE).open('a') as manifest:
            print('\nbackend = "mlx"', file=manifest)
    settings = tomllib.loads((src / PROFILE).read_text())
    model = settings['model']
    if model not in BACKENDS:
        raise ValueError('Unsupported study model')
    alias = f'{model}.sha256'
    manifest = f'{model}-bf16.sha256' if model == 'qwen3.5-4b' and settings.get('precision') == 'bf16' else alias
    files = (*FILES, manifest)
    if settings['protocol'] == 'paper':
        files = (*files, *(path for _, path in PAPER))
    for name in files:
        dest = src / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dest)
    if manifest != alias:
        shutil.copyfile(src / manifest, src / alias)
        files = (*files, alias)
    shutil.copytree(ROOT / 'reference/Principia', src / 'reference/Principia',
                    ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '.lake'))
    for name in ('lean', 'gemma' if model == 'gemma' else 'mlx'):
        (src / '.local').mkdir(exist_ok=True)
        (src / '.local' / name).symlink_to(ROOT / '.local' / name, target_is_directory=True)
    hashes = {name: hashlib.sha256((src / name).read_bytes()).hexdigest() for name in (*files, PROFILE)}
    for line in (src / 'reference.sha256').read_text().splitlines():
        digest, name = line.split()
        if name.startswith('reference/Principia/'):
            hashes[name] = digest
    save(out / 'schedule.json', dict(arms=ARMS, settings=settings, source_sha256=hashes))
    return src


def run_study(out, src, lock, wait_for_quiet=False):
    schedule = json.loads((src.parent / 'schedule.json').read_text())
    settings = tomllib.loads((src / PROFILE).read_text())
    model = settings['model']
    backend = settings.get('backend', 'auto')
    paper = settings['protocol'] == 'paper'
    mixed = model == 'gemma' and backend == 'mlx' and not paper
    if (tuple(schedule['arms']) != ARMS or schedule['settings'] != settings or settings['arm'] != 'dual'
            or settings['mode'] != 'principia' or settings['protocol'] not in AUTONOMOUS_PROTOCOLS
            or model not in BACKENDS or backend not in (('auto', 'mlx') if model == 'gemma' else ('mlx',))):
        raise ValueError('Expected the recorded single-world Dual schedule')
    expected_backend = 'mixed' if mixed else 'mlx' if backend == 'mlx' else BACKENDS[model]
    env = dict(os.environ, PYTHONHASHSEED=str(schedule['settings']['seed']))
    results = []
    status = out / 'status.json'
    for arm in schedule['arms']:
        state = dict(arm=arm, pid=os.getpid(), completed=len(results))
        try:
            for name, digest in schedule['source_sha256'].items():
                if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Changed study source: {name}')
            folder = out / arm
            checkpoint = None
            attempt = 0
            while (folder.exists() or folder.with_suffix('.log').exists()) and not any(folder.glob('final_*.json')):
                if (folder / 'round-state.pt').is_file():
                    checkpoint = folder / 'round-state.pt'
                if folder.exists() and not checkpoint and not paper:
                    raise RuntimeError(f'Interrupted before the first checkpoint in {folder}')
                attempt += 1
                folder = out / f'{arm}-resume-{attempt}'
            state.update(trial=folder.name)
            if mixed and not checkpoint:
                raise ValueError('Gemma MLX continuation requires a saved round')
            log = folder.with_suffix('.log')
            if not folder.exists():
                for line in (src / f'{model}.sha256').read_text().splitlines():
                    digest, name = line.split()
                    with (src / name).open('rb') as weight:
                        if hashlib.file_digest(weight, 'sha256').hexdigest() != digest:
                            raise ValueError(f'Changed model file: {name}')
                command = [sys.executable, '-B', '-u', 'swarm.py', '--config', PROFILE, '--arm', arm,
                           '--round-checkpoints', '--out', str(folder)]
                if checkpoint:
                    command.extend(['--resume-from', str(checkpoint)])
                save(status, dict(state, status='waiting_for_quiet', command=command))
                with (out / 'quiet.log').open('a') as samples:
                    print(time.ctime(), arm, file=samples, flush=True)
                    while True:
                        try:
                            quiet_start(samples)
                            break
                        except TimeoutError:
                            if not wait_for_quiet:
                                raise
                            print(time.ctime(), 'Waiting for a quiet start', file=samples, flush=True)
                with log.open('x') as stream:
                    save(status, dict(state, status='running', command=command))
                    subprocess.run(['/usr/bin/time', '-l', *command], cwd=src, env=env, check=True,
                                   stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            save(status, dict(state, status='replaying'))
            row = summarize(folder, log.read_text())
            version = AUTONOMOUS_PROTOCOLS[settings['protocol']]
            expected = (arm, version, simulator_for(version), 'principia', expected_backend,
                        settings['agents'], settings['rounds'], settings['seed'])
            actual = (row['arm'].split('_')[1], row['coordination_version'], row['simulator_version'],
                      row['mode'], row['backend'], row['agents'], row['rounds'], row['seed'])
            if actual != expected:
                raise ValueError(f'Unexpected arm or protocol in {folder}: {actual}')
            if row.get('top13_from_round', 0) != settings.get('top13_from_round', 0) or (
                    'scoring' in row and row['scoring'] != settings.get('scoring', 'eager')):
                raise ValueError(f'Unexpected update schedule in {folder}')
            if paper and settings.get('adapter_scope') == 'all' and (
                    row.get('precision') != settings['precision'] or row.get('adapter_scope') != 'all'):
                raise ValueError(f'Unexpected Qwen precision or adapter scope in {folder}')
            if checkpoint:
                row.update(last_session_seconds=row.pop('seconds'), last_session_peak_gb=row.pop('peak_process_gb'))
                del row['decisions_per_minute']
            with (folder / 'replay.log').open('a') as replay:
                subprocess.run([sys.executable, '-B', 'evidence/check_evidence.py', str(folder)],
                               cwd=src, env=env, check=True, stdout=replay, stderr=subprocess.STDOUT,
                               pass_fds=(lock.fileno(),))
            metrics = behavior(folder)
            save(folder / 'behavior.json', metrics)
            results.append(dict(row, trial=folder.name, replay_passed=True,
                                **{k: v for k, v in metrics.items() if k != 'rounds'}))
            save(out / 'summary.json', results)
            print(time.ctime(), results[-1], flush=True)
        except BaseException as exc:
            save(status, dict(state, status='stopped', error=str(exc)))
            raise
    save(status, dict(status='completed', completed=len(results)))


def run_pair(root, continue_mlx=False):
    jobs = []
    with ExitStack() as stack:
        for name, profile in PAIR:
            out = root / name
            if continue_mlx:
                src = out / 'source'
                schedule = json.loads((out / 'schedule.json').read_text())
                if name == 'qwen' and schedule['settings'].get('precision') == 'bf16':
                    profile = BF16_PROFILE
                if schedule['settings'] != tomllib.loads((ROOT / profile).read_text()):
                    raise ValueError(f'Unexpected pair profile for {name}')
                if name == 'qwen' and any(out.glob('dual*')):
                    raise ValueError('Qwen has already started')
            else:
                src = snapshot(out, profile)
            lock = stack.enter_context((out / 'lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            jobs.append((out, src, lock))
        if continue_mlx:
            out, src, lock = jobs[0]
            continuation = out / 'mlx'
            if not continuation.exists():
                snapshot(continuation, PAIR[0][1], gemma_mlx=True)
            jobs[0] = (out, continuation / 'source', lock)
        run_sequence(jobs)


def run_sequence(jobs):
    for out, _, _ in jobs:
        save(out / 'status.json', dict(status='queued', pid=os.getpid(), arm='dual'))
    for index, (out, src, lock) in enumerate(jobs):
        try:
            run_study(out, src, lock, wait_for_quiet=True)
        except BaseException:
            for pending, _, _ in jobs[index + 1:]:
                save(pending / 'status.json', dict(status='stopped', arm='dual', error='Previous study failed'))
            raise


def write_comparison(root, src):
    comparison = subprocess.check_output([sys.executable, '-B', str(src / 'compare_precision.py'), str(root)])
    (root / 'precision-comparison.md').write_bytes(comparison)


def run_paper(root, resume=False):
    jobs = []
    schedules = set()
    with ExitStack() as stack:
        for name, profile in PAPER:
            out = root / name
            if not resume:
                out.mkdir()
            lock = stack.enter_context((out / 'lock').open('r' if resume else 'a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            src = out / 'source' if resume else snapshot(out, profile)
            schedule = json.loads((out / 'schedule.json').read_text())
            settings = tomllib.loads((src / profile).read_text())
            if (schedule['settings'] != settings or settings['protocol'] != 'paper' or settings['backend'] != 'mlx'
                    or settings != tomllib.loads((src / PROFILE).read_text())):
                raise ValueError(f'Unexpected paper profile for {name}')
            schedules.add((settings.get('top13_from_round', 0), settings.get('scoring', 'eager')))
            jobs.append((out, src, lock))
        check_precision_pair(root / 'qwen', root / 'qwen-4bit/source')
        if len(schedules) != 1:
            raise ValueError('Expected matching scoring and personal update schedules')
        run_sequence(jobs)
        write_comparison(root, jobs[-1][1])


def check_precision_pair(previous, src):
    def settings(source):
        schedule = json.loads((source.parent / 'schedule.json').read_text())
        profile = tomllib.loads((source / PROFILE).read_text())
        if tuple(schedule['arms']) != ARMS or schedule['settings'] != profile:
            raise ValueError(f'Unexpected precision schedule in {source.parent}')
        return profile

    bf16, four_bit = settings(previous / 'source'), settings(src)
    if (bf16.get('precision') != 'bf16' or bf16.get('model') != 'qwen3.5-4b' or bf16.get('backend') != 'mlx'
            or bf16.get('adapter_scope') != 'all' or four_bit != dict(bf16, precision='4bit')):
        raise ValueError('Expected matched MLX Qwen BF16 and 4-bit profiles with all adapters')


def follow_qwen(out, src, lock):
    previous = out.parent / 'qwen'
    status = out / 'status.json'
    with (previous / 'lock').open('r') as predecessor:
        try:
            check_precision_pair(previous, src)
            save(status, dict(status='queued', pid=os.getpid(), arm='dual', waiting_for='qwen'))
            fcntl.flock(predecessor, fcntl.LOCK_EX)
            check_precision_pair(previous, src)
            state = json.loads((previous / 'status.json').read_text())
            if state.get('status') != 'completed' or state.get('completed') != 1:
                raise RuntimeError('BF16 study did not complete')
            row, = json.loads((previous / 'summary.json').read_text())
            if row.get('replay_passed') is not True:
                raise RuntimeError('BF16 replay did not pass')
            cfg = json.loads((previous / row['trial'] / 'config.json').read_text())
            if (cfg.get('precision'), cfg.get('adapter_scope'), cfg.get('backend')) != ('bf16', 'all', 'mlx'):
                raise ValueError('Unexpected BF16 trial configuration')
        except BaseException as exc:
            save(status, dict(status='stopped', arm='dual', error=str(exc)))
            raise
        run_study(out, src, lock, wait_for_quiet=True)


def main():
    parser = argparse.ArgumentParser(description='Run the persistent Dual study')
    sequence = parser.add_mutually_exclusive_group()
    sequence.add_argument('--pair', action='store_true', help='Run fresh Gemma and Qwen studies in order')
    sequence.add_argument('--paper', action='store_true', help='Run Gemma BF16, Qwen BF16 and Qwen 4-bit on MLX')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--out', type=Path)
    options.add_argument('--resume-paper', type=Path, metavar='ROOT', help='Resume the saved three-study sequence')
    options.add_argument('--continue-study', action='store_true', help='Use the study’s saved source after interruption')
    options.add_argument('--continue-mlx-pair', type=Path, help='Continue a saved Gemma round on MLX, then run queued Qwen')
    options.add_argument('--follow-qwen-4bit', type=Path, metavar='PAIR', help='Queue 4-bit Qwen after BF16 replay')
    args = parser.parse_args()
    if args.resume_paper:
        if args.pair or args.paper:
            parser.error('Specify the existing paper sequence directory only.')
        return run_paper(args.resume_paper.resolve(), resume=True)
    if args.paper and (args.continue_mlx_pair or args.follow_qwen_4bit or args.continue_study):
        parser.error('Use --paper with an optional --out directory.')
    if args.continue_mlx_pair:
        return run_pair(args.continue_mlx_pair.resolve(), continue_mlx=True)
    if args.follow_qwen_4bit:
        if args.pair:
            parser.error('Specify the existing pair directory only.')
        out = args.follow_qwen_4bit.resolve() / 'qwen-4bit'
        out.mkdir()
        src = snapshot(out, FOUR_BIT_PROFILE)
    elif args.continue_study:
        if args.pair:
            parser.error('Resume one saved study at a time.')
        src, out = ROOT, ROOT.parent
        if src.name != 'source' or not (out / 'schedule.json').is_file():
            parser.error('Use the saved source/study.py in the study directory.')
        if (src / PAPER[0][1]).exists() and out.name in {name for name, _ in PAPER}:
            parser.error('Use --resume-paper ROOT to resume the whole sequence.')
    else:
        prefix = 'paper' if args.paper else 'pair' if args.pair else 'persistent'
        out = (args.out or ROOT / 'results' / time.strftime(f'{prefix}-%Y%m%d-%H%M%S')).resolve()
        out.mkdir(parents=True, exist_ok=False)
        if args.paper or args.pair:
            print(time.ctime(), out, flush=True)
            return run_paper(out) if args.paper else run_pair(out)
        src = snapshot(out)
    print(time.ctime(), out, flush=True)
    with (out / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.follow_qwen_4bit or (args.continue_study and out.name == 'qwen-4bit'):
            follow_qwen(out, src, lock)
            write_comparison(out.parent, src)
            return
        run_study(out, src, lock)


if __name__ == '__main__':
    main()
