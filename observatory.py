import argparse
import base64
import fcntl
import gzip
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

from coordination import AUTONOMOUS_PROTOCOLS
from observations import adapter_layout, adapter_tree, annotate, paper_choice

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / 'evidence/paper-dual.json'


def read(path, fallback):
    return json.loads(path.read_text()) if path.is_file() else fallback


def records(path):
    if path:
        with path.open('rb') as stream:
            for line in stream:
                if line.endswith(b'\n'):
                    yield json.loads(line)


def trial_folder(root, arm, status):
    if arm == status.get('arm') and 'trial' in status:
        name = status['trial']
        if name != arm and not (name.startswith(arm + '-resume-') and name[len(arm) + 8:].isdigit()):
            raise ValueError('Unexpected trial path')
        trial = root / name
        if any(trial.glob('live_status_*.json')) or trial.name == arm:
            return trial
    attempts = [d for d in root.glob(arm + '-resume-*')
                if d.is_dir() and d.name.split('-')[-1].isdigit() and any(d.glob('live_status_*.json'))]
    return max(attempts, default=root / arm, key=lambda d: int(d.name.split('-')[-1]))


def arm_data(folder, settings, current):
    cfg = read(folder / 'config.json', {})
    if cfg and any(cfg.get(k) != settings.get(k) for k in ('precision', 'adapter_scope')):
        raise ValueError('Adapter configuration does not match the schedule')
    result = read(folder / f"live_status_{cfg.get('arm')}.json", {})
    timeline = result.get('timeline', [])
    wave, size = settings['wave'], settings['agents']
    data = []
    waves = size // wave
    path = folder / 'decisions.jsonl'
    entries = path.read_bytes().splitlines()[:size * len(timeline)] if path.is_file() else []
    for line in entries:
        entry = json.loads(line)
        if entry['tick'] != len(data) // wave + 1:
            raise ValueError('Decision order does not match the schedule')
        data.append([entry['player'], entry['status'], entry['completion'], entry['pde'], entry['reward']])
        if settings['protocol'] == 'paper':
            data[-1].extend([entry['tick'], paper_choice(entry['choice'], entry['action'])])
    if len(data) != size * len(timeline):
        raise ValueError('Waiting for the full decision log')
    rounds = [dict(elapsed=s['elapsed_sec'], updated=s['personal_updates'], checks=s['verification'],
                   zones=s['unlocked_zones'], crossed=s.get('convocation', {}).get('apprentices_crossed', 0),
                   shared=s['lora_phylogeny']['trunk_frob'], tokens=s['total_tokens_generated'],
                   meeting=bool(s.get('convocation')))
              for s in timeline]
    issue = None
    try:
        annotate(rounds, entries, cfg, settings)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
        issue = str(exc)
        print('Observation replay unavailable', issue, flush=True)
    tree = None
    if not issue and rounds:
        try:
            tree = adapter_tree(folder / 'round-state.pt', cfg, timeline, entries)
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            print('Adapter tree unavailable', exc, flush=True)
    samples = []
    if current:
        for event in records(next(folder.glob('llm_generations_*.jsonl'), None)):
            if event['tick'] > waves * len(rounds):
                samples.append([event['player'], event['outcome'], event['raw_completion'], None, None, event['tick']])
    tick = samples[-1][-1] if samples else waves * len(rounds)
    return dict(rounds=rounds, rows=data, samples=samples, tick=tick, issue=issue, tree=tree,
                finished=result.get('status') == 'completed', trial=folder.name)


def worker_holds_lock(root):
    try:
        with (root / 'lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def replay_evidence(root, folder, campaign):
    check = read(ROOT / 'evidence/paper-replay-r11.json', {})
    if root.name != check.get('run') or len(campaign['rows']) < check['decisions']:
        return None
    digest = hashlib.sha256()
    with (folder / 'decisions.jsonl').open('rb') as stream:
        for _ in range(check['decisions']):
            digest.update(stream.readline())
    return check if check['sha256'] == digest.hexdigest() else None


def collect(root):
    schedule = read(root / 'schedule.json', {})
    settings = schedule['settings']
    if 'dual' not in schedule['arms'] or settings['protocol'] not in AUTONOMOUS_PROTOCOLS:
        raise ValueError('Expected a persistent study')
    precision, projections = adapter_layout(settings['model'], settings)
    status = read(root / 'status.json', {})
    completed = [row['trial'] for row in read(root / 'summary.json', []) if row.get('replay_passed')]
    folder = trial_folder(root, 'dual', status)
    current = status.get('arm', 'dual') == 'dual'
    campaign = arm_data(folder, settings, current)
    phase = status.get('status', 'starting')
    if not current:
        phase = 'completed' if campaign['finished'] and folder.name in completed else 'inactive'
    if phase not in ('stopped', 'completed') and status.get('pid'):
        try:
            os.kill(status['pid'], 0)
        except ProcessLookupError:
            phase = 'detached' if worker_holds_lock(root) else 'interrupted'
    audit = None if settings['protocol'] == 'paper' else replay_evidence(root, folder, campaign)
    return dict(audit=audit, study=root.name, model=settings['model'], protocol=settings['protocol'],
                top13_from_round=settings.get('top13_from_round', 0),
                precision=precision, projections=projections, seed=settings['seed'], size=settings['agents'],
                wave=settings['wave'], budget=settings['rounds'], campaign=campaign, paper=read(PAPER, {}),
                phase=phase, replayed=folder.name in completed, updated=int(time.time()))


def packed(data):
    raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    return base64.b64encode(gzip.compress(raw, compresslevel=2, mtime=0)).decode()


def document(payload, mode):
    source = (ROOT / 'docs/observatory.html').read_text()
    for name in ('stellar-dust', 'magma-rift'):
        art = (ROOT / f'docs/images/{name}.webp').read_bytes()
        source = source.replace(f'images/{name}.webp', 'data:image/webp;base64,' + base64.b64encode(art).decode())
    return source.replace('"__MODE__"', json.dumps(mode)).replace('"__SNAPSHOT__"', json.dumps(payload))


def write(path, content):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(content)
    tmp.replace(path)


def signature(root):
    paths = [root / 'status.json', root / 'summary.json']
    for pattern in ('*/live_status_*.json', '*/llm_generations_*.jsonl', '*/round-state.pt'):
        paths.extend(sorted(root.glob(pattern)))
    return [(p.name, p.stat().st_mtime_ns) for p in paths if p.is_file()]


def publish(root, out, mode):
    out.mkdir(parents=True, exist_ok=True)
    previous, checked = None, 0
    while True:
        stamp = signature(root)
        if stamp != previous or time.monotonic() - checked > 90:
            try:
                data = collect(root)
            except (OSError, ValueError) as exc:
                if mode != 'watch' or previous is None:
                    raise
                print(time.ctime(), exc, flush=True)
            else:
                payload = packed(data)
                if mode == 'watch':
                    write(out / 'telemetry.js', f'window.receiveStudy("{payload}");\n')
                if previous is None or data['phase'] == 'completed':
                    write(out / 'index.html', document(payload, mode))
                    print(out / 'index.html', flush=True)
                previous, checked = stamp, time.monotonic()
                if mode != 'watch' or data['phase'] in ('completed', 'stopped', 'interrupted'):
                    return
        time.sleep(8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Read a local Lumina Noctis study and build a browser dashboard')
    parser.add_argument('study', type=Path)
    parser.add_argument('--out', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--watch', action='store_true')
    modes.add_argument('--embed', action='store_true')
    args = parser.parse_args()
    root = args.study.resolve()
    mode = 'watch' if args.watch else 'embed' if args.embed else 'snapshot'
    out = (args.out or ROOT / 'results' / f'{root.name}-{mode}').resolve()
    if not (root / 'schedule.json').is_file() or root == out or root in out.parents:
        parser.error('Select a study directory and a separate output directory.')
    publish(root, out, mode)
