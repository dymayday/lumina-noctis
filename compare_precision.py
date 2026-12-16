import argparse
import json
from collections import Counter
from pathlib import Path


def read_run(root, name):
    study = root / name
    row, = json.loads((study / 'summary.json').read_text())
    folder = study / row['trial']
    cfg = json.loads((folder / 'config.json').read_text())
    report = json.loads((folder / f"final_{cfg['arm']}.json").read_text())
    history = [json.loads(line) for line in (folder / 'decisions.jsonl').read_text().splitlines()]
    if (row['replay_passed'] is not True or report['status'] != 'completed'
            or cfg.get('backend') != 'mlx' or cfg['arm'] != '1_dual_lora_lean'
            or len(history) != cfg['total_ticks'] * cfg['players_per_wave']
            or len(report['timeline']) * cfg['n_players'] != len(history)):
        raise ValueError(f'Incomplete MLX comparison evidence for {name}')
    switch = cfg.get('top13_from_round', 0)
    if switch:
        for i, step in enumerate(report['timeline'], 1):
            limit = 13 if i >= switch else 12
            if step.get('update_limit', 12) != limit or len(step['personal_updates']) > limit:
                raise ValueError(f'Unexpected personal update limit for {name} in round {i}')
    return cfg, report, history, row


def metrics(run, start):
    cfg, report, history, row = run
    timeline = report['timeline']
    decisions = history[start * cfg['n_players']:]
    counts = Counter(r['status'] for r in decisions)
    previous = timeline[start - 1] if start else {}
    elapsed = timeline[-1]['elapsed_sec'] - previous.get('elapsed_sec', 0)
    result = {
        'Decisions': len(decisions),
        'Invalid JSON': counts['invalid_json'],
        'Integer syntax failures': counts['invalid_lean_syntax'],
        'Real syntax failures': counts['invalid_formula_syntax'],
        'Physics simulations': sum(r['pde'] is not None for r in decisions),
        'Accepted designs': counts['breakthrough_accepted'],
        'Novel discoveries': timeline[-1]['novel_u_perp_discoveries'] - previous.get('novel_u_perp_discoveries', 0),
        'Agents updated directly': len({p for step in timeline[start:] for p in step['personal_updates']}),
        'Elapsed minutes': round(elapsed / 60, 2),
        'Decisions per minute': round(len(decisions) * 60 / elapsed, 3),
    }
    if not start:
        result['Unpadded generated tokens'] = report['unpadded_tokens']
        result['Peak process memory (GB)'] = row.get('peak_process_gb')
    return result


def compare(root):
    gemma, bf16, four = [read_run(root, name) for name in ('gemma', 'qwen', 'qwen-4bit')]
    baseline = bf16[0]
    if (baseline.get('precision') != 'bf16' or four[0].get('precision') != '4bit'
            or baseline.get('adapter_scope') != 'all'
            or any(r[1]['adapter_projections'] != 176 for r in (bf16, four))
            or gemma[1]['adapter_projections'] != 258):
        raise ValueError('Expected all-layer Gemma BF16 and Qwen BF16 and 4-bit')
    ignored = {'work_dir', 'hf_model_id', 'precision'}
    if any(baseline.get(k) != four[0].get(k) for k in (baseline.keys() | four[0].keys()) - ignored):
        raise ValueError('Qwen controls differ')
    shared = ('mode', 'communities', 'burn_library_at_tick',
              'n_players', 'players_per_wave', 'total_ticks', 'day_ticks', 'convocation_ticks', 'max_new_tokens',
              'temperature', 'lr_personal', 'lr_trunk', 'kl_beta', 'k_ref', 'seed', 'r_pers', 'trunk_keep_rank',
              'simulator_version', 'coordination_version', 'scoring')
    switch = baseline.get('top13_from_round', 0)
    if (any(gemma[0][k] != baseline[k] for k in shared) or gemma[0]['generation_batch_size'] != baseline['batch_size']
            or gemma[0].get('top13_from_round', 0) != switch):
        raise ValueError('Campaign schedules or training settings differ')
    rounds = len(bf16[1]['timeline'])
    recovery = gemma[1].get('recovery')
    if recovery and recovery.get('previous_backend') == 'mps':
        start, remainder = divmod(recovery['transition_tick'], baseline['day_ticks'])
        if remainder or not 0 < start < rounds:
            raise ValueError('Gemma transition must be on a completed round boundary')
        window = f'Gemma carries forward {start} MPS rounds. The BF16 comparison measures the following MLX rounds only.'
    else:
        if gemma[3].get('backend') != 'mlx' or gemma[1].get('backend') != 'mlx':
            raise ValueError('Expected an MLX Gemma campaign or a recorded MPS transition')
        start = 0
        window = f'All three studies ran on MLX for rounds 1–{rounds}.'
    sections = [
        (f'BF16 on MLX · rounds {start + 1}–{rounds}', 'Gemma 4 E4B', 'Qwen3.5-4B', gemma, bf16, start),
        (f'Qwen3.5-4B on MLX · rounds 1–{rounds}', 'BF16', '4-bit', bf16, four, 0),
    ]
    lines = ['# Dual campaign comparison', '',
             f"Seed {baseline['seed']}. All three studies passed world replay. Deltas use the right column minus the left.",
             '', window,
             'The models use different tokenizers and architectures. Gemma adapts 258 projections and Qwen adapts 176.',
             'Within Qwen the frozen backbone precision changes. Later prompts can diverge as agents make different choices.',
             'Elapsed time uses round timestamps. Peak memory is omitted for resumed studies.']
    if switch:
        lines.append(f'All three studies raise the personal update cap from 12 to 13 in round {switch}. '
                     'This changes the published training rule.')
    mixed_scoring = recovery and recovery.get('previous_scoring', gemma[0]['scoring']) != gemma[0]['scoring']
    if mixed_scoring:
        lines.append(f"Gemma switched from {recovery['previous_scoring']} to {gemma[0]['scoring']} scoring after "
                     f"tick {recovery['transition_tick']}. Both Qwen runs used {baseline['scoring']} scoring from "
                     "round 1. The BF16 timing comparison is omitted.")
    for title, left, right, a, b, first in sections:
        x, y = metrics(a, first), metrics(b, first)
        lines.extend(['', f'## {title}', '', f'| Metric | {left} | {right} | Delta |', '|---|---:|---:|---:|'])
        for key in x:
            if mixed_scoring and a is gemma and key in ('Elapsed minutes', 'Decisions per minute'):
                continue
            if x[key] is not None and y[key] is not None:
                lines.append(f'| {key} | {x[key]} | {y[key]} | {round(y[key] - x[key], 3):+} |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare three replayed MLX studies')
    parser.add_argument('root', type=Path)
    print(compare(parser.parse_args().root), end='')
