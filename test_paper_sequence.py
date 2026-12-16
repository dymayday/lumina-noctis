import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import study
from compare_precision import compare


def finish_trial(folder, settings, stream):
    folder.mkdir()
    gemma = settings['model'] == 'gemma'
    n, wave, rounds = settings['agents'], settings['wave'], settings['rounds']
    ticks = n // wave
    cfg = dict(arm='1_dual_lora_lean', mode='principia', seed=settings['seed'], communities=1,
               backend='mlx', device='cpu', burn_library_at_tick=None, n_players=n, players_per_wave=wave, total_ticks=ticks * rounds,
               day_ticks=ticks, convocation_ticks=ticks * 2, max_new_tokens=512, simulator_version=1,
               coordination_version=7, scoring='eager', temperature=.75, lr_personal=.0003, lr_trunk=.0004,
               kl_beta=.02, k_ref=16, r_pers=8, trunk_keep_rank=24)
    if gemma:
        cfg.update(generation_batch_size=4)
    else:
        cfg.update(precision=settings['precision'], adapter_scope='all', batch_size=settings['batch'])
    study.save(folder / 'config.json', cfg)
    timeline = [dict(verification={}, personal_updates=[], lora_phylogeny=dict(trunk_frob=0),
                     novel_u_perp_discoveries=0, elapsed_sec=10 * (i + 1)) for i in range(rounds)]
    report = dict(status='completed', backend='mlx', adapter_projections=258 if gemma else 176,
                  timeline=timeline, player_phenotypes=[dict(player_id=i) for i in range(n)],
                  final_summary=timeline[-1], final_lora_phylogeny=timeline[-1]['lora_phylogeny'], unpadded_tokens=5)
    study.save(folder / f"final_{cfg['arm']}.json", report)
    decisions = [dict(player=i, completion='text before {"action":"formalize_wild"}', status='ok',
                      action='formalize_wild' if i else None, pde=None) for i in range(n)]
    (folder / 'decisions.jsonl').write_text((''.join(json.dumps(d) + '\n' for d in decisions)) * rounds)
    print('100.0 real\n100 peak memory footprint', file=stream)


class PaperSequenceTest(unittest.TestCase):
    def test_scoring_change_omits_only_unmatched_timings_and_checks_update_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, profile in study.PAPER:
                settings = tomllib.loads((study.ROOT / profile).read_text())
                folder = root / name / 'dual'
                folder.parent.mkdir()
                finish_trial(folder, dict(settings, agents=16, rounds=3), StringIO())
                cfg = json.loads((folder / 'config.json').read_text())
                study.save(folder / 'config.json', dict(cfg, scoring='selected', top13_from_round=2))
                final = folder / f"final_{cfg['arm']}.json"
                report = json.loads(final.read_text())
                if name == 'gemma':
                    report['recovery'] = dict(previous_scoring='eager', transition_tick=1)
                for step in report['timeline'][1:]:
                    step['update_limit'] = 13
                study.save(final, report)
                study.save(folder.parent / 'summary.json', [dict(trial='dual', replay_passed=True, backend='mlx')])
            models, precisions = compare(root).split('## Qwen3.5-4B on MLX')
            self.assertNotIn('Elapsed minutes', models)
            self.assertIn('Elapsed minutes', precisions)
            report['timeline'][0]['update_limit'] = 13
            study.save(final, report)
            with self.assertRaisesRegex(ValueError, 'update limit'):
                compare(root)

    def test_replay_gates_handoffs_and_resume_uses_saved_sources(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            source, root = Path(tmp) / 'repo', Path(tmp).resolve() / 'sequence'
            (source / 'reference/Principia').mkdir(parents=True)
            for name in (*study.FILES, *(path for _, path in study.PAPER)):
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(study.ROOT / name, source / name)
            for name in ('gemma', 'qwen3.5-4b', 'qwen3.5-4b-bf16', 'reference'):
                (source / f'{name}.sha256').write_text('')
            events = []
            run = subprocess.run

            def invoke(command, **kwargs):
                if 'cwd' not in kwargs:
                    return run(command, **kwargs)
                src = kwargs['cwd']
                name = src.parent.name
                for job, _ in study.PAPER:
                    self.assertTrue((root / job / 'schedule.json').is_file())
                    with (root / job / 'lock').open() as lock, self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if 'swarm.py' in command:
                    events.append(('run', name))
                    folder = Path(command[command.index('--out') + 1])
                    if name == 'qwen-4bit':
                        self.assertEqual(command[-2:], ['--resume-from', str(root / name / 'dual/round-state.pt')])
                    else:
                        self.assertNotIn('--resume-from', command)
                    settings = tomllib.loads((src / study.PROFILE).read_text())
                    finish_trial(folder, settings, kwargs['stdout'])
                else:
                    self.assertIn('evidence/check_evidence.py', command)
                    self.assertTrue(kwargs['check'])
                    events.append(('replay', name))
                    if len(events) == 2:
                        raise subprocess.CalledProcessError(1, command)

            with (patch.object(study, 'ROOT', source), patch.object(subprocess, 'run', invoke),
                  patch.object(study, 'quiet_start')):
                with patch.object(sys, 'argv', ['study.py', '--paper', '--out', str(root)]):
                    with self.assertRaises(subprocess.CalledProcessError):
                        study.main()
                self.assertEqual(events, [('run', 'gemma'), ('replay', 'gemma')])
                shutil.rmtree(source)
                (root / 'qwen/dual').mkdir()
                (root / 'qwen-4bit/dual').mkdir()
                (root / 'qwen-4bit/dual/round-state.pt').touch()
                with patch.object(sys, 'argv', ['study.py', '--resume-paper', str(root)]):
                    study.main()
            self.assertEqual(events[2:], [('replay', 'gemma'), ('run', 'qwen'), ('replay', 'qwen'),
                                          ('run', 'qwen-4bit'), ('replay', 'qwen-4bit')])
            self.assertTrue((root / 'qwen/dual-resume-1/behavior.json').exists())
            metrics = json.loads((root / 'gemma/dual/behavior.json').read_text())
            self.assertEqual(metrics['rounds'][0]['actions'], {'formalize_wild': 255, 'unclassified': 1})
            comparison = (root / 'precision-comparison.md').read_text()
            self.assertIn('BF16 on MLX · rounds 1–32', comparison)
            self.assertNotIn('MPS', comparison)
            final = root / 'gemma/dual/final_1_dual_lora_lean.json'
            report = json.loads(final.read_text())
            report.update(backend='mixed', recovery=dict(previous_backend='mps', transition_tick=48))
            study.save(final, report)
            self.assertIn('BF16 on MLX · rounds 4–32', compare(root))
