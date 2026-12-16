# Apple Silicon launcher adapted from PRINCIPIA real_gemma4_runner.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from prepare_simulator import simulator_path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / '.local'
sys.path.insert(0, str(ROOT / 'reference' / 'Principia'))
sys.path.insert(0, str(simulator_path()))
os.environ['PATH'] = str(LOCAL / 'lean' / 'bin') + os.pathsep + os.environ['PATH']
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import torch
from principia.evolution import real_gemma4_runner as engine
from principia.formal import lean_verifier
from principia.world.archipelago import PrincipiaWorld as ReleasedWorld
from local_world.archipelago import PrincipiaWorld
from local_world.continuum_pde import CHALLENGE_SOLVERS
from integrity import SIMULATOR_VERSION
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
from communities import DEFAULT_GUILDS, ROLES, scientific_prompt
from coordination import (AUTONOMOUS_PROTOCOLS, COORDINATION_VERSION, GUIDED_VERSION, PROTOCOLS,
                          ResearchBoard, missing_choice, paper_action, parse_submission, simulator_for, validation_feedback)

ARMS = {'dual': '1_dual_lora_lean', 'personal': '5_personal_loras_only', 'frozen': '3_frozen_rag'}
MODELS = {
    'gemma': LOCAL / 'gemma',
    'qwen3.5-4b': LOCAL / 'mlx/Qwen3.5-4B-MLX-4bit',
    'qwen3.5-9b': LOCAL / 'mlx/Qwen3.5-9B-MLX-4bit',
}


LEAN = LOCAL / 'lean/bin/lean'
LAKE = LOCAL / 'lean/bin/lake'
lean_verifier.find_lean_binaries = lambda: (str(LEAN), str(LAKE))


@dataclass
class LocalConfig(engine.RealGemmaRunConfig):
    simulator_version: int = SIMULATOR_VERSION
    coordination_version: int = COORDINATION_VERSION
    device: str = 'mps'
    hf_model_id: str = str(LOCAL / 'gemma')
    threads: int = 4
    k_ref: int = 16
    kl_beta: float = 0.02
    temperature: float = 0.75
    lr_personal: float = 3e-4
    lr_trunk: float = 4e-4
    scoring: str = 'eager'
    mode: str = 'principia'
    communities: int = 1
    exchange_every: int = 2
    guilds: tuple[str, ...] = ()


@dataclass
class LargeGemmaConfig(LocalConfig):
    generation_batch_size: int = 4
    personal_storage: str = 'bfloat16'


@dataclass
class MLXGemmaConfig(LargeGemmaConfig):
    device: str = 'cpu'
    backend: str = 'mlx'
    top13_from_round: int = 0


@dataclass
class QwenConfig(LocalConfig):
    hf_model_id: str = str(MODELS['qwen3.5-4b'])
    device: str = 'cpu'
    backend: str = 'auto'
    omlx_port: int = 8000
    batch_size: int = 1
    scoring: str = 'selected'
    score_cache: str = 'off'
    lean_filenames: str = 'raw'
    mlx_cache_mib: int = 512


@dataclass
class FullQwenConfig(QwenConfig):
    adapter_scope: str = 'all'
    precision: str = '4bit'
    scoring: str = 'eager'
    top_k: int = 64
    top13_from_round: int = 0

    @property
    def generation_batch_size(self):
        return self.batch_size


class HostLookup(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, ids):
        return self.table(ids.cpu()).to(ids.device)


def load_model(model_id, dev):
    if dev.type != 'mps':
        raise RuntimeError('Apple Metal (MPS) is required for this launcher.')
    tok = AutoTokenizer.from_pretrained(model_id, padding_side='left')
    model, info = Gemma4ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, output_loading_info=True,
    )
    if info['missing_keys'] or info['mismatched_keys']:
        raise RuntimeError(f'Incomplete Gemma weights: {info}')
    model.requires_grad_(False).eval()
    model.model.vision_tower = None
    model.model.audio_tower = None
    text = model.model.language_model
    table = text.embed_tokens_per_layer
    text.embed_tokens_per_layer = None
    model.to(dev)
    text.embed_tokens_per_layer = HostLookup(table)
    return model, tok


def approved_repair(action):
    patches = action.get('proof_patches', {})
    return 'helper_lemmas' not in action and isinstance(patches, dict) and all(
        slot == 'behavioral' and tactic in ('decide', 'omega') for slot, tactic in patches.items()
    )


def approved(action):
    if not approved_repair(action) or 'map_name' in action or 'name' in action:
        return False
    if 'target_challenge' in action and action['target_challenge'] not in tuple(CHALLENGE_SOLVERS):
        return False
    params = action.get('params', {})
    if not isinstance(params, dict):
        return False
    for key in ('fiber_angle_deg', 'endo_flux_gain', 'bragg_pairs', 'shunt_q', 'coupling_gain'):
        for obj in (params, action):
            if key in obj and (type(obj[key]) not in (float, int) or not -1e6 < obj[key] < 1e6):
                return False
    return True


class LocalActions:
    parse_decision = staticmethod(engine.extract_first_json_object)

    def execute_player_decision(self, player, decision):
        outcome = self.apply_action(player, decision)
        player.last_rollout = outcome
        print(f'Tick {self.tick} {player.player_id}: {outcome["status"]}', flush=True)
        return outcome

    def reject(self, player, status):
        player.direct_reward_day -= 0.08
        player.cumulative_reward -= 0.08
        return {'status': status}

    def apply_action(self, player, decision):
        if not approved(decision):
            return self.reject(player, 'unsupported_local_input')
        return self.run_choice(player, decision)

    def run_choice(self, player, decision):
        return super().execute_player_decision(player, decision)


class PaperWorld(LocalActions, ReleasedWorld):
    @staticmethod
    def parse_decision(text):
        decision = engine.extract_first_json_object(text)
        try:
            json.dumps(decision, allow_nan=False)
        except ValueError:
            return None
        return decision

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.verification = {kind: dict(checks=0, passes=0) for kind in ('seed', 'proposal', 'repair')}

    def apply_action(self, player, decision):
        action = paper_action(decision)
        if action == 'repair_lean_proof' and self.proof_repair_queue and not approved_repair(decision):
            return self.reject(player, 'unsupported_local_input')
        if action == 'propose_composition':
            target = str(decision.get('target_challenge', 'zone2_magma_rift')).split()
            if not target or target[0] not in CHALLENGE_SOLVERS:
                return self.reject(player, 'unsupported_local_input')
            name = str(decision.get('map_name', ''))
            if any(c in name for c in ('"', '\\', '\n', '\r')):
                return self.reject(player, 'unsupported_local_input')
            try:
                gain = float(decision.get('coupling_gain', 1))
            except (TypeError, ValueError, OverflowError):
                return self.reject(player, 'unsupported_local_input')
            if not math.isfinite(gain):
                return self.reject(player, 'unsupported_local_input')
            params = decision.get('params')
            if not isinstance(params, dict):
                params = {}
            for key in ('fiber_angle_deg', 'endo_flux_gain', 'bragg_pairs', 'shunt_q'):
                try:
                    value = float(params.get(key, decision.get(key, 0)))
                except (TypeError, ValueError, OverflowError):
                    continue
                if not -1e6 < value < 1e6:
                    return self.reject(player, 'unsupported_local_input')
        checks, passes = self.total_lean_checks, self.total_lean_passes
        result = self.run_choice(player, decision)
        if self.total_lean_checks != checks:
            kind = {'formalize_wild': 'seed', 'repair_lean_proof': 'repair', 'propose_composition': 'proposal'}[action]
            self.verification[kind]['checks'] += self.total_lean_checks - checks
            self.verification[kind]['passes'] += self.total_lean_passes - passes
        return result

    def snapshot_summary(self):
        return dict(super().snapshot_summary(), verification={k: v.copy() for k, v in self.verification.items()})


class SimulatorV2World(LocalActions, PrincipiaWorld):
    pass


class ExplicitWorld(SimulatorV2World):
    def apply_action(self, player, decision):
        if not approved(decision):
            return self.reject(player, 'unsupported_local_input')
        rejection = missing_choice(self, player, decision)
        if rejection:
            return self.reject(player, rejection)
        return self.run_choice(player, decision)


class AutonomousWorld(ExplicitWorld):
    preserve_parent_order = True
    parse_decision = staticmethod(parse_submission)

    def apply_action(self, player, decision):
        previous = len(player.notebook)
        action = decision.get('action')
        if action == 'repair_lean_proof' and not decision.get('proof_patches'):
            outcome = self.reject(player, 'missing_proof_patch')
        elif action == 'propose_composition' and any(
                not isinstance(decision.get(key), str) or '[' in decision[key] or decision[key] != decision[key].strip()
                for key in ('recipient_id', 'donor_id')):
            outcome = self.reject(player, 'invalid_parent_id')
        else:
            outcome = super().apply_action(player, decision)
        observation = outcome['status']
        if 'pde' in outcome:
            result = outcome['pde']
            observation += f" predicted={result['predicted_metric']} measured={result['simulated_pde_metric']}"
        player.notebook[previous:] = [f"{observation} {json.dumps(decision, separators=(',', ':'))}"]
        return outcome


class SyntaxWorld(AutonomousWorld):
    def apply_action(self, player, decision):
        outcome = super().apply_action(player, decision)
        feedback = validation_feedback(outcome, decision)
        if feedback:
            player.notebook[-1] += f' {feedback}'
        return outcome


class LocalWorld(ExplicitWorld):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.research = ResearchBoard()

    def burn_academy_library_(self):
        self.research.notes.clear()
        return super().burn_academy_library_()

    def run_choice(self, player, decision):
        outcome = super().run_choice(player, decision)
        if (decision['action'] == 'propose_composition'
                and str(decision.get('recipient_id')) in self.registry
                and str(decision.get('donor_id')) in self.registry):
            self.research.notes[decision['target_challenge']].record(decision, outcome['status'])
        return outcome

    def _run_pde_and_register(self, player, comp, lean_hash, cert_code, target_challenge):
        result = super()._run_pde_and_register(player, comp, lean_hash, cert_code, target_challenge)
        self.research.notes[target_challenge].trial(comp, result)
        return result


def world_class(version):
    if version == PROTOCOLS['paper']:
        return PaperWorld
    if version in (PROTOCOLS['syntax'], PROTOCOLS['queue']):
        return SyntaxWorld
    if version == PROTOCOLS['neutral']:
        return AutonomousWorld
    if version in (1, 2, GUIDED_VERSION):
        return LocalWorld
    raise ValueError('Unsupported coordination version')


class LocalRun(engine.RealGemma4PrincipiaRunner):
    def run(self, checkpoint=None):
        from campaign import run_campaign

        result = run_campaign(self, checkpoint)
        engine._atomic_write_json(self.work_dir / f'final_{self.cfg.arm}.json', result)
        return result

    def release_wave_memory(self):
        if self.dev.type == 'mps':
            torch.mps.synchronize()
            gc.collect()
            before = torch.mps.driver_allocated_memory()
            torch.mps.empty_cache()
            if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 2**30:
                torch.mps.synchronize()
                gc.collect()
                torch.mps.empty_cache()
            print(f'Metal tick={self.world.tick} active={torch.mps.current_allocated_memory()/2**30:.2f} '
                  f'driver_before={before/2**30:.2f} driver_after={torch.mps.driver_allocated_memory()/2**30:.2f} GiB',
                  flush=True)

    def _compute_completion_logprobs(self, prompt_texts, completion_texts, player_ids_t):
        if self.dev.type == 'mps':
            torch.mps.synchronize()
            torch.mps.empty_cache()
        return super()._compute_completion_logprobs(prompt_texts, completion_texts, player_ids_t)

    def _capture_ref_subspace(self):
        if len(self.lora_modules) != 258:
            raise RuntimeError(f'Expected 258 wrapped projections, got {len(self.lora_modules)}')
        if isinstance(self.cfg, LargeGemmaConfig):
            for module in self.lora_modules:
                module.B_pers = torch.nn.Parameter(module.B_pers.detach().to(torch.bfloat16), requires_grad=False)
            self.release_wave_memory()
        print('Capturing reference activations on 258 projections', flush=True)
        prompts = [self._format_chat_prompt(scientific_prompt(self.world, player, self.cfg.coordination_version))
                   for player in self.world.players[:4]]
        inputs = self.tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=384)
        for module in self.lora_modules:
            module.capturing_ref_cov = True
        with torch.no_grad():
            self.model(**inputs.to(self.dev))
        for module in self.lora_modules:
            module.capturing_ref_cov = False
            module.finalize_ref_subspace_(k_ref=self.cfg.k_ref)
            if module.V_in_ref.shape[1] != self.cfg.k_ref:
                raise RuntimeError('Incomplete reference subspace')
        torch.manual_seed(self.cfg.seed)
        torch.mps.empty_cache()

    def step_real_token_grpo_(self, rollouts):
        with (self.work_dir / 'decisions.jsonl').open('a') as f:
            for i, r in enumerate(rollouts):
                player = r['player']
                outcome = player.last_rollout if r['valid_json'] else {'status': 'invalid_json'}
                record = {
                    'tick': self.world.tick - self.cfg.day_ticks + 1 + i // self.cfg.players_per_wave,
                    'player': player.player_id, 'reward': r['step_reward'],
                    'completion': r.raw_text if self.cfg.coordination_version in AUTONOMOUS_PROTOCOLS.values() else r['completion'],
                    'status': outcome['status'], 'pde': outcome.get('pde'),
                }
                if self.cfg.coordination_version == PROTOCOLS['paper']:
                    record.update(choice=r['choice'], action=paper_action(r['choice']))
                if self.cfg.mode != 'principia':
                    record.update(community=r['community'], guild=r['guild'])
                print(json.dumps(record, allow_nan=False), file=f)
        groups = [[] for _ in range(self.cfg.communities)]
        for row in rollouts:
            groups[row['player'].player_idx % self.cfg.communities].append(row)
        switch = getattr(self.cfg, 'top13_from_round', 0)
        trainer = engine.RealGemma4PrincipiaRunner
        if switch and len(self.timeline) + 1 >= switch:
            from local_world.trainer import RealGemma4PrincipiaRunner as trainer

        loss = sum(trainer.step_real_token_grpo_(self, group) for group in groups) / len(groups)
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite GRPO loss')
        self.release_wave_memory()
        return loss


class MLXRun(LocalRun):
    def __init__(self, cfg, policy):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.dev = torch.device(cfg.device)
        self.work_dir = Path(cfg.work_dir)
        self.world = world_class(cfg.coordination_version)(
            n_players=cfg.n_players, seed=cfg.seed, require_lean_verification=True, strict_llm_authoring=True,
        )
        self.model = policy(cfg)
        self.tok = self.model.tok
        self.lora_modules = self.model.adapters
        self._configure_arm_flags()
        self.canon_text_pairs = []
        self._last_distilled_canon_len = 0
        self.timeline = []
        self.total_tokens_generated = self.valid_json_count = self.total_decisions = 0

    def _compute_completion_logprobs(self, prompt_texts, completion_texts, player_ids_t):
        return torch.stack([
            self.model.logprob(prompt, text, None if player_ids_t is None else player_ids_t[i].item(), i)
            for i, (prompt, text) in enumerate(zip(prompt_texts, completion_texts, strict=True))
        ])


class QwenRun(MLXRun):
    def __init__(self, cfg):
        if isinstance(cfg, FullQwenConfig):
            from gemma_mlx import FullQwenPolicy

            super().__init__(cfg, FullQwenPolicy)
        else:
            from qwen_mlx import QwenPolicy

            super().__init__(cfg, QwenPolicy)
        self.model.capture([self.model.format_prompt(scientific_prompt(self.world, p, cfg.coordination_version))
                            for p in self.world.players[:4]])

    def _format_chat_prompt(self, raw_prompt):
        return self.model.format_prompt(raw_prompt)

    def step_real_token_grpo_(self, rollouts):
        if self.cfg.score_cache == 'off':
            return super().step_real_token_grpo_(rollouts)
        try:
            return super().step_real_token_grpo_(rollouts)
        finally:
            self.model.reference_inputs.clear()

    def run(self, checkpoint=None):
        from campaign import run_campaign

        result = run_campaign(self, checkpoint)
        backend = 'mixed' if 0 < self.model.served < self.total_decisions else self.model.backend
        weights = hashlib.sha256()
        for module in self.lora_modules:
            weights.update(module.B_pers.detach().view(torch.uint8).numpy())
        result.update(backend=backend, omlx_decisions=self.model.served,
                      score_cache=self.cfg.score_cache, score_cache_hits=self.model.cache_hits,
                      prompt_ids_sha256=self.model.prompt_digest.hexdigest(),
                      personal_b_sha256=weights.hexdigest() if self.lora_modules else None,
                      adapter_projections=len(self.lora_modules))
        engine._atomic_write_json(self.work_dir / f'final_{self.cfg.arm}.json', result)
        return result


def batch_limit(model, wave, working_set):
    gib = working_set / (1024 ** 3)
    if model == 'qwen3.5-9b':
        gib *= 0.6
    width = 16 if gib >= 72 else 8 if gib >= 40 else 4 if gib >= 22 else 1
    return min(width, wave)


def parse_run(argv):
    source = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    source.add_argument('--config', type=Path, help='TOML run settings. CLI values override the file.')
    initial, _ = source.parse_known_args(argv)
    parser = argparse.ArgumentParser(description='Live PRINCIPIA campaign on Apple Silicon',
                                     parents=[source], allow_abbrev=False)
    parser.add_argument('--model', choices=MODELS, default='gemma')
    parser.add_argument('--adapter-scope', choices=('all',), help='Train corresponding projections across Qwen3.5-4B')
    parser.add_argument('--precision', choices=('bf16', '4bit'), help='Backbone precision for all-layer Qwen3.5-4B')
    parser.add_argument('--backend', choices=('auto', 'mlx', 'omlx'), default='auto')
    parser.add_argument('--omlx-port', type=int, default=8000)
    parser.add_argument('--arm', choices=ARMS, default='dual')
    parser.add_argument('--protocol', choices=PROTOCOLS, help='Released rules by default in single-world mode.')
    parser.add_argument('--mode', choices=('principia', 'archipelago', 'guilds'), default='principia')
    parser.add_argument('--communities', type=int, help='Equal groups of at least two agents')
    parser.add_argument('--exchange-every', type=int, help='Rounds between meetings in community modes')
    parser.add_argument('--guilds', help='One strategy per group, comma-separated: ' + ', '.join(ROLES))
    parser.add_argument('--agents', type=int, default=4)
    parser.add_argument('--wave', type=int, default=2)
    parser.add_argument('--batch', default='1', help='Direct MLX agents per GPU batch, 1–16 or auto')
    parser.add_argument('--scoring', choices=('selected', 'eager'), help='MLX old-policy scoring schedule')
    parser.add_argument('--top13-from-round', type=int, help='Raise the personal update limit from 12 to 13 at this round')
    parser.add_argument('--score-cache', choices=('off', 'reference'),
                        help='Reuse frozen Qwen layers for selected old-policy scores (default off)')
    parser.add_argument('--lean-filenames', choices=('raw', 'stable'),
                        help='Keep or normalize random Lean certificate filenames in Qwen prompts (default raw)')
    parser.add_argument('--mlx-cache-mib', type=int, help='MLX free buffer target in MiB, -1 for library default')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--temperature', type=float, default=0.75)
    parser.add_argument('--kl-beta', type=float, default=0.02)
    parser.add_argument('--lr-personal', type=float, default=3e-4)
    parser.add_argument('--lr-trunk', type=float, default=4e-4)
    parser.add_argument('--threads', type=int, default=4, help='PyTorch CPU threads')
    parser.add_argument('--dry-run', action='store_true', help='Print resolved settings without loading models')
    parser.add_argument('--round-checkpoints', action='store_true', help='Save restartable single-world state after each nonfinal round')
    parser.add_argument('--resume-from', type=Path, help='Continue from a trusted local round-state.pt into a new directory')
    parser.add_argument('--out', type=Path)
    defaults = []
    if initial.config:
        try:
            settings = tomllib.loads(initial.config.read_text())
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        for key, value in settings.items():
            if key == 'guilds' and isinstance(value, list) and all(isinstance(v, str) for v in value):
                value = ','.join(value)
            if (key in ('config', 'help', 'out', 'dry_run', 'resume_from', 'round_checkpoints')
                    or not key.isidentifier() or type(value) not in (int, float, str)):
                parser.error(f'Invalid run setting: {key}')
            defaults.append(f"--{key.replace('_', '-')}={value}")
    args = parser.parse_args(defaults + argv)
    qwen = args.model != 'gemma'
    if args.adapter_scope or args.precision:
        if (args.model != 'qwen3.5-4b' or args.backend != 'mlx' or args.arm != 'dual'
                or not args.adapter_scope or not args.precision
                or args.score_cache == 'reference'):
            parser.error('Use --adapter-scope all and --precision bf16 or 4bit with Qwen3.5-4B Dual on MLX without a score cache.')
    if args.resume_from is not None:
        args.round_checkpoints = True
    if args.protocol is None:
        args.protocol = {'principia': 'paper', 'archipelago': 'syntax', 'guilds': 'guided'}[args.mode]
    if args.protocol == 'paper' and args.mode != 'principia':
        parser.error('The paper protocol requires one Principia world.')
    if args.mode == 'guilds' and args.protocol != 'guided':
        parser.error('Guilds assign strategies and require the guided protocol.')
    if args.round_checkpoints and (args.mode != 'principia' or (qwen and args.backend != 'mlx')):
        parser.error('Round checkpoints require single-world Gemma or Qwen with --backend mlx.')
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error('Missing round checkpoint.')
    max_agents, max_wave = 256, 16
    if not (4 <= args.agents <= max_agents and 1 <= args.wave <= max_wave and args.agents % args.wave == 0):
        parser.error(f'Use 4–{max_agents} agents, with wave size 1–{max_wave} dividing the population.')
    if args.rounds < 1 or not 64 <= args.tokens <= 512:
        parser.error('Use at least one round and a token limit of 64–512.')
    if args.mode == 'principia':
        if args.communities not in (None, 1) or args.exchange_every is not None:
            parser.error('Principia uses one world with the original two-round meeting schedule.')
        args.communities = 1
    else:
        if args.communities is None:
            choices = [n for n in range(2, min(8, args.agents // 2) + 1) if args.agents % n == 0]
            args.communities = max(choices, default=0)
        if not 2 <= args.communities <= args.agents // 2 or args.agents % args.communities:
            parser.error('Use at least two equal communities of at least two agents each.')
    if args.exchange_every is not None and args.exchange_every < 1:
        parser.error('Exchange interval must be positive.')
    guilds = ()
    if args.mode == 'guilds':
        if args.guilds is not None:
            guilds = tuple(v.strip() for v in args.guilds.split(','))
        elif args.communities >= 8:
            guilds = tuple(DEFAULT_GUILDS[i % 8] for i in range(args.communities))
        else:
            guilds = tuple(list(ROLES)[i % len(ROLES)] for i in range(args.communities))
        if len(guilds) != args.communities or any(v not in ROLES for v in guilds):
            parser.error('Provide exactly one valid strategy per guild.')
    elif args.guilds is not None:
        parser.error('Only guilds mode accepts a strategy list.')
    if not 0 <= args.seed < 2**32 or not 1 <= args.threads <= 128:
        parser.error('Use a 32-bit unsigned seed and 1–128 threads.')
    if not (0 < args.temperature <= 2 and 0 <= args.kl_beta <= 1
            and 0 < args.lr_personal <= 1 and 0 < args.lr_trunk <= 1):
        parser.error('Use temperature in (0, 2], KL beta in [0, 1] and learning rates in (0, 1].')
    if args.batch == 'auto' and qwen:
        import mlx.core as mx
        args.batch = batch_limit(args.model, args.wave, mx.device_info()['max_recommended_working_set_size'])
    elif args.batch in map(str, range(1, args.wave + 1)):
        args.batch = int(args.batch)
    else:
        parser.error('Use a batch size from 1 to the wave size, or auto for Qwen.')
    if not qwen and args.batch != 1:
        parser.error('Independent batch sizing is only supported for Qwen on MLX.')
    if not qwen and (args.mlx_cache_mib is not None or args.score_cache is not None):
        parser.error('MLX cache settings require Qwen.')
    if not qwen and args.scoring is not None and args.backend != 'mlx':
        parser.error('Gemma scoring options require MLX.')
    if args.top13_from_round is not None and (
            not 1 <= args.top13_from_round <= args.rounds or args.protocol != 'paper'
            or args.backend != 'mlx' or (qwen and args.adapter_scope != 'all')):
        parser.error('Choose a scheduled round in an all-layer MLX paper study.')
    if not qwen and args.lean_filenames is not None:
        parser.error('Lean filename normalization requires Qwen.')
    if args.score_cache == 'reference' and (args.scoring == 'eager' or args.arm == 'frozen'):
        parser.error('The reference cache requires selected scoring and a trainable arm.')
    if args.mlx_cache_mib is not None and not -1 <= args.mlx_cache_mib < 2**43:
        parser.error('Use a nonnegative MLX cache size in MiB or -1.')
    if not qwen and args.backend == 'omlx':
        parser.error('oMLX requires Qwen.')
    large_gemma = not qwen and (args.agents > 128 or args.wave > 4)
    if not qwen and args.backend == 'mlx' and (
            not large_gemma or args.arm != 'dual' or (not args.resume_from and args.protocol != 'paper')):
        parser.error('Gemma MLX requires the large Dual layout and either the paper protocol or a checkpoint.')
    if args.backend == 'omlx' and args.arm != 'frozen':
        parser.error('oMLX serves frozen models. Use --backend mlx for online learning.')
    if not 1 <= args.omlx_port <= 65535:
        parser.error('Invalid oMLX port.')
    ticks = args.agents // args.wave
    interval = args.exchange_every or 2
    suffix = f'{args.model}-{args.arm}' if qwen else args.arm
    if args.mode != 'principia':
        suffix += f'-{args.mode}'
    out = args.out or ROOT / 'results' / time.strftime(f'%Y%m%d-%H%M%S-{suffix}')
    config = QwenConfig if qwen else LocalConfig
    if args.adapter_scope:
        config = FullQwenConfig
    if large_gemma:
        config = MLXGemmaConfig if args.backend == 'mlx' else LargeGemmaConfig
    cfg = config(
        arm=ARMS[args.arm], work_dir=str(out), hf_model_id=str(MODELS[args.model]),
        n_players=args.agents, players_per_wave=args.wave, total_ticks=args.rounds * ticks,
        day_ticks=ticks, convocation_ticks=interval * ticks, max_new_tokens=args.tokens, seed=args.seed,
        mode=args.mode, communities=args.communities, exchange_every=interval, guilds=guilds,
        temperature=args.temperature, kl_beta=args.kl_beta, lr_personal=args.lr_personal, lr_trunk=args.lr_trunk,
        threads=args.threads, coordination_version=PROTOCOLS[args.protocol],
        simulator_version=simulator_for(PROTOCOLS[args.protocol]),
    )
    if args.top13_from_round is not None:
        cfg.top13_from_round = args.top13_from_round
    if args.scoring is not None:
        cfg.scoring = args.scoring
    if qwen:
        cfg.backend, cfg.omlx_port, cfg.batch_size = args.backend, args.omlx_port, args.batch
        if args.adapter_scope:
            cfg.precision = args.precision
            if args.precision == 'bf16':
                cfg.hf_model_id = str(LOCAL / 'mlx/Qwen3.5-4B-MLX-bf16')
        if args.score_cache is not None:
            cfg.score_cache = args.score_cache
        if args.lean_filenames is not None:
            cfg.lean_filenames = args.lean_filenames
        if args.mlx_cache_mib is not None:
            cfg.mlx_cache_mib = args.mlx_cache_mib
    return args, cfg


def main():
    args, cfg = parse_run(sys.argv[1:])
    settings = json.dumps(asdict(cfg), indent=2)
    if args.dry_run:
        print(settings)
        return
    model_files = f'{args.model}-bf16' if args.precision == 'bf16' else args.model
    manifest = (ROOT / f'{model_files}.sha256').read_text().splitlines()
    if not all((ROOT / line.split()[1]).is_file() for line in manifest) or not LEAN.is_file() or not LAKE.is_file():
        raise SystemExit(f'Missing Lean or model files. Run ./setup.sh {model_files} first.')
    version = subprocess.check_output([LEAN, '--version'], text=True).strip()
    if 'version 4.36.0,' not in version or not lean_verifier.ensure_lean_kernel_built():
        raise SystemExit('Run the workspace setup to build Lean 4.36.0.')
    out = Path(cfg.work_dir)
    qwen = args.model != 'gemma'
    out.mkdir(parents=True, exist_ok=False)
    print(f'{out}: {args.agents * args.rounds} decisions, {cfg.arm}, {version}', flush=True)
    torch.set_num_threads(cfg.threads)
    start = time.monotonic()
    if not qwen and cfg.device == 'mps':
        engine.load_gemma4_text_model = load_model
        engine.PrincipiaWorld = world_class(cfg.coordination_version)
    (out / 'config.json').write_text(settings)
    if isinstance(cfg, MLXGemmaConfig):
        from gemma_mlx import GemmaPolicy

        runner = MLXRun(cfg, lambda config: GemmaPolicy(config, fresh=args.resume_from is None))
        if args.resume_from is None:
            runner.model.capture([runner._format_chat_prompt(scientific_prompt(runner.world, p, cfg.coordination_version))
                                  for p in runner.world.players[:4]])
    else:
        runner = QwenRun(cfg) if qwen else LocalRun(cfg)
    print(f'Initialized in {time.monotonic() - start:.1f}s', flush=True)
    if args.round_checkpoints:
        from gemma_state import load_round, save_round

        if args.resume_from:
            load_round(runner, args.resume_from)
            if isinstance(cfg, MLXGemmaConfig):
                save_round(runner)
        result = runner.run(checkpoint=save_round)
    else:
        result = runner.run()
    status_file = out / f'live_status_{cfg.arm}.json'
    status = json.loads(status_file.read_text())
    status['status'] = result['status']
    engine._atomic_write_json(status_file, status)
    print(f"Completed {runner.total_decisions} decisions in {time.monotonic() - start:.1f}s; "
          f"see {out / ('final_' + result['arm'] + '.json')}")


if __name__ == '__main__':
    main()
