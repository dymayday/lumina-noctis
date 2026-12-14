# Apple Silicon launcher adapted from PRINCIPIA real_gemma4_runner.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import argparse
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

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / '.local'
sys.path.insert(0, str(ROOT / 'reference' / 'Principia'))
os.environ['PATH'] = str(LOCAL / 'lean' / 'bin') + os.pathsep + os.environ['PATH']
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import torch
from principia.evolution import real_gemma4_runner as engine
from principia.formal import lean_verifier
from principia.world.continuum_pde import CHALLENGE_SOLVERS
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
from communities import DEFAULT_GUILDS, ROLES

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


def approved(action):
    if 'helper_lemmas' in action or 'map_name' in action or 'name' in action:
        return False
    patches = action.get('proof_patches', {})
    if not isinstance(patches, dict) or any(
        slot != 'behavioral' or tactic not in ('decide', 'omega') for slot, tactic in patches.items()
    ):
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


class LocalWorld(engine.PrincipiaWorld):
    def execute_player_decision(self, player, decision):
        outcome = self.apply_action(player, decision)
        player.last_rollout = outcome
        print(f'Tick {self.tick} {player.player_id}: {outcome["status"]}', flush=True)
        return outcome

    def apply_action(self, player, decision):
        if not approved(decision):
            player.direct_reward_day -= 0.08
            player.cumulative_reward -= 0.08
            return {'status': 'unsupported_local_input'}
        return super().execute_player_decision(player, decision)


class LocalRun(engine.RealGemma4PrincipiaRunner):
    def run(self):
        if self.cfg.mode == 'principia':
            return super().run()
        from campaign import run_campaign

        result = run_campaign(self)
        engine._atomic_write_json(self.work_dir / f'final_{self.cfg.arm}.json', result)
        return result

    def _capture_ref_subspace(self):
        if len(self.lora_modules) != 258:
            raise RuntimeError(f'Expected 258 wrapped projections, got {len(self.lora_modules)}')
        print('Capturing reference activations on 258 projections', flush=True)
        prompts = [self._format_chat_prompt(engine.build_scientific_player_prompt(self.world, player))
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
                    'player': player.player_id, 'completion': r['completion'], 'reward': r['step_reward'],
                    'status': outcome['status'], 'pde': outcome.get('pde'),
                }
                if self.cfg.mode != 'principia':
                    record.update(community=r['community'], guild=r['guild'])
                print(json.dumps(record, allow_nan=False), file=f)
        groups = [[] for _ in range(self.cfg.communities)]
        for row in rollouts:
            groups[row['player'].player_idx % self.cfg.communities].append(row)
        losses = []
        for group in groups:
            losses.append(super().step_real_token_grpo_(group))
        loss = sum(losses) / len(groups)
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite GRPO loss')
        torch.mps.empty_cache()
        return loss


class QwenRun(LocalRun):
    def __init__(self, cfg):
        from qwen_mlx import QwenPolicy

        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.dev = torch.device(cfg.device)
        self.work_dir = Path(cfg.work_dir)
        self.world = LocalWorld(n_players=cfg.n_players, seed=cfg.seed,
                                require_lean_verification=True, strict_llm_authoring=True)
        self.model = QwenPolicy(cfg)
        self.tok = self.model.tok
        self.lora_modules = self.model.adapters
        self._configure_arm_flags()
        self.model.capture([self.model.format_prompt(engine.build_scientific_player_prompt(self.world, p))
                            for p in self.world.players[:4]])
        self.canon_text_pairs = []
        self._last_distilled_canon_len = 0
        self.timeline = []
        self.total_tokens_generated = self.valid_json_count = self.total_decisions = 0

    def _format_chat_prompt(self, raw_prompt):
        return self.model.format_prompt(raw_prompt)

    def step_real_token_grpo_(self, rollouts):
        if self.cfg.score_cache == 'off':
            return super().step_real_token_grpo_(rollouts)
        try:
            return super().step_real_token_grpo_(rollouts)
        finally:
            self.model.reference_inputs.clear()

    def _compute_completion_logprobs(self, prompt_texts, completion_texts, player_ids_t):
        return torch.stack([
            self.model.logprob(prompt, text, None if player_ids_t is None else player_ids_t[i].item(), i)
            for i, (prompt, text) in enumerate(zip(prompt_texts, completion_texts, strict=True))
        ])

    def run(self):
        from campaign import run_campaign

        result = run_campaign(self)
        backend = 'mixed' if 0 < self.model.served < self.total_decisions else self.model.backend
        weights = hashlib.sha256()
        for module in self.lora_modules:
            weights.update(module.B_pers.detach().numpy())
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
    parser.add_argument('--backend', choices=('auto', 'mlx', 'omlx'), default='auto')
    parser.add_argument('--omlx-port', type=int, default=8000)
    parser.add_argument('--arm', choices=ARMS, default='dual')
    parser.add_argument('--mode', choices=('principia', 'archipelago', 'guilds'), default='principia')
    parser.add_argument('--communities', type=int, help='Equal groups of at least two agents')
    parser.add_argument('--exchange-every', type=int, help='Rounds between meetings in community modes')
    parser.add_argument('--guilds', help='One strategy per group, comma-separated: ' + ', '.join(ROLES))
    parser.add_argument('--agents', type=int, default=4)
    parser.add_argument('--wave', type=int, default=2)
    parser.add_argument('--batch', default='1', help='Direct MLX agents per GPU batch, 1–16 or auto')
    parser.add_argument('--scoring', choices=('selected', 'eager'), help='Qwen old-policy scoring schedule')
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
            if key in ('config', 'help', 'out', 'dry_run') or not key.isidentifier() or type(value) not in (int, float, str):
                parser.error(f'Invalid run setting: {key}')
            defaults.append(f"--{key.replace('_', '-')}={value}")
    args = parser.parse_args(defaults + argv)
    qwen = args.model != 'gemma'
    max_agents, max_wave = (256, 16) if qwen else (32, 4)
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
    if not qwen and (args.scoring is not None or args.mlx_cache_mib is not None or args.score_cache is not None):
        parser.error('Scoring and MLX cache settings require Qwen.')
    if not qwen and args.lean_filenames is not None:
        parser.error('Lean filename normalization requires Qwen.')
    if args.score_cache == 'reference' and (args.scoring == 'eager' or args.arm == 'frozen'):
        parser.error('The reference cache requires selected scoring and a trainable arm.')
    if args.mlx_cache_mib is not None and not -1 <= args.mlx_cache_mib < 2**43:
        parser.error('Use a nonnegative MLX cache size in MiB or -1.')
    if not qwen and args.backend != 'auto':
        parser.error('Gemma uses PyTorch MPS. Select a Qwen model for MLX or oMLX.')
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
    cfg = config(
        arm=ARMS[args.arm], work_dir=str(out), hf_model_id=str(MODELS[args.model]),
        n_players=args.agents, players_per_wave=args.wave, total_ticks=args.rounds * ticks,
        day_ticks=ticks, convocation_ticks=interval * ticks, max_new_tokens=args.tokens, seed=args.seed,
        mode=args.mode, communities=args.communities, exchange_every=interval, guilds=guilds,
        temperature=args.temperature, kl_beta=args.kl_beta, lr_personal=args.lr_personal, lr_trunk=args.lr_trunk,
        threads=args.threads,
    )
    if qwen:
        cfg.backend, cfg.omlx_port, cfg.batch_size = args.backend, args.omlx_port, args.batch
        if args.scoring is not None:
            cfg.scoring = args.scoring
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
    manifest = (ROOT / f'{args.model}.sha256').read_text().splitlines()
    if not all((ROOT / line.split()[1]).is_file() for line in manifest) or not LEAN.is_file() or not LAKE.is_file():
        raise SystemExit(f'Missing Lean or model files. Run ./setup.sh {args.model} first.')
    version = subprocess.check_output([LEAN, '--version'], text=True).strip()
    if 'version 4.36.0,' not in version or not lean_verifier.ensure_lean_kernel_built():
        raise SystemExit('Run the workspace setup to build Lean 4.36.0.')
    out = Path(cfg.work_dir)
    qwen = args.model != 'gemma'
    out.mkdir(parents=True, exist_ok=False)
    print(f'{out}: {args.agents * args.rounds} decisions, {cfg.arm}, {version}', flush=True)
    torch.set_num_threads(cfg.threads)
    start = time.monotonic()
    if not qwen:
        engine.load_gemma4_text_model = load_model
        engine.PrincipiaWorld = LocalWorld
    (out / 'config.json').write_text(settings)
    runner = QwenRun(cfg) if qwen else LocalRun(cfg)
    print(f'Initialized in {time.monotonic() - start:.1f}s', flush=True)
    result = runner.run()
    status_file = out / f'live_status_{cfg.arm}.json'
    status = json.loads(status_file.read_text())
    status['status'] = result['status']
    engine._atomic_write_json(status_file, status)
    print(f"Completed {runner.total_decisions} decisions in {time.monotonic() - start:.1f}s; "
          f"see {out / ('final_' + result['arm'] + '.json')}")


if __name__ == '__main__':
    main()
