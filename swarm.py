# Apple Silicon launcher adapted from PRINCIPIA real_gemma4_runner.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / '.local'
sys.path.insert(0, str(ROOT / 'reference' / 'Principia'))
os.environ['PATH'] = str(LOCAL / 'lean' / 'bin') + os.pathsep + os.environ['PATH']
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from principia.evolution import real_gemma4_runner as engine
from principia.formal import lean_verifier
from principia.world.continuum_pde import CHALLENGE_SOLVERS
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

ARMS = {'dual': '1_dual_lora_lean', 'personal': '5_personal_loras_only', 'frozen': '3_frozen_rag'}


LEAN = LOCAL / 'lean/bin/lean'
LAKE = LOCAL / 'lean/bin/lake'
lean_verifier.find_lean_binaries = lambda: (str(LEAN), str(LAKE))


@dataclass
class LocalConfig(engine.RealGemmaRunConfig):
    device: str = 'mps'
    hf_model_id: str = str(LOCAL / 'gemma')
    k_ref: int = 16
    kl_beta: float = 0.02
    temperature: float = 0.75
    lr_personal: float = 3e-4
    lr_trunk: float = 4e-4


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
                print(json.dumps(record, allow_nan=False), file=f)
        loss = super().step_real_token_grpo_(rollouts)
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite GRPO loss')
        torch.mps.empty_cache()
        return loss


def main():
    parser = argparse.ArgumentParser(description='Small live PRINCIPIA campaign on Apple Silicon')
    parser.add_argument('--arm', choices=ARMS, default='dual')
    parser.add_argument('--agents', type=int, default=4)
    parser.add_argument('--wave', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if not (4 <= args.agents <= 32 and 1 <= args.wave <= 4 and args.agents % args.wave == 0):
        parser.error('Use 4–32 agents, with wave size 1–4 dividing the population.')
    if args.rounds < 1 or not 64 <= args.tokens <= 512:
        parser.error('Use at least one round and a token limit of 64–512.')
    if not LEAN.is_file() or not LAKE.is_file() or not (LOCAL / 'gemma/model.safetensors').is_file():
        raise SystemExit('Missing Lean or Gemma. Run ./setup.sh first.')
    version = subprocess.check_output([LEAN, '--version'], text=True).strip()
    if 'version 4.36.0,' not in version or not lean_verifier.ensure_lean_kernel_built():
        raise SystemExit('Run the workspace setup to build Lean 4.36.0.')
    ticks = args.agents // args.wave
    out = args.out or ROOT / 'results' / time.strftime(f'%Y%m%d-%H%M%S-{args.arm}')
    cfg = LocalConfig(
        arm=ARMS[args.arm], work_dir=str(out),
        n_players=args.agents, players_per_wave=args.wave, total_ticks=args.rounds * ticks,
        day_ticks=ticks, convocation_ticks=2 * ticks, max_new_tokens=args.tokens, seed=args.seed,
    )
    out.mkdir(parents=True, exist_ok=False)
    print(f'{out}: {args.agents * args.rounds} decisions, {cfg.arm}, {version}', flush=True)
    torch.set_num_threads(4)
    start = time.monotonic()
    engine.load_gemma4_text_model = load_model
    engine.PrincipiaWorld = LocalWorld
    (out / 'config.json').write_text(json.dumps(asdict(cfg), indent=2))
    runner = LocalRun(cfg)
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
