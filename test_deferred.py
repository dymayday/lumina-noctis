from types import SimpleNamespace

import pytest
import torch

import swarm
from campaign import Rollout


def test_mlx_update_limit_and_deferred_scores(tmp_path):
    runner = object.__new__(swarm.LocalRun)
    runner.work_dir = tmp_path
    runner.dev = torch.device('cpu')
    runner.world = SimpleNamespace(tick=240)
    module = swarm.engine.Gemma4DualLoRALinear(torch.nn.Linear(2, 2), n_players=32, r_pers=1)
    runner.lora_modules = [module]
    runner.model = module
    runner.timeline = [None] * 14
    runner.cfg = swarm.parse_run(['--config', 'profiles/paper-gemma.toml', '--scoring', 'selected',
                                  '--top13-from-round', '16'])[1]
    gradients = []
    calls = []

    def score(prompt, text, player, row):
        assert text == f' {player} ' and not torch.is_grad_enabled()
        calls.append(player)
        return torch.tensor(0.)

    def scores(prompts, texts, ids):
        if ids is None:
            return torch.zeros(len(prompts))
        return module.B_active_slice[module.active_slot_ids].sum(dim=(1, 2)) * 0.01

    def step(unique_pids, **kwargs):
        gradients.append(module.B_active_slice.grad.clone())

    runner._compute_completion_logprobs = scores
    module.logprob = score
    module.apply_active_slice_adamw_ = step
    for count in (12, 13, 0):
        batch = []
        calls.clear()
        for i in range(32):
            player = SimpleNamespace(player_idx=i, player_id=str(i), royalty_reward_day=0,
                                     last_rollout={'status': 'ok'})
            row = Rollout(runner, player, 'prompt', f' {i} ')
            row.update(valid_json=True, choice={}, step_reward=1 if count and i < 14 else -0.05)
            batch.append(row)
        runner.step_real_token_grpo_(batch)
        assert calls == list(range(count))
        if not count:
            assert len(gradients) == 2
            break
        assert gradients[-1].shape[0] == count
        assert (gradients[-1] != 0).all() and torch.equal(gradients[-1], gradients[-1][:1].expand_as(gradients[-1]))
        runner.timeline.append({})
        runner.world.tick += 16


def test_mlx_scoring_checkpoint_transition_is_exact():
    from gemma_state import settings, check_settings

    for name in ('gemma', 'bf16', '4bit'):
        args = ['--config', f'profiles/paper-{name}.toml']
        original = swarm.parse_run(args)[1]
        amended = swarm.parse_run(args + ['--scoring', 'selected', '--top13-from-round', '16'])[1]
        assert original.scoring == 'eager' and amended.scoring == 'selected'
        saved = dict(version=1, config=settings(original), tick=240, mlx_key=11)
        assert check_settings(amended, dict(saved, config=settings(amended))) == (False, False)
        if name == 'gemma':
            assert check_settings(amended, saved) == (False, True)
            for change in (dict(tick=224), dict(tick=256), dict(config=dict(saved['config'], seed=999))):
                with pytest.raises(ValueError):
                    check_settings(amended, dict(saved, **change))
        else:
            with pytest.raises(ValueError):
                check_settings(amended, saved)
