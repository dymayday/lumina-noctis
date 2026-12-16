# Scripted control adapted from PRINCIPIA test_principia_suite.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

import swarm


def test_gemma_population_limit():
    profile = ['--config', str(swarm.ROOT / 'profiles/gemma-128.toml')]
    _, cfg = swarm.parse_run(profile)
    assert (cfg.n_players, cfg.day_ticks, cfg.total_ticks) == (128, 32, 1024)
    with pytest.raises(SystemExit):
        swarm.parse_run(profile + ['--agents', '260'])


def test_gemma_mlx_requires_large_checkpoint_layout(tmp_path):
    checkpoint = tmp_path / 'round-state.pt'
    checkpoint.touch()
    args = ['--backend', 'mlx', '--resume-from', str(checkpoint), '--agents', '128', '--wave', '4']
    with pytest.raises(SystemExit):
        swarm.parse_run(args)
    for override in (['--agents', '256'], ['--wave', '8']):
        assert isinstance(swarm.parse_run(args + override)[1], swarm.MLXGemmaConfig)


def test_summary_preserves_mps_to_mlx_history_from_earlier_reports(tmp_path):
    from benchmark import summarize

    cfg = dict(n_players=1, total_ticks=2, players_per_wave=1, device='cpu', mode='principia',
               seed=101, communities=1, arm=swarm.ARMS['dual'])
    recovery = dict(previous_backend='mps', backend='mlx', transition_tick=1, mlx_seed=42)
    report = dict(status='completed', player_phenotypes=[dict(player_id='a')], timeline=[{}, {}],
                  final_summary=dict(novel_u_perp_discoveries=0), final_lora_phylogeny=dict(trunk_frob=0),
                  backend='mlx', recovery=recovery)
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    (tmp_path / f"final_{cfg['arm']}.json").write_text(json.dumps(report))
    action = dict(player='a', completion='{}', status='invalid_json', pde=None)
    (tmp_path / 'decisions.jsonl').write_text((json.dumps(action) + '\n') * 2)
    row = summarize(tmp_path, '5.0 real\n100 peak memory footprint')
    assert row['backend'] == 'mixed' and row['recovery'] == recovery


def test_full_gemma_wave_preserves_snapshot_and_player_order(monkeypatch, tmp_path):
    import campaign
    from study import PAIR

    configs = [swarm.parse_run(['--config', str(swarm.ROOT / profile), '--round-checkpoints'])[1]
               for _, profile in PAIR]
    for cfg in configs:
        assert cfg.n_players == 256 and cfg.players_per_wave == 16
        assert cfg.total_ticks == 512 and cfg.day_ticks == 16 and cfg.convocation_ticks == 32
        assert cfg.coordination_version == 6 and cfg.arm == swarm.ARMS['dual']
    gemma, qwen = configs
    assert gemma.generation_batch_size == 4 and qwen.batch_size == 16
    assert gemma.personal_storage == 'bfloat16'
    world = swarm.world_class(6)(n_players=256, strict_llm_authoring=True)
    runner = SimpleNamespace(cfg=gemma, world=world, work_dir=tmp_path, total_decisions=0,
                             valid_json_count=0, release_wave_memory=lambda: None)
    network = campaign.Communities(world, gemma)
    network.start_tick(1)
    players = world.players[:16]
    prompts = [network.prompt(p) for p in players]
    batches = []

    def generate(runner, members, inputs):
        assert not world.registry and inputs == [network.prompt(p) for p in members]
        batches.append([p.player_idx for p in members])
        return [campaign.Rollout(runner, p, prompt, '{"action":"formalize_wild","phenom_id":"wild_reed"}')
                for p, prompt in zip(members, inputs, strict=True)]

    monkeypatch.setattr(campaign, 'generate_wave', generate)
    rows = campaign.generate_batches(runner, players, prompts)
    assert batches == [list(range(i, i + 4)) for i in range(0, 16, 4)]
    assert not world.registry
    campaign.apply_wave(runner, network, rows)
    assert runner.total_decisions == 16 and len(world.registry) == 1
    assert len(next(tmp_path.glob('llm_generations*')).read_text().splitlines()) == 1


def test_gemma_resume_repeats_next_round_and_preserves_optimizer(tmp_path, monkeypatch):
    import campaign
    import gemma_state
    from principia.evolution.gemma4_dual_lora import Gemma4DualLoRALinear

    def make_runner(name):
        runner = object.__new__(swarm.LocalRun)
        runner.work_dir = tmp_path / name
        runner.work_dir.mkdir()
        _, runner.cfg = swarm.parse_run(['--protocol', 'neutral', '--out', str(runner.work_dir)])
        runner.world = swarm.AutonomousWorld(n_players=4, seed=runner.cfg.seed, require_lean_verification=True)
        runner.dev = torch.device('cpu')
        runner.tok = None
        module = Gemma4DualLoRALinear(torch.nn.Linear(8, 8), n_players=4, r_pers=2)
        runner.model = module
        runner.lora_modules = [module]
        runner._compute_completion_logprobs = lambda prompts, texts, ids: (
            torch.zeros(len(texts)) if ids is None else module.B_active_slice.sum().expand(len(texts)))
        runner.canon_text_pairs = []
        runner.timeline = []
        runner._last_distilled_canon_len = runner.total_tokens_generated = 0
        runner.total_decisions = runner.valid_json_count = 0
        return runner

    def generate(runner, players, prompts):
        texts = ['{"action":"formalize_wild","phenom_id":"wild_reed"}', '']
        rows = [campaign.Rollout(runner, *args) for args in zip(players, prompts, texts, strict=True)]
        for row in rows:
            row['old_lp'] = 0.
        return rows

    metal = []
    monkeypatch.setattr(torch.mps, 'get_rng_state', lambda: torch.tensor([321]))
    monkeypatch.setattr(torch.mps, 'set_rng_state', lambda x: metal.append(x.item()))
    monkeypatch.setattr(campaign, 'generate_wave', generate)
    monkeypatch.setattr(swarm.lean_verifier, '_VERIFICATION_CACHE', {})
    original = make_runner('original')
    expected = original.run(checkpoint=gemma_state.save_round)
    path = original.work_dir / 'round-state.pt'
    resumed = make_runner('resumed')
    resumed.cfg.seed += 1
    with pytest.raises(ValueError, match='settings'):
        gemma_state.load_round(resumed, path)
    resumed.cfg.seed -= 1
    gemma_state.load_round(resumed, path)
    assert metal == [321] and resumed.lora_modules[0]._adam_step == {0: 1}
    result = resumed.run(checkpoint=gemma_state.save_round)
    assert result['resumed_from_tick'] == 2 and len(result['timeline']) == 2
    assert result['final_summary'] == expected['final_summary']
    assert result['json_parse_rate'] == .5 and result['old_policy_scores'] == 8
    for name in ['decisions.jsonl', f'llm_generations_{resumed.cfg.arm}.jsonl']:
        assert (resumed.work_dir / name).read_bytes() == (original.work_dir / name).read_bytes()
    for field in gemma_state.FACTORS:
        assert torch.equal(getattr(original.lora_modules[0], field), getattr(resumed.lora_modules[0], field))


def test_local_proof_limits():
    assert swarm.approved({'action': 'repair_lean_proof', 'proof_patches': {'behavioral': 'decide'}})
    for extra in [{'helper_lemmas': 'text'}, {'proof_patches': {'behavioral': 'other'}},
                  {'map_name': 'custom'}, {'params': {'bragg_pairs': math.inf}}, {'target_challenge': ''}]:
        assert not swarm.approved({'action': 'repair_lean_proof', **extra})


@pytest.mark.parametrize(('model', 'mode'), [
    *((model, 'principia') for model in swarm.MODELS),
    ('qwen3.5-4b', 'archipelago'),
    ('gemma', 'archipelago'),
])
def test_scripted_trunk_update(tmp_path, monkeypatch, model, mode):
    flag = 'RUN_GEMMA_FIXTURE' if model == 'gemma' else 'RUN_QWEN_FIXTURES'
    if os.getenv(flag) != '1':
        pytest.skip(f'Set {flag}=1 to load {model}')
    monkeypatch.setattr(swarm.engine, 'load_gemma4_text_model', swarm.load_model)
    monkeypatch.setattr(swarm.engine, 'PrincipiaWorld', swarm.AutonomousWorld)
    torch.set_num_threads(4)
    config = swarm.LocalConfig if model == 'gemma' else swarm.QwenConfig
    groups = 2 if mode == 'archipelago' else 1
    cfg = config(
        n_players=4 * groups, players_per_wave=groups, day_ticks=4, convocation_ticks=4, total_ticks=4,
        mode=mode, communities=groups, exchange_every=1, work_dir=str(tmp_path), hf_model_id=str(swarm.MODELS[model]),
    )
    runner = swarm.LocalRun(cfg) if model == 'gemma' else swarm.QwenRun(cfg)
    actions = iter([
        {'action': 'formalize_wild', 'phenom_id': 'wild_reed'},
        {'action': 'craft_instrument', 'instrument': 'calorimeter'},
        {'action': 'formalize_wild', 'phenom_id': 'wild_endo_salt'},
        {
            'action': 'propose_composition', 'recipient_id': 'seed_graded_reed',
            'donor_id': 'seed_endothermic_salt', 'target_challenge': 'zone2_magma_rift',
            'expr_real': '0.85 * x + 2.05 * y', 'lean_expr_int': 'p.1 + 2 * p.2',
            'params': {'fiber_angle_deg': 36.0, 'endo_flux_gain': 1.45},
        },
    ])

    def scripted(input_ids, **kwargs):
        texts = [json.dumps(next(actions))]
        if groups == 2:
            texts.append('{"action":"repair_lean_proof"}')
        ids = runner.tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').input_ids
        return torch.cat([input_ids, ids.to(input_ids.device)], dim=1)

    monkeypatch.setattr(runner.model, 'generate', scripted)
    result = runner.run()
    summary = result['final_summary']
    update = result['timeline'][0]['convocation']
    print('SCRIPTED upstream test_04 actions, NOT autonomous:', update)
    assert summary['total_lean_passes'] == summary['total_lean_checks'] == 3
    assert 'rift' in summary['unlocked_zones']
    assert summary['novel_u_perp_discoveries'] == 1
    assert update['trunk_rank'] > 0 and math.isfinite(update['trunk_nll'])
    assert result['final_lora_phylogeny']['trunk_frob'] > 0
    assert any(torch.count_nonzero(moment) and torch.count_nonzero(m.B_pers[pid])
               for m in runner.lora_modules for pid, moment in m._adam_m1.items())
    if model != 'gemma':
        assert 0 < result['old_policy_scores'] < cfg.n_players
    if groups == 2:
        assert len(runner.canon_text_pairs) == runner._last_distilled_canon_len == 1
        assert summary['communities'][1]['novel_u_perp_discoveries'] == 0
        assert 'rift' in summary['communities'][1]['unlocked_zones']
        assert len(result['exchanges'][0]['imported'][1]) == 3
        assert set(result['timeline'][0]['personal_updates']) == {runner.world.players[6].player_id}
        assert update['apprentices_crossed'] == 1


def test_selected_score_preserves_text_and_uses_pre_update_weights():
    from campaign import Rollout
    calls = []

    def score(prompt, text, player, row):
        assert not torch.is_grad_enabled()
        calls.append((prompt, text, player))
        return torch.tensor(-1.25)

    runner = SimpleNamespace(cfg=swarm.QwenConfig(), model=SimpleNamespace(logprob=score))
    first, second = [Rollout(runner, SimpleNamespace(player_idx=i), 'a prompt', '  {}\n') for i in (4, 7)]
    assert first['old_lp'] == first['old_lp'] == -1.25
    assert calls == [('a prompt', '  {}\n', 4)]
    assert 'old_lp' not in second


@pytest.mark.parametrize('model', ['qwen3.5-4b', 'qwen3.5-9b'])
def test_reference_cache_preserves_grpo_step(model, tmp_path, monkeypatch):
    if os.getenv('RUN_QWEN_FIXTURES') != '1':
        pytest.skip('Set RUN_QWEN_FIXTURES=1 to load the model')
    from campaign import Rollout

    _, cfg = swarm.parse_run(['--model', model, '--score-cache', 'reference', '--out', str(tmp_path)])
    torch.set_num_threads(cfg.threads)
    runner = swarm.QwenRun(cfg)
    policy = runner.model
    for module in policy.adapters:
        module.start_trunk_increment_()
        module.B_trunk_inc.data.normal_(0, .001)
        assert module.bake_and_compress_trunk_svd_() == 4
        module.B_pers.normal_(0, .0005)
        module.project_personal_biorthogonal_()
    initial = [m.B_pers.clone() for m in policy.adapters]
    gradients, scores = [], []
    clip = torch.nn.utils.clip_grad_norm_
    score = policy.logprob

    def capture_gradients(params, limit):
        gradients.append([p.grad.clone() for p in params])
        return clip(params, limit)

    def capture_score(prompt, text, player, row):
        value = score(prompt, text, player, row)
        scores.append((player, torch.is_grad_enabled(), value.item()))
        return value

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', capture_gradients)
    monkeypatch.setattr(policy, 'logprob', capture_score)

    def step(setting):
        cfg.score_cache = setting
        scores.clear()
        rows = []
        for p, reward in zip(runner.world.players, (.5, 0., .6, .4), strict=True):
            prompt = runner._format_chat_prompt(swarm.engine.build_scientific_player_prompt(runner.world, p))
            row = Rollout(runner, p, prompt, '  {"action":"formalize_wild","phenom_id":"wild_reed"}\n')
            row.update(step_reward=reward, valid_json=True)
            p.last_rollout = {'status': 'scripted'}
            rows.append(row)
        loss = runner.step_real_token_grpo_(rows)
        assert not policy.reference_inputs
        return loss, scores.copy(), [m.B_pers.clone() for m in policy.adapters]

    loss, baseline, weights = step('off')
    assert len(baseline) == 9 and policy.cache_hits == 0
    for m, b in zip(policy.adapters, initial, strict=True):
        m.B_pers.copy_(b)
        m._adam_m1.clear()
        m._adam_m2.clear()
        m._adam_step.clear()
    cached_loss, cached, updated = step('reference')
    assert policy.cache_hits == 3 and cached == baseline and cached_loss == loss
    assert len(gradients) == 2 and any(torch.count_nonzero(g) for g in gradients[0])
    assert all(torch.equal(a, b) for a, b in zip(*gradients, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(weights, updated, strict=True))
    with torch.no_grad():
        score('one', ' answer', None, 0)
        different = score('two', ' answer', 0, 0)
        assert different == score('two', ' answer', 0, 0)
        assert policy.cache_hits == 3 and not policy.reference_inputs


def test_score_cache_selection(tmp_path):
    path = tmp_path / 'scores.toml'
    path.write_text('model = "qwen3.5-4b"\nscore_cache = "reference"')
    argv = ['--config', str(path)]
    assert swarm.parse_run(argv)[1].score_cache == 'reference'
    assert swarm.parse_run(argv + ['--score-cache', 'off'])[1].score_cache == 'off'
    for override in (['--model', 'gemma'], ['--scoring', 'eager'], ['--arm', 'frozen']):
        with pytest.raises(SystemExit):
            swarm.parse_run(argv + override)


def test_paired_prompts_remove_only_lean_filename_randomness():
    from qwen_mlx import QwenPolicy

    cfg = swarm.QwenConfig()
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages[0]['content'])
    model = SimpleNamespace(cfg=cfg, tok=tokenizer)
    path = '/tmp/principia_lean_certs/tmp'
    raw = f'{path}a1_b3cd4.lean:128:2: error: decide\n{path}qy_k76bc.lean\n/tmp/tmpabcdefgh.lean'
    assert QwenPolicy.format_prompt(model, raw) == raw
    cfg.lean_filenames = 'stable'
    assert QwenPolicy.format_prompt(model, raw) == (
        f'{path}00000000.lean:128:2: error: decide\n{path}00000000.lean\n/tmp/tmpabcdefgh.lean')


def test_mlx_personal_gradient_matches_projection():
    import mlx.core as mx
    import mlx.nn as nn
    from qwen_mlx import MLXLogProbability, PackedProjection, select_adapters

    projection = PackedProjection(nn.QuantizedLinear(64, 8, bias=False))
    m = swarm.engine.Gemma4DualLoRALinear(projection, n_players=4)
    x = mx.ones((1, 1, 64))
    weights = torch.nn.Parameter(torch.zeros(8, m.r_pers))

    def score(params):
        select_adapters([m], 3, params)
        return projection(x).sum()

    (2 * MLXLogProbability.apply(score, weights)).backward()
    expected = 2 * m.pers_alpha / m.r_pers * m.A_pers[3].float().sum(dim=1)
    torch.testing.assert_close(weights.grad, expected.expand(8, -1))


def test_gemma_mlx_recomputation_preserves_personal_and_trunk_gradients():
    import mlx.core as mx
    import mlx.nn as nn
    from gemma_mlx import CheckpointedLayer, GemmaProjection, select_gemma

    class Layer:
        layer_type = 'full_attention'
        self_attn = SimpleNamespace(q_proj=GemmaProjection(nn.Linear(8, 8, bias=False)))
        mlp = SimpleNamespace()

        def __call__(self, x):
            return self.self_attn.q_proj(x)

    layer = Layer()
    layer.self_attn.q_proj.kernel.set_dtype(mx.bfloat16)
    state = swarm.engine.Gemma4DualLoRALinear(layer.self_attn.q_proj, n_players=2, r_pers=2)
    state.V_in_ref = torch.eye(8)[:, :1]
    state.start_trunk_increment_(2)
    x = mx.ones((1, 3, 8), dtype=mx.bfloat16)
    params = [mx.ones((2, 8)), mx.ones((8, 2)), mx.ones((8, 2))]

    def score(params, evaluate):
        select_gemma([state], 1, params)
        return evaluate(x).astype(mx.float32).sum()

    direct = mx.grad(score)(params, layer)
    recomputed = mx.grad(score)(params, CheckpointedLayer(layer))
    for expected, actual in zip(direct, recomputed, strict=True):
        assert mx.array_equal(expected, actual).item() and mx.any(actual != 0).item()
    assert mx.all(recomputed[0][:, 0] == 0).item()


@pytest.mark.parametrize('precision', ['bf16', '4bit'])
def test_qwen_all_layers_backpropagate_through_linear_and_full_attention(monkeypatch, precision):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    import gemma_mlx

    class Tokens:
        eos_token_id, pad_token_id = 1, 0

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[ord(c) for c in text])

    _, cfg = swarm.parse_run(['--config', str(swarm.ROOT / f'profiles/precision-{precision}.toml'),
                              '--agents', '4', '--wave', '4'])
    model = Model(ModelArgs('qwen3_5', dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=32, num_attention_heads=1,
        num_key_value_heads=1, head_dim=64, vocab_size=128, tie_word_embeddings=True,
        linear_num_value_heads=1, linear_num_key_heads=1, linear_key_head_dim=64, linear_value_head_dim=64)))
    model.set_dtype(mx.bfloat16)
    config = {}
    if precision == '4bit':
        config['quantization'] = dict(bits=4, group_size=64, mode='affine')
        nn.quantize(model, **config['quantization'])
    model.eval()
    monkeypatch.setattr(gemma_mlx, 'load_model', lambda path: (model, config))
    monkeypatch.setattr(gemma_mlx.AutoTokenizer, 'from_pretrained', lambda *a, **kw: Tokens())
    policy = gemma_mlx.FullQwenPolicy(cfg)
    assert len(policy.adapters) == 176
    for m in policy.adapters:
        assert m.B_pers.dtype == torch.bfloat16
        m.B_active_slice = torch.nn.Parameter(m.B_pers[:1].float())
        m.active_slot_ids = torch.tensor([0])
    loss = -policy.logprob('test', ' example', 1, 0)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(m.B_active_slice.grad.abs().max() > 0 for m in policy.adapters)
    assert not model.layers[0].linear_attn.training


def test_batch_keeps_player_weights_after_early_stop(monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import qwen_mlx as qwen
    from mlx_lm.models.cache import KVCache

    projection = qwen.PackedProjection(nn.QuantizedLinear(64, 8, bias=False))
    state = swarm.engine.Gemma4DualLoRALinear(projection, n_players=4)
    state.A_pers.fill_(1)
    for pid in range(4):
        state.B_pers[pid, pid] = 1

    class ToyModel:
        def make_cache(self):
            return [KVCache()]

        def __call__(self, inputs, cache):
            keys = inputs[:, None, :, None].astype(mx.float32)
            cache[0].update_and_fetch(keys, keys)
            return projection(mx.ones((*inputs.shape, 64)))

    cfg = swarm.QwenConfig(batch_size=3)
    tok = SimpleNamespace(pad_token_id=7, eos_token_id=2)
    monkeypatch.setattr(qwen.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tok)
    monkeypatch.setattr(qwen, 'load_model', lambda path: (ToyModel(), {}))
    monkeypatch.setattr(qwen, 'attach_adapters', lambda net, cfg: [state])
    policy = qwen.QwenPolicy(cfg)
    state.active_player_ids = torch.tensor([3, 2, 1])
    ids = torch.tensor([[7, 5, 6], [4, 5, 6], [7, 7, 6]])
    output = policy.generate(ids, ids != 7, 4, 0., 1., 7)
    assert output[:, 3:].tolist() == [[3] * 4, [2, 7, 7, 7], [1] * 4]


def test_config_overrides_preserve_schedule(tmp_path):
    path = tmp_path / 'run.toml'
    path.write_text('model = "qwen3.5-4b"\nagents = 128\nwave = 16\nbatch = 4\nrounds = 4\n')
    argv = ['--config', str(path)]
    _, compact = swarm.parse_run(argv)
    _, wide = swarm.parse_run(argv + ['--batch', '16'])
    assert compact.batch_size == 4 and wide.batch_size == 16
    assert compact.day_ticks == wide.day_ticks == 8
    assert compact.total_ticks == wide.total_ticks == 32
    assert compact.convocation_ticks == wide.convocation_ticks == 16
    assert swarm.batch_limit('qwen3.5-4b', 16, 50 * 1024**3) == 8
    assert swarm.batch_limit('qwen3.5-4b', 4, 100 * 1024**3) == 4
    for override in (['--agents', '127'], ['--batch', '17'], ['--model', 'gemma', '--agents', '16', '--batch', '5']):
        with pytest.raises(SystemExit):
            swarm.parse_run(argv + override)
    path.write_text('agnts = 32')
    with pytest.raises(SystemExit):
        swarm.parse_run(argv)


def test_omlx_empty_and_retokenized_completions(monkeypatch):
    import qwen_mlx

    cfg = swarm.QwenConfig(arm=swarm.ARMS['frozen'], backend='omlx')
    model = swarm.MODELS['qwen3.5-4b'].name
    responses = iter(['', 'abc'])

    def request(port, path, payload=None):
        if path == '/v1/models':
            return {'data': [{'id': model}]}
        assert payload['top_k'] == 0
        return {'model': model, 'choices': [{'text': next(responses)}], 'usage': {'completion_tokens': 2}}

    monkeypatch.setattr(qwen_mlx, 'omlx_request', request)
    tokenizer = SimpleNamespace(decode=lambda ids: 'prompt', encode=lambda text, **kwargs: list(text.encode()))
    monkeypatch.setattr(qwen_mlx.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    policy = qwen_mlx.QwenPolicy(cfg)
    assert policy.complete([7], None, 2, .75, .92) == []
    assert policy.complete([7], None, 2, .75, .92) == [97, 98]
    assert policy.served == 2


def test_omlx_fallback_on_wrong_model(monkeypatch):
    import qwen_mlx

    cfg = swarm.QwenConfig(arm=swarm.ARMS['frozen'])
    calls = []

    def request(port, path, payload=None):
        calls.append(path)
        if path == '/v1/models':
            return {'data': [{'id': swarm.MODELS['qwen3.5-4b'].name}]}
        return {'model': 'different-model', 'choices': [{'text': 'wrong'}]}

    monkeypatch.setattr(qwen_mlx, 'omlx_request', request)
    tokenizer = SimpleNamespace(decode=lambda ids: 'hello', pad_token_id=0, eos_token_id=1)
    monkeypatch.setattr(qwen_mlx.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    monkeypatch.setattr(qwen_mlx, 'load_model', lambda path: (object(), {}))
    monkeypatch.setattr(qwen_mlx, 'generate_step', lambda *a, **kw: [(23, None)])
    policy = qwen_mlx.QwenPolicy(cfg)
    for _ in range(2):
        assert policy.complete([7], None, 64, .75, .92) == [23]
    assert calls == ['/v1/models', '/v1/completions']
    assert policy.backend == 'mlx' and policy.served == 0
    cfg.backend = 'omlx'
    with pytest.raises(RuntimeError, match='Unexpected oMLX model'):
        qwen_mlx.QwenPolicy(cfg).complete([7], None, 64, .75, .92)
