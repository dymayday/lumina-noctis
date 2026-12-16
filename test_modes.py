import json
from types import SimpleNamespace

import pytest
import torch

import swarm
from benchmark import MODES, trials
from communities import Communities


def test_cache_comparison_reverses_each_pair(tmp_path):
    args = SimpleNamespace(seeds=[101, 202], out=tmp_path, compare_score_cache=True)
    runs = list(trials(args))
    assert len({folder for folder, *_ in runs}) == 12
    assert [(mode, cache) for _, mode, _, cache in runs[:6]] == [
        (mode, cache) for _, mode, _, cache in reversed(runs[6:])]
    assert {mode for _, mode, _, _ in runs} == set(MODES)
    for left, right in zip(runs[::2], runs[1::2], strict=True):
        assert left[1:3] == right[1:3] and {left[3], right[3]} == {'off', 'reference'}


@pytest.mark.parametrize('schedule', ['selected', 'eager'])
def test_exclusive_score_times(schedule, monkeypatch):
    import campaign

    phases = campaign.PhaseTimes()
    runner = SimpleNamespace(cfg=SimpleNamespace(scoring=schedule),
                             model=SimpleNamespace(score_seconds=dict(old_scoring=2., reference_scoring=3.)))
    monkeypatch.setattr(campaign.time, 'perf_counter', iter([1, 8, 10, 21]).__next__)
    with phases.measure('generation'):
        pass
    with phases.measure('training'):
        pass
    times = phases.snapshot(runner)
    assert times['generation'] == (5 if schedule == 'eager' else 7)
    assert times['training'] == (8 if schedule == 'eager' else 6)
    assert sum(times.values()) == 18


def test_profiles_and_guild_mapping(tmp_path):
    path = tmp_path / 'labs.toml'
    path.write_text('mode = "guilds"\nagents = 8\ncommunities = 2\nexchange_every = 3\nguilds = ["repair", "free"]')
    argv = ['--config', str(path)]
    _, cfg = swarm.parse_run(argv)
    assert cfg.convocation_ticks == 3 * cfg.day_ticks
    world = swarm.LocalWorld(n_players=8)
    network = Communities(world, cfg)
    left, right = world.players[:2]
    assert 'Prioritize repairing' in network.prompt(left)
    assert network.prompt(right) == swarm.scientific_prompt(network.site(right), right, version=3)
    assert 'Both formulas' in network.prompt(right)
    assert network.site(left) is network.site(world.players[2])
    _, override = swarm.parse_run(argv + ['--guilds', 'parameters,equations'])
    assert override.guilds == ('parameters', 'equations')
    for extra in (['--guilds', 'free'], ['--guilds', 'bogus,free'], ['--mode', 'archipelago'],
                  ['--communities', '3'], ['--exchange-every', '0']):
        with pytest.raises(SystemExit):
            swarm.parse_run(argv + extra)


def test_isolated_registry_and_verified_exchange():
    _, cfg = swarm.parse_run(['--mode', 'archipelago', '--agents', '12', '--communities', '3'])
    world = swarm.LocalWorld(n_players=12, require_lean_verification=True, strict_llm_authoring=True)
    network = Communities(world, cfg)
    network.start_tick(1)
    a, b, c = network.sites
    explorer, observer, replicator = world.players[:3]
    actions = [
        {'action': 'formalize_wild', 'phenom_id': 'wild_reed'},
        {'action': 'craft_instrument', 'instrument': 'calorimeter'},
        {'action': 'formalize_wild', 'phenom_id': 'wild_endo_salt'},
        {'action': 'propose_composition', 'recipient_id': 'seed_graded_reed',
         'donor_id': 'seed_endothermic_salt', 'target_challenge': 'zone2_magma_rift',
         'expr_real': '0.85 * x + 2.05 * y', 'lean_expr_int': 'p.1 + 2 * p.2',
         'params': {'fiber_angle_deg': 36.0, 'endo_flux_gain': 1.45}},
    ]
    for action in actions:
        outcome = a.apply_action(explorer, action)
    assert outcome['status'] == 'breakthrough_accepted'
    uid = outcome['comp_id']
    assert not b.registry and uid not in network.prompt(observer)
    assert b.apply_action(observer, actions[-1])['status'] == 'insufficient_registry_parents'
    assert 'rift' not in b.unlocked_zones
    for action in actions:
        repeat = c.apply_action(replicator, action)
    assert repeat['status'] == 'breakthrough_accepted' and repeat['comp_id'] != uid
    assert network.summary()['novel_u_perp_discoveries'] == 1
    assert network.summary()['registry_size'] == 3
    network.exchange(1)
    assert network.exchanges[-1]['imported'] == [[], ['seed_graded_reed', 'seed_endothermic_salt', uid], []]
    assert uid not in c.registry and repeat['comp_id'] in c.registry
    assert a.registry['seed_graded_reed'].downstream_citations == 1
    assert b.registry['seed_graded_reed'].downstream_citations == 0
    assert b.registry['seed_graded_reed'].unlocked_children_count == 0
    assert uid in network.prompt(observer) and 'rift' in b.unlocked_zones
    assert a.registry[uid] is not b.registry[uid]
    assert 'wild_reed' in b.discovered_wild_ids
    assert not b.global_instruments and not observer.notebook
    assert network.summary()['novel_u_perp_discoveries'] == 1
    assert b.novel_u_perp_count == 0 and b.total_lean_checks == 0
    network.exchange(2)
    assert network.exchanges[-1]['imported'] == [[], [], []]


@pytest.mark.parametrize('mode', ['principia', 'archipelago', 'guilds'])
def test_campaign_visibility_and_order(mode, tmp_path):
    from campaign import run_campaign
    from transformers import BatchEncoding

    argv = ['--mode', mode, '--model', 'qwen3.5-4b', '--agents', '8', '--wave', '2',
            '--rounds', '3', '--arm', 'frozen', '--out', str(tmp_path)]
    if mode != 'principia':
        argv += ['--communities', '2']
    _, cfg = swarm.parse_run(argv)
    prompts = []

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, batch, **kwargs):
            prompts.extend(batch)
            return BatchEncoding({'input_ids': torch.ones((len(batch), 1), dtype=torch.long)})

        def batch_decode(self, tokens, **kwargs):
            return [json.dumps({'action': 'formalize_wild', 'phenom_id': 'wild_reed'}), 'invalid']

    runner = object.__new__(swarm.QwenRun)
    runner.cfg = cfg
    runner.dev = torch.device('cpu')
    runner.tok = Tokenizer()
    runner.model = SimpleNamespace(format_prompt=lambda p: p, generate=lambda input_ids, **kwargs: input_ids.repeat(1, 2))
    runner.lora_modules = []
    runner.world = swarm.world_class(cfg.coordination_version)(n_players=8, strict_llm_authoring=True)
    runner.work_dir = tmp_path
    runner.canon_text_pairs = []
    runner._last_distilled_canon_len = 0
    runner.timeline = []
    runner.total_decisions = runner.total_tokens_generated = runner.valid_json_count = 0
    report = run_campaign(runner)
    entries = [json.loads(line) for line in (tmp_path / 'decisions.jsonl').read_text().splitlines()]
    assert [r['player'] for r in entries] == [p.player_id for p in runner.world.players] * 3
    assert report['json_parse_rate'] == .5 and report['old_policy_scores'] == 0
    assert 'seed_graded_reed:' not in prompts[1]
    assert ('seed_graded_reed:' in prompts[3]) == (mode == 'principia')
    assert 'seed_graded_reed:' in prompts[17]
    if mode != 'principia':
        assert report['exchanges'] == [{'tick': 8, 'imported': [[], ['seed_graded_reed']]}]
        assert {r['community'] for r in entries} == {1, 2}
        expected = ['conservative', 'parameters'] if mode == 'guilds' else [None, None]
        assert [r['guild'] for r in entries] == expected * 12
        assert all(p.startswith('Research strategy:') == (mode == 'guilds') for p in prompts)
