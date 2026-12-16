import json

import pytest

from observatory import collect


def test_paper_replay_uses_executed_actions_and_retains_raw_generations(tmp_path):
    settings = dict(agents=4, wave=2, rounds=1, protocol='paper', seed=101, model='gemma')
    (tmp_path / 'schedule.json').write_text(json.dumps(dict(arms=['dual'], settings=settings)))
    folder = tmp_path / 'dual'
    folder.mkdir()
    cfg = dict(arm='1_dual_lora_lean', coordination_version=7, simulator_version=1, mode='principia', seed=101)
    (folder / 'config.json').write_text(json.dumps(cfg))
    checks = dict(seed=dict(checks=2, passes=2), proposal=dict(checks=0, passes=0), repair=dict(checks=0, passes=0))
    step = dict(tick=2, elapsed_sec=1, personal_updates=[], verification=checks, unlocked_zones=['valley'],
                lora_phylogeny=dict(trunk_frob=0), total_tokens_generated=50)
    (folder / 'live_status_1_dual_lora_lean.json').write_text(json.dumps(dict(timeline=[step])))
    seed = dict(phenom_id='wild_reed')
    proposal = dict(action='FormalGen', recipient_id=' seed_graded_reed [beam]', donor_id='seed_biolum_spore')
    actions = [('Lyra-001', seed, 'formalize_wild', 'seed_formalized', .35),
               ('Kael-002', seed, 'formalize_wild', 'already_known_or_failed', 0),
               ('Ada-003', proposal, 'propose_composition', 'insufficient_registry_parents', 0),
               ('Faraday-004', None, None, 'invalid_json', -.08)]
    rows = [dict(player=name, tick=i // 2 + 1, completion='Draft ' + json.dumps(choice)[:-1] + ',}' if choice else '...',
                 choice=choice, action=action, status=status, reward=reward, pde=None)
            for i, (name, choice, action, status, reward) in enumerate(actions)]
    (folder / 'decisions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    data = collect(tmp_path)
    assert data['protocol'] == 'paper' and data['audit'] is None
    campaign = data['campaign']
    assert campaign['issue'] is None
    assert campaign['rounds'][0]['registered'] == {'Lyra-001': 'seed_graded_reed'}
    assert campaign['rounds'][0]['references'] == [[0, 2, 'seed_graded_reed']]
    assert campaign['rows'][2][2] == rows[2]['completion']
    assert campaign['rows'][2][6] == dict(proposal, action='propose_composition', recipient_id='seed_graded_reed',
                                         target_challenge='zone2_magma_rift')
    assert campaign['rows'][3][6]['action'] is None


def test_references_require_visible_parents_and_mentoring_uses_cumulative_reward(tmp_path):
    agents = ['Lyra-001', 'Kael-002', 'Ada-003', 'Faraday-004']
    seed = dict(action='formalize_wild', phenom_id='wild_reed')
    claim = dict(action='propose_composition', recipient_id='seed_graded_reed', donor_id='seed_biolum_spore',
                 target_challenge='zone2_magma_rift', params=dict(fiber_angle_deg=15, endo_flux_gain=1))
    tool = dict(action='craft_instrument', instrument='calorimeter')
    repair = dict(action='repair_lean_proof', proof_patches={'behavioral': 'decide'})
    actions = [(seed, 'seed_formalized', .35), (claim, 'insufficient_registry_parents', 0),
               (tool, 'instrument_crafted', .65), (claim, 'insufficient_registry_parents', 0),
               (claim, 'insufficient_registry_parents', 0), (repair, 'no_pending_lean_ticket', -.02),
               (claim, 'insufficient_registry_parents', 0), (repair, 'no_pending_lean_ticket', -.02)]
    folder = tmp_path / 'dual'
    folder.mkdir()
    settings = dict(agents=4, wave=2, rounds=2, protocol='neutral', seed=101, model='qwen3.5-4b')
    (tmp_path / 'schedule.json').write_text(json.dumps(dict(arms=['dual'], settings=settings)))
    (folder / 'config.json').write_text(json.dumps(dict(arm='1_dual_lora_lean', coordination_version=4,
                                                       simulator_version=2, mode='principia', seed=101)))
    steps = [dict(tick=tick, elapsed_sec=tick, personal_updates=[], verification=dict(
        seed=dict(checks=1, passes=1), proposal=dict(checks=0, passes=0), repair=dict(checks=0, passes=0)),
        unlocked_zones=['valley'], lora_phylogeny=dict(trunk_frob=0), total_tokens_generated=50) for tick in [2, 4]]
    steps[-1]['convocation'] = dict(apprentices_crossed=2)
    log = folder / 'live_status_1_dual_lora_lean.json'
    log.write_text(json.dumps(dict(timeline=steps)))
    rows = [dict(player=agents[i%4], tick=i//2+1, completion=json.dumps(c), status=status, reward=reward, pde=None)
            for i, (c, status, reward) in enumerate(actions)]
    (folder / 'decisions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    first, second = collect(tmp_path)['campaign']['rounds']
    assert first['references'] == [[0, 3, 'seed_graded_reed']]
    assert second['references'] == [[0, 2, 'seed_graded_reed']]
    assert not first['mentors'] and second['mentors'] == [[2, 1], [0, 3]]
    assert second['roles'] == ['seed', 'default', 'instrument', 'default']
    steps[-1]['convocation']['apprentices_crossed'] = 1
    log.write_text(json.dumps(dict(timeline=steps)))
    assert collect(tmp_path)['campaign']['rounds'][-1]['mentors'] is None


def test_accepted_lineage_keeps_direct_authors_separate_from_draft_references():
    import swarm
    from observations import replay
    from test_integrity import BEAM

    lab = swarm.AutonomousWorld(n_players=4, strict_llm_authoring=True)
    choices = [dict(action='formalize_wild', phenom_id='wild_reed'),
               dict(action='craft_instrument', instrument='calorimeter'),
               dict(action='formalize_wild', phenom_id='wild_endo_salt'), BEAM]
    lines = []
    for tick, (player, choice) in enumerate(zip(lab.players, choices, strict=True), 1):
        lab.tick = tick
        result = lab.apply_action(player, choice)
        lines.append(json.dumps(dict(player=player.player_id, tick=tick, completion=json.dumps(choice),
                                     status=result['status'], reward=player.direct_reward_day,
                                     pde=result.get('pde'))).encode())
    frame, = replay(tuple(lines), 4, 1, 101, 4)
    assert frame['lineage'] == [[0, 3, 'seed_graded_reed'], [2, 3, 'seed_endothermic_salt']]
    assert frame['roles'] == ['seed', 'instrument', 'seed', 'discovery']


def test_adapter_tree_matches_the_saved_round_and_excludes_untouched_agents(tmp_path):
    import torch
    from observations import adapter_tree

    cfg = dict(arm='1_dual_lora_lean', backend='mlx', seed=101, n_players=4, players_per_wave=2,
               r_pers=1, simulator_version=2, coordination_version=4)
    path = tmp_path / 'round-state.pt'
    rows = [b'a', b'b', b'c', b'd']
    history = [dict(tick=2)]
    weights = torch.tensor([[1., 0., 2., 0.], [0., 0., .1, 1.]] + [[0.] * 4] * 5)
    torch.save(dict(version=1, config=cfg, timeline=json.dumps(history), tick=2, decisions=b'a\nb\nc\nd\n',
                    layers=[dict(factors=dict(B_pers=b[:, None, None])) for b in weights]), path)
    tree = adapter_tree(path, cfg, history + [dict(tick=4)], rows * 2)
    assert tree['round'] == 1 and tree['active'] == [0, 2, 3]
    assert tree['projections'] == 7 and tree['stride'] == 1
    assert tree['nearest'] == [2, 0, 2]
    assert set(tree['branches'][0]) == {0, 1}
    assert tree['profiles'][1] == pytest.approx([2 / 4.01**.5, .1 / 4.01**.5, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match='does not match'):
        adapter_tree(path, cfg, history, list(reversed(rows)))


@pytest.mark.parametrize('runtime', [dict(device='mps'), dict(device='cpu', backend='mlx', personal_storage='bfloat16')])
def test_gemma_tree_uses_the_released_every_sixth_projection_sample(tmp_path, runtime):
    import torch
    from observations import adapter_tree

    cfg = dict(arm='1_dual_lora_lean', **runtime, seed=101, n_players=2, players_per_wave=2,
               r_pers=1, simulator_version=2, coordination_version=5)
    path = tmp_path / 'round-state.pt'
    history = [dict(tick=1)]
    weights = torch.zeros(258, 2, 1, 1, dtype=torch.bfloat16)
    weights[0, 0] = 3
    weights[252, 0] = 4
    weights[6, 1] = 2
    weights[257, 1] = 100
    torch.save(dict(version=1, config=cfg, timeline=json.dumps(history), tick=1, decisions=b'a\nb\n',
                    layers=[dict(factors=dict(B_pers=b)) for b in weights]), path)
    tree = adapter_tree(path, cfg, history, [b'a', b'b'])
    assert tree['projections'] == 43 and tree['stride'] == 6
    assert tree['profiles'][0] == pytest.approx([.6] + [0.] * 41 + [.8])
    assert tree['profiles'][1] == pytest.approx([0., 1.] + [0.] * 41)


@pytest.mark.parametrize('precision', ['bf16', '4bit'])
def test_all_layer_qwen_samples_every_sixth_bf16_projection_and_matches_precision(tmp_path, precision):
    import torch
    from observations import adapter_tree

    cfg = dict(arm='1_dual_lora_lean', backend='mlx', device='cpu', seed=101, n_players=2, players_per_wave=2,
               r_pers=1, simulator_version=2, coordination_version=5, adapter_scope='all', precision=precision)
    history = [dict(tick=1)]
    path = tmp_path / 'round-state.pt'
    weights = torch.zeros(176, 2, 1, 1, dtype=torch.bfloat16)
    weights[0, 0] = 3
    weights[174, 0] = 4
    weights[6, 1] = 2
    weights[175, 1] = 100
    layers = [dict(factors=dict(B_pers=b)) for b in weights]

    def checkpoint(config, projections):
        torch.save(dict(version=1, config=config, timeline=json.dumps(history), tick=1, decisions=b'a\nb\n',
                        layers=projections), path)
        return adapter_tree(path, config, history, [b'a', b'b'])

    tree = checkpoint(cfg, layers)
    assert tree['projections'] == 30 and tree['stride'] == 6
    assert tree['profiles'][0] == pytest.approx([.6] + [0.] * 28 + [.8])
    assert tree['profiles'][1] == pytest.approx([0., 1.] + [0.] * 28)
    other = '4bit' if precision == 'bf16' else 'bf16'
    with pytest.raises(ValueError, match='does not match'):
        adapter_tree(path, dict(cfg, precision=other), history, [b'a', b'b'])
    for changes in [dict(precision='fp32'), dict(precision=None), dict(adapter_scope='last'), dict(device='mps')]:
        with pytest.raises(ValueError, match='layout'):
            checkpoint(dict(cfg, **changes), layers)
    for count in (7, 175, 258):
        with pytest.raises(ValueError, match='layout'):
            checkpoint(cfg, (layers * 2)[:count])
    layers[-1]['factors']['B_pers'] = weights[-1].float()
    with pytest.raises(ValueError, match='precision'):
        checkpoint(cfg, layers)


@pytest.mark.parametrize('model, options, precision, count', [
    ('gemma', {}, 'bf16', 258),
    ('qwen3.5-4b', {}, '4bit', 7),
    ('qwen3.5-4b', dict(precision='bf16', adapter_scope='all'), 'bf16', 176),
    ('qwen3.5-4b', dict(precision='4bit', adapter_scope='all'), '4bit', 176),
])
def test_dashboard_reports_scheduled_backbone_and_projection_count(tmp_path, model, options, precision, count):
    settings = dict(agents=4, wave=2, rounds=2, protocol='neutral', seed=101, model=model, **options)
    (tmp_path / 'schedule.json').write_text(json.dumps(dict(arms=['dual'], settings=settings)))
    data = collect(tmp_path)
    assert (data['precision'], data['projections']) == (precision, count)
    folder = tmp_path / 'dual'
    folder.mkdir()
    (folder / 'config.json').write_text(json.dumps(dict(arm='1_dual_lora_lean', adapter_scope='all',
                                                       precision='bf16' if precision == '4bit' else '4bit')))
    with pytest.raises(ValueError, match='schedule'):
        collect(tmp_path)
