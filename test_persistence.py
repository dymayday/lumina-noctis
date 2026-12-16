import json
import tomllib
from unittest.mock import Mock

import pytest

import study
import swarm
from communities import Communities
from evidence.check_evidence import replay_world
from test_integrity import BEAM
from study import ARMS, action_persistence


def test_neutral_protocol_observes_without_directing_or_editing():
    _, cfg = swarm.parse_run(['--protocol', 'neutral'])
    assert cfg.coordination_version == 4
    world = replay_world(vars(cfg))(n_players=4, strict_llm_authoring=True)
    network = Communities(world, cfg)
    network.start_tick(1)
    player, peer = world.players[:2]
    prompt = network.prompt(player)
    assert prompt.replace(player.player_id, peer.player_id) == network.prompt(peer)
    for advice in ('Search focus', 'quarter', 'QueueState', 'Prioritize', 'e.g.', '"fiber_angle_deg":10.0'):
        assert advice not in prompt
    assert 'fiber_angle_deg in [0,60]' in prompt and '"lean_divisor":' in prompt
    assert world.parse_decision('{"action":"formalize_wild",}') is None
    assert world.parse_decision('{} {}') is None
    assert world.parse_decision('{"action":"craft_instrument","action":"formalize_wild"}') is None
    assert world.apply_action(player, {'action': 'repair_lean_proof'})['status'] == 'missing_proof_patch'
    assert world.apply_action(player, {'action': 'formalize_wild'})['status'] == 'unavailable_phenomenon'
    for action in [dict(action='formalize_wild', phenom_id='wild_reed'),
                   dict(action='craft_instrument', instrument='calorimeter'),
                   dict(action='formalize_wild', phenom_id='wild_endo_salt')]:
        world.apply_action(player, action)
    reverse = dict(BEAM, recipient_id=BEAM['donor_id'], donor_id=BEAM['recipient_id'],
                   expr_real='2.05*y + 0.85*x', lean_expr_int='p.1*773 + p.2*2327')
    assert world.apply_action(player, reverse)['status'] == 'lean_rejected_safe_block'
    assert world.proof_repair_queue[0].comp.parent_comp_ids == [reverse['recipient_id'], reverse['donor_id']]
    network.start_tick(2)
    assert '2327' in network.prompt(player)
    assert '2327' not in network.prompt(peer) and 'Local drafts' not in network.prompt(peer)
    assert 'lean_rejected_safe_block' in network.prompt(player)
    assert not world.canon_training_examples
    submitted = dict(operator='crossover', **BEAM)
    assert world.apply_action(player, submitted)['status'] == 'breakthrough_accepted'
    network.start_tick(3)
    notebook = network.prompt(player).split('YourLabNotebook: ')[1].splitlines()[0]
    assert repr(player.notebook[-1]) in notebook and '"endo_flux_gain":1.45' in notebook


def test_syntax_examples_and_private_feedback_leave_proposals_and_rewards_unchanged():
    _, cfg = swarm.parse_run(['--protocol', 'syntax'])
    assert cfg.coordination_version == 5
    world = replay_world(vars(cfg))(n_players=4, strict_llm_authoring=True)
    network = Communities(world, cfg)
    network.start_tick(1)
    player, peer = world.players[:2]
    prompt = network.prompt(player)
    original = swarm.engine.build_scientific_player_prompt(world, player)
    assert original[original.index('"expr_real":'):original.index('"params":')] in prompt
    assert all(key not in prompt for key in ('Search focus', 'QueueState', '"fiber_angle_deg":10.0', 'Local drafts'))
    for action in [dict(action='formalize_wild', phenom_id='wild_reed'),
                   dict(action='craft_instrument', instrument='calorimeter'),
                   dict(action='formalize_wild', phenom_id='wild_endo_salt')]:
        world.apply_action(player, action)
    start = player.direct_reward_day
    bad = dict(BEAM, lean_expr_int='(x * y) / 2', lean_divisor=2)
    assert world.apply_action(player, bad)['status'] == 'invalid_lean_syntax'
    assert bad['lean_expr_int'] == '(x * y) / 2' and bad['lean_divisor'] == 2
    assert world.apply_action(player, dict(BEAM, expr_real='seed_graded_reed + y'))['status'] == 'invalid_formula_syntax'
    assert player.direct_reward_day == pytest.approx(start - .12)
    assert world.verification['proposal']['checks'] == 0 and not world.canon_training_examples
    network.start_tick(2)
    own = network.prompt(player)
    for detail in ('(x * y) / 2', 'Division inside lean_expr_int', 'Registry IDs', 'seed_graded_reed + y'):
        assert detail in own and detail not in network.prompt(peer)
    assert world.apply_action(player, dict(BEAM))['status'] == 'breakthrough_accepted'


def test_primary_schedule_runs_only_the_full_swarm():
    assert ARMS == ('dual',)
    _, cfg = swarm.parse_run(['--config', str(swarm.ROOT / 'profiles/persistent.toml'), '--round-checkpoints'])
    assert cfg.coordination_version == 7 and cfg.simulator_version == 1
    assert cfg.mode == 'principia' and cfg.backend == 'mlx'
    assert cfg.n_players == 256 and cfg.players_per_wave == cfg.batch_size == 16
    assert cfg.day_ticks == 16 and cfg.total_ticks == 512 and cfg.convocation_ticks == 32
    assert cfg.max_new_tokens == 512 and cfg.arm == swarm.ARMS['dual']
    with pytest.raises(SystemExit):
        swarm.parse_run(['--mode', 'guilds', '--protocol', 'neutral'])


def test_four_bit_waits_for_completed_bf16_replay(tmp_path, monkeypatch):
    previous, out = tmp_path / 'qwen', tmp_path / 'qwen-4bit'
    for folder, profile in [(previous, study.BF16_PROFILE), (out, study.FOUR_BIT_PROFILE)]:
        saved = folder / 'source' / study.PROFILE
        saved.parent.mkdir(parents=True)
        saved.write_text((study.ROOT / profile).read_text())
        settings = tomllib.loads(saved.read_text())
        study.save(folder / 'schedule.json', dict(arms=study.ARMS, settings=settings))
    run = Mock()
    monkeypatch.setattr(study, 'run_study', run)
    (previous / 'lock').touch()
    (previous / 'dual').mkdir()
    _, cfg = swarm.parse_run(['--config', str(previous / 'source' / study.PROFILE), '--round-checkpoints'])
    study.save(previous / 'dual/config.json', vars(cfg))
    with (out / 'lock').open('a') as lock:
        for status, replay in [('running', True), ('stopped', True), ('completed', False)]:
            study.save(previous / 'status.json', dict(status=status, completed=1))
            study.save(previous / 'summary.json', [dict(trial='dual', replay_passed=replay)])
            with pytest.raises(RuntimeError):
                study.follow_qwen(out, out / 'source', lock)
            assert json.loads((out / 'status.json').read_text())['status'] == 'stopped'
        run.assert_not_called()
        study.save(previous / 'summary.json', [dict(trial='dual', replay_passed=True)])
        study.follow_qwen(out, out / 'source', lock)
        run.assert_called_once_with(out, out / 'source', lock, wait_for_quiet=True)


def test_queue_protocol_restores_only_the_released_queue_line_as_prerequisites_change():
    _, cfg = swarm.parse_run(['--protocol', 'queue'])
    world = replay_world(vars(cfg))(n_players=4, strict_llm_authoring=True)
    network = Communities(world, cfg)
    player = world.players[0]
    actions = [dict(action='formalize_wild', phenom_id='wild_reed'),
               dict(action='formalize_wild', phenom_id='wild_spore'),
               dict(action='formalize_wild', phenom_id='wild_phototrop'),
               dict(action='craft_instrument', instrument='calorimeter'),
               dict(action='formalize_wild', phenom_id='wild_endo_salt'),
               dict(action='craft_instrument', instrument='spectrometer')]
    seen = set()
    for tick, action in enumerate([None, *actions], 1):
        network.start_tick(tick)
        if action:
            world.apply_action(player, action)
        original = swarm.engine.build_scientific_player_prompt(world, player)
        queue = next(line for line in original.splitlines() if line.startswith('QueueState:'))
        seen.add(queue)
        new = network.prompt(player)
        assert new.count(queue) == 1
        assert new.replace(queue + '\n', '') == swarm.scientific_prompt(world, player, version=5)
    assert len(seen) == 3


def test_action_persistence_distinguishes_specialization_from_wave_wide_repetition():
    propose, repair = 'propose_composition', 'repair_lean_proof'
    repeated = [[propose, propose, repair, repair]] * 4
    assert action_persistence(repeated, wave=2)['excess'] == 0
    mixed = [[propose, repair, propose, repair]] * 4
    result = action_persistence(mixed, wave=2)
    assert result['same_agent'] == 1 and result['excess'] == .5
    assert action_persistence([['unclassified'] * 4] * 4, wave=2)['same_agent'] == 0
