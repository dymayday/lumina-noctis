import json
from types import SimpleNamespace

import pytest

import swarm
from campaign import Rollout, apply_wave
from communities import Communities
from evidence.check_evidence import replay_world
from principia.world.archipelago import PrincipiaWorld


def test_paper_uses_released_prompts_actions_and_rewards():
    _, cfg = swarm.parse_run([])
    assert (cfg.coordination_version, cfg.simulator_version) == (7, 1)
    world = replay_world(vars(cfg))(n_players=4, strict_llm_authoring=True)
    original = PrincipiaWorld(n_players=4, strict_llm_authoring=True)
    controls = Communities(world, cfg)
    beam = json.loads((swarm.ROOT / 'evidence/paper-dual.json').read_text())['discoveries'][0]['proposal']
    for tick, choice in enumerate([
        {}, dict(action='formalize_wild', phenom_id='wild_reed'),
        dict(action='craft_instrument'), dict(action='formalize_wild', phenom_id='wild_endo_salt'),
        dict(action='repair_lean_proof', proof_patches={'domain': 'omega'}),
        dict(beam, lean_expr_int='p.1 - p.2'), dict(action='repair_lean_proof', name='retry'), beam,
    ], 1):
        controls.start_tick(tick)
        original.tick = tick
        player, peer = world.players[0], original.players[0]
        assert controls.prompt(player) == swarm.engine.build_scientific_player_prompt(original, peer)
        assert world.parse_decision('draft ' + json.dumps(choice)) == choice
        result = world.apply_action(player, choice)
        expected = original.execute_player_decision(peer, choice)
        assert result == expected
        assert (player.notebook, player.direct_reward_day, player.cumulative_reward) == (
            peer.notebook, peer.direct_reward_day, peer.cumulative_reward)
        snapshot = world.snapshot_summary()
        assert snapshot.pop('verification') == world.verification
        assert snapshot == original.snapshot_summary()
    assert result['status'] == 'breakthrough_accepted'
    assert world.verification['repair']['checks'] == 1
    with pytest.raises(ValueError):
        replay_world(dict(coordination_version=7, simulator_version=2))
    with pytest.raises(ValueError):
        replay_world(dict(coordination_version=6, simulator_version=1))


def test_paper_guards_nonfinite_settings_and_preserves_release_defaults():
    world = swarm.PaperWorld(n_players=4, strict_llm_authoring=True, require_lean_verification=False)
    player = world.players[0]
    for choice in [dict(action='formalize_wild', phenom_id='wild_reed'), dict(action='craft_instrument'),
                   dict(action='formalize_wild', phenom_id='wild_endo_salt')]:
        world.apply_action(player, choice)
    beam = json.loads((swarm.ROOT / 'evidence/paper-dual.json').read_text())['discoveries'][0]['proposal']
    for params in [dict(params={'fiber_angle_deg': 'Infinity'}), dict(params={}, endo_flux_gain='nan'),
                   dict(params={'shunt_q': 1e308})]:
        assert world.apply_action(player, {**beam, **params})['status'] == 'unsupported_local_input'
    assert world.apply_action(player, dict(beam, fiber_angle_deg='inf'))['status'] == 'breakthrough_accepted'


def test_paper_distills_non_novel_accepted_designs(tmp_path):
    cfg = swarm.parse_run(['--protocol', 'paper'])[1]
    world = swarm.PaperWorld(n_players=4, strict_llm_authoring=True)
    world.execute_player_decision = lambda player, action: dict(
        status='breakthrough_accepted', pde=dict(is_novel_u_perp=False))
    runner = SimpleNamespace(world=world, cfg=cfg, work_dir=tmp_path, canon_text_pairs=[],
                             total_decisions=0, valid_json_count=0)
    row = Rollout(runner, world.players[0], 'prompt', 'text {"action":"propose_composition",}')
    apply_wave(runner, Communities(world, cfg), [row])
    assert runner.canon_text_pairs == [('prompt', '{"action": "propose_composition"}')]
