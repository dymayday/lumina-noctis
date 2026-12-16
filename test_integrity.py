from dataclasses import replace

import pytest

import swarm
from principia.world.seed_phenomena import build_wild_phenomena_catalog, synthesize_compositional_candidate


BEAM = dict(action='propose_composition', recipient_id='seed_graded_reed', donor_id='seed_endothermic_salt',
            target_challenge='zone2_magma_rift', expr_real='0.85*x + 2.05*y', lean_expr_int='p.1 + 2*p.2',
            params=dict(fiber_angle_deg=36, endo_flux_gain=1.45))
OPTICS = dict(BEAM, target_challenge='zone3_prism_caverns', recipient_id='seed_biolum_spore',
              donor_id='seed_bragg_quartz', expr_real='1.35*x + 42*y', lean_expr_int='2*p.1 + 2*p.2',
              params=dict(bragg_pairs=9))
POWER = dict(BEAM, target_challenge='zone4_piezo_peaks', recipient_id='seed_piezo_basalt',
             donor_id='seed_inductive_shunt', expr_real='2.75*x+250*y', lean_expr_int='2*p.1 + 3*p.2',
             params=dict(shunt_q=4.8))
NOVA = dict(BEAM, donor_id='seed_biolum_spore', expr_real='(482.5 + 171.8) / (1 + 0.001*x + 0.001*y) + 2400',
            lean_expr_int='(p.1 + p.2) + 2400', params=dict(fiber_angle_deg=30, endo_flux_gain=1))
KEPLER = dict(OPTICS, recipient_id='seed_graded_reed', donor_id='seed_biolum_spore',
              expr_real='0.5*x + 0.5*y', lean_expr_int='p.1 + p.2', params=dict(bragg_pairs=10))


def seeds():
    return {w.seed_diagram.comp_id: w.seed_diagram for w in build_wild_phenomena_catalog().values()}


def candidate(action):
    return synthesize_compositional_candidate(action, seeds(), 'author', 'test', strict_llm_authoring=True)


def rename(comp, index, name):
    key = comp.maps[index].map_id
    return replace(comp, maps=[replace(m, map_id=name) if m.map_id == key else m for m in comp.maps],
                   steps=[replace(s, map_id=name) if s.map_id == key else s for s in comp.steps])


@pytest.mark.parametrize('action, metric', [(NOVA, 777.78), (KEPLER, 70.6921)])
def test_assembly_cannot_supply_missing_mechanism(action, metric):
    solve = swarm.CHALLENGE_SOLVERS[action['target_challenge']]
    comp = candidate(action)
    outcome = solve(comp)
    assert not outcome.passed and not outcome.is_novel_u_perp
    assert outcome.simulated_pde_metric == pytest.approx(metric, abs=.01)
    assert outcome == solve(rename(comp, -1, 'neutral'))
    assert outcome == solve(rename(comp, -1, 'endo_bragg_piezo_supercond_inductive'))
    for key in ('seed_endothermic_salt', 'seed_bragg_quartz'):
        comp.maps.append(seeds()[key].maps[0])
    assert solve(comp) == outcome


@pytest.mark.parametrize('action', [BEAM, OPTICS])
def test_physics_requires_actual_wired_sources_and_success(action):
    solve = swarm.CHALLENGE_SOLVERS[action['target_challenge']]
    comp = candidate(action)
    outcome = solve(comp)
    assert outcome.passed and outcome.is_novel_u_perp
    assert solve(rename(rename(comp, 0, 'a'), 1, 'b_don4')) == outcome
    comp.maps[-1].expr_real = 'x + y'
    failed = solve(comp)
    assert not failed.passed and not failed.is_novel_u_perp
    comp.maps[-1].expr_real = action['expr_real']
    comp.maps[1].expr_real = 'x'
    assert not solve(comp).passed


def lab():
    world = swarm.LocalWorld(n_players=4, require_lean_verification=True, strict_llm_authoring=True)
    player = world.players[0]
    for action in [dict(action='formalize_wild', phenom_id='wild_reed'),
                   dict(action='formalize_wild', phenom_id='wild_spore'),
                   dict(action='craft_instrument', instrument='calorimeter'),
                   dict(action='formalize_wild', phenom_id='wild_endo_salt')]:
        world.apply_action(player, action)
    return world, player


@pytest.mark.parametrize('bad', [NOVA, KEPLER, dict(BEAM, expr_real='x + y'),
                                 dict(BEAM, expr_real='3100 + x + 0*y'),
                                 dict(BEAM, lean_expr_int='p.1 + p.2 + 9000')])
def test_invalid_claim_cannot_earn_credit_or_be_repaired(bad):
    world, player = lab()
    if bad is KEPLER:
        world.unlocked_zones.add('rift')
    before = set(world.unlocked_zones), set(world.registry), player.cumulative_reward
    result = world.apply_action(player, bad)
    assert result['status'] != 'breakthrough_accepted'
    world.apply_action(world.players[1], dict(action='repair_lean_proof'))
    assert not world.canon_training_examples and not world.novel_u_perp_count
    assert (world.unlocked_zones, world.registry.keys()) == before[:2]
    assert player.cumulative_reward <= before[2] and world.players[1].cumulative_reward <= 0
    assert not any(r.downstream_citations for r in world.registry.values())


def test_lean_statement_binds_predictions_and_parameters_even_during_repair():
    world, player = lab()
    assert world.apply_action(player, dict(BEAM, expr_real='x + y'))['status'] == 'lean_rejected_safe_block'
    ticket = world.proof_repair_queue[0]
    assembly = ticket.comp.maps[-1]
    assert 'prediction_at_operating_point' in ticket.certificate_code
    digest = swarm.lean_verifier.compute_statement_hash
    assert digest(ticket.comp.generate_certificate_lean()) == ticket.statement_sha256
    assembly.expr_real = BEAM['expr_real']
    changed = ticket.comp.generate_certificate_lean()
    assert digest(changed) != ticket.statement_sha256
    assert swarm.lean_verifier.verify_lean_certificate(changed).accepted
    assembly.params['fiber_angle_deg'] = 20
    assert digest(ticket.comp.generate_certificate_lean()) != digest(changed)
    result = world.apply_action(world.players[1], dict(action='repair_lean_proof'))
    assert result['status'] == 'proof_statement_changed'
    assert 'rift' not in world.unlocked_zones and not world.canon_training_examples


def test_evaluated_prediction_and_surrogate_must_both_use_the_parents():
    world, player = lab()
    for update in [dict(expr_real='0*x + 2.3*y'), dict(lean_expr_int='0*p.1 + 3*p.2'),
                   dict(expr_real='x + y + 1500'), dict(lean_expr_int='p.1 + p.2 + 1500'),
                   dict(lean_expr_int='2*p.1 + 2*p.2', expr_real='x + 1.35*y')]:
        result = world.apply_action(player, dict(BEAM, **update))
        assert result['status'] == 'lean_rejected_safe_block'
    assert world.verification['proposal'] == dict(checks=5, passes=0)
    for update in [dict(expr_real='x/y'), dict(expr_real='x**2 + y'), dict(params=dict(endo_flux_gain=-1)),
                   dict(lean_divisor=0), dict(lean_divisor=True)]:
        result = world.apply_action(player, dict(BEAM, **update))
        assert result['status'] in {'invalid_formula_divisor', 'unsupported_formula', 'parameter_out_of_range',
                                    'invalid_lean_divisor'}
    assert world.verification['proposal'] == dict(checks=5, passes=0)


def test_dead_branch_and_tunable_parameters_cannot_inject_mechanisms():
    comp = candidate(NOVA)
    donor = seeds()['seed_endothermic_salt']
    comp.maps.insert(0, donor.maps[0])
    comp.steps.insert(0, replace(donor.steps[0], out_var='unused'))
    solve = swarm.CHALLENGE_SOLVERS[NOVA['target_challenge']]
    assert solve(comp) == solve(candidate(NOVA))
    comp.maps.insert(0, replace(donor.maps[0], map_id='misc', params=dict(endo_flux_gain=2)))
    assert solve(comp) == solve(candidate(NOVA))


def test_progression_with_verified_supports_and_shared_training_filter(tmp_path):
    import json
    from types import SimpleNamespace
    from campaign import Rollout, apply_wave
    from communities import Communities

    world, player = lab()
    cfg = swarm.LocalConfig()
    network = Communities(world, cfg)
    runner = SimpleNamespace(world=world, cfg=cfg, work_dir=tmp_path, canon_text_pairs=[],
                             total_decisions=0, valid_json_count=0)

    def act(action):
        world.tick += 1
        row = Rollout(runner, player, 'test', json.dumps(action))
        apply_wave(runner, network, [row])
        return player.last_rollout

    assert act(dict(action='formalize_wild', phenom_id='wild_reed'))['status'] == 'seed_already_known'
    assert world.verification['seed'] == dict(checks=3, passes=3)
    beam = act(BEAM)
    assert beam['pde']['field_diagnostics']['additive_prediction'] < 2400
    act(dict(action='craft_instrument', instrument='spectrometer'))
    act(dict(action='formalize_wild', phenom_id='wild_bragg_quartz'))
    optics = act(OPTICS)
    assert optics['pde']['field_diagnostics']['without_bragg'] == pytest.approx(70.6921)
    assert 'r2_uncoupled_prior' not in optics['pde']
    act(dict(action='craft_instrument', instrument='oscilloscope'))
    for name in ('wild_piezo_basalt', 'wild_inductive_lode'):
        act(dict(action='formalize_wild', phenom_id=name))
    power = act(POWER)
    assert power['status'] == 'breakthrough_accepted'
    assert power['pde']['field_diagnostics']['without_piezo'] >= 2500
    assert not power['pde']['is_novel_u_perp']
    assert len(runner.canon_text_pairs) == len(world.canon_training_examples) == 2
    act(dict(action='formalize_wild', phenom_id='wild_supercond'))
    collider = dict(BEAM, target_challenge='zone5_horizon_collider', recipient_id=power['comp_id'],
                    donor_id='seed_supercond_perov', expr_real='0.35*x+1.15*y',
                    lean_expr_int='p.1 + 5*p.2', lean_divisor=3,
                    params=dict(bragg_pairs=9, fiber_angle_deg=36, shunt_q=4.8, endo_flux_gain=1.45))
    assert act(collider)['status'] == 'missing_collider_support'
    assert act(dict(collider, support_ids=[beam['comp_id']]*2))['status'] == 'invalid_collider_support'
    result = act(dict(collider, support_ids=[beam['comp_id'], optics['comp_id']]))
    assert result['status'] == 'breakthrough_accepted' and world.horizon_collider_ignited
    assert world.verification['proposal'] == dict(checks=4, passes=4)
    assert len(runner.canon_text_pairs) == len(world.canon_training_examples) == world.novel_u_perp_count == 3


def test_replay_requires_known_simulator():
    from evidence.check_evidence import ArchivedWorld, replay_world

    assert replay_world({}) is ArchivedWorld
    assert replay_world(dict(simulator_version=swarm.SIMULATOR_VERSION)) is swarm.SimulatorV2World
    assert replay_world(vars(swarm.LocalConfig())) is swarm.SyntaxWorld
    assert replay_world(vars(swarm.LocalConfig(coordination_version=4))) is swarm.AutonomousWorld
    assert replay_world(vars(swarm.LocalConfig(coordination_version=3))) is swarm.LocalWorld
    with pytest.raises(ValueError, match='Unsupported coordination'):
        replay_world(dict(simulator_version=swarm.SIMULATOR_VERSION, coordination_version=99))
    with pytest.raises(ValueError, match='Unsupported simulator'):
        replay_world(dict(simulator_version=99))


def test_irrelevant_parameters_and_rewording_do_not_create_new_discoveries():
    world, player = lab()
    first = world.apply_action(player, BEAM)
    assert first['status'] == 'breakthrough_accepted'
    world.tick += 1
    repeated = world.apply_action(world.players[1], dict(BEAM, params={**BEAM['params'], 'bragg_pairs': 9}))
    assert repeated['status'] == 'replicated_existing'
    world.tick += 1
    repeated = world.apply_action(world.players[2], dict(BEAM, expr_real='0.85 * x + 2.05 * y'))
    assert repeated['status'] == 'replicated_existing'
    assert world.novel_u_perp_count == len(world.canon_training_examples) == 1
    assert world.registry['seed_graded_reed'].downstream_citations == 1
    world.tick += 1
    changed = world.apply_action(world.players[3], dict(BEAM, params={**BEAM['params'], 'fiber_angle_deg': 30}))
    assert changed['status'] == 'breakthrough_accepted'


@pytest.fixture
def power_lab():
    world, player = lab()
    world.unlocked_zones.update(['rift', 'caverns'])
    world.apply_action(player, dict(action='craft_instrument', instrument='oscilloscope'))
    for name in ('wild_piezo_basalt', 'wild_inductive_lode'):
        assert world.apply_action(player, dict(action='formalize_wild', phenom_id=name))['status'] == 'seed_formalized'
    return world, player


def test_surge_alone_reaches_target_so_coupling_earns_no_novelty(power_lab):
    world, player = power_lab
    outcome = world.apply_action(player, dict(POWER, params=dict(shunt_q=3.2)))
    assert outcome['status'] == 'breakthrough_accepted'
    pde = outcome['pde']
    diagnostics = pde['field_diagnostics']
    assert max(diagnostics[k] for k in ('without_piezo', 'without_inductive', 'additive_prediction')) < 2500
    assert diagnostics['without_both'] > pde['simulated_pde_metric'] >= 2500
    assert not pde['is_novel_u_perp']
    assert not world.canon_training_examples and world.novel_u_perp_count == 0


def test_unused_cooling_gain_cannot_duplicate_a_power_design(power_lab):
    world, player = power_lab
    first = world.apply_action(player, dict(POWER, params=dict(shunt_q=3.2, endo_flux_gain=.5)))
    assert first['status'] == 'breakthrough_accepted'
    world.tick += 1
    repeat = world.apply_action(player, dict(POWER, params=dict(shunt_q=3.2, endo_flux_gain=1.5)))
    assert first['pde'] == repeat['pde']
    assert repeat['status'] == 'replicated_existing'
    assert world.registry['seed_piezo_basalt'].downstream_citations == 1


def test_wired_but_unused_stalk_cannot_duplicate_a_beam():
    world, player = lab()
    world.apply_action(player, dict(action='formalize_wild', phenom_id='wild_phototrop'))
    first = world.apply_action(player, BEAM)
    world.tick += 1
    extra = dict(BEAM, recipient_id=first['comp_id'], donor_id='seed_phototropic_stalk',
                 expr_real='0.9*x + 0.5*y', lean_expr_int='3*p.1 + 3*p.2', lean_divisor=4)
    repeat = world.apply_action(player, extra)
    assert first['pde']['field_diagnostics'] == repeat['pde']['field_diagnostics']
    assert repeat['status'] == 'replicated_existing'
    assert world.novel_u_perp_count == len(world.canon_training_examples) == 1
