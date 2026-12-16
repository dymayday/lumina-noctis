import json

import swarm
from communities import Communities
from test_integrity import BEAM, lab


def test_parameter_examples_removed_and_search_varies_within_wave():
    cfg = swarm.QwenConfig(coordination_version=3, n_players=16, players_per_wave=16)
    world = swarm.LocalWorld(n_players=16, require_lean_verification=True, strict_llm_authoring=True)
    network = Communities(world, cfg)
    network.start_tick(1)
    prompts = [network.prompt(p) for p in world.players]
    assert all('"fiber_angle_deg":10.0' not in text and '"endo_flux_gain":0.5' not in text for text in prompts)
    assert all('e.g.' not in text and 'ParameterSearchRanges:' in text and 'JSON:' in text for text in prompts)
    assert all('integers, + - * and parentheses only' in text and '"lean_divisor":' in text for text in prompts)
    suggestions = [text.split('Search focus: ')[1].splitlines()[0] for text in prompts]
    assert len(set(suggestions)) == 16
    network.start_tick(2)
    assert suggestions[0] not in network.prompt(world.players[0])


def test_completed_wave_shares_verified_failure_without_editing_the_action():
    world, player = lab()
    network = Communities(world, swarm.LocalConfig(coordination_version=3, n_players=4, players_per_wave=2))
    network.start_tick(1)
    failed = dict(BEAM, expr_real='0.92*x + 2.01*y', params=dict(fiber_angle_deg=17, endo_flux_gain=.29))
    original = json.dumps(failed)
    prompts = [network.prompt(p) for p in world.players[:2]]
    outcome = world.apply_action(player, failed)
    assert outcome['status'] == 'ood_contraption_explosion'
    assert json.dumps(failed) == original
    assert all('2.01' not in text for text in prompts)
    network.start_tick(2)
    next_prompt = network.prompt(world.players[2])
    assert '2.01' in next_prompt and 'p.1 + 2*p.2' in next_prompt and player.player_id in next_prompt
    assert 'ood_contraption_explosion' in next_prompt
    assert not world.canon_training_examples and not world.novel_u_perp_count
    world.burn_academy_library_()
    assert '2.01' not in network.prompt(world.players[3])


def test_failed_drafts_are_counted_locally_without_publishing_arbitrary_text():
    cfg = swarm.LocalConfig(coordination_version=3, n_players=8, mode='archipelago', communities=2, players_per_wave=4)
    world = swarm.LocalWorld(n_players=8)
    network = Communities(world, cfg)
    a, b = network.sites
    network.start_tick(1)
    for site in (a, b):
        for phenom in ('wild_reed', 'wild_spore'):
            site.apply_action(site.players[0], dict(action='formalize_wild', phenom_id=phenom))
    rejected = dict(BEAM, donor_id='seed_biolum_spore', expr_real='x+y # agent supplied text')
    for player in a.players[:2]:
        assert a.apply_action(player, rejected)['status'] == 'missing_physical_mechanism'
    network.start_tick(2)
    local = network.prompt(a.players[2])
    assert 'missing_physical_mechanism' in local and '2 proposals' in local
    assert 'Missing mechanism reported for seed_graded_reed + seed_biolum_spore' in local
    assert 'agent supplied text' not in local
    other = network.prompt(b.players[2])
    assert 'missing_physical_mechanism' not in other and 'Missing mechanism reported' not in other


def test_no_fallback_experiment_for_missing_or_unavailable_choice():
    world = swarm.LocalWorld(n_players=4, require_lean_verification=True, strict_llm_authoring=True)
    player = world.players[0]
    for action in [{}, {'action': 'formalize_wild'}, {'action': 'formalize_wild', 'phenom_id': 'wild_endo_salt'},
                   {'action': 'craft_instrument'}]:
        world.apply_action(player, action)
    assert not world.registry and not world.global_instruments and world.total_lean_checks == 0


def test_public_ticket_keeps_rejected_expressions_private_and_preserves_replay():
    world, player = lab()
    bad = dict(BEAM, lean_expr_int='p.1 * p.2 * 773 + p.2 * 2327')
    assert world.apply_action(player, bad)['status'] == 'lean_rejected_safe_block'
    ticket = world.proof_repair_queue[0]
    diagnostic = ticket.error_diagnostic
    world.tick += 1
    peer = world.players[1]
    old = swarm.scientific_prompt(world, peer, version=2)
    current = swarm.scientific_prompt(world, peer, version=3)
    assert '2327' in old and '2327' not in current
    assert f'{ticket.ticket_id}: Lean verification failed' in current
    assert world.proof_repair_queue[0] is ticket and ticket.error_diagnostic == diagnostic
    assert world.apply_action(peer, dict(action='repair_lean_proof'))['status'] == 'proof_repair_failed'
