# Scripted control adapted from PRINCIPIA test_principia_suite.py.
# Copyright 2026 Markus J. Buehler, LAMM, MIT. Modified by Lumina Noctis contributors.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import os

import pytest
import torch

import swarm


def test_local_proof_limits():
    assert swarm.approved({'action': 'repair_lean_proof', 'proof_patches': {'behavioral': 'decide'}})
    for extra in [{'helper_lemmas': 'text'}, {'proof_patches': {'behavioral': 'other'}},
                  {'map_name': 'custom'}, {'params': {'bragg_pairs': math.inf}}, {'target_challenge': ''}]:
        assert not swarm.approved({'action': 'repair_lean_proof', **extra})


@pytest.mark.skipif(os.getenv('RUN_GEMMA_FIXTURE') != '1', reason='Loads the full model')
def test_scripted_trunk_update(tmp_path, monkeypatch):
    monkeypatch.setattr(swarm.engine, 'load_gemma4_text_model', swarm.load_model)
    monkeypatch.setattr(swarm.engine, 'PrincipiaWorld', swarm.LocalWorld)
    torch.set_num_threads(4)
    cfg = swarm.LocalConfig(
        n_players=4, players_per_wave=1, day_ticks=4, convocation_ticks=4, total_ticks=4,
        work_dir=str(tmp_path),
    )
    runner = swarm.LocalRun(cfg)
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
        text = json.dumps(next(actions))
        ids = runner.tok(text, add_special_tokens=False, return_tensors='pt').input_ids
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
