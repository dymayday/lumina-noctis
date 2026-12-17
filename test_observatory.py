import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from observatory import collect, packed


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


def dashboard_payload(rounds_count, tree_round, updated):
    checks = dict(seed=dict(checks=0, passes=0), proposal=dict(checks=0, passes=0), repair=dict(checks=0, passes=0))
    rounds = [
        dict(elapsed=i + 1, updated=['Lyra-001', 'Kael-002'], checks=checks, zones=['valley'], crossed=0,
             shared=0, tokens=100 * (i + 1), meeting=False, roles=['seed', 'instrument'], proxy=[1, 2],
             references=[], lineage=[], mentors=[])
        for i in range(rounds_count)
    ]
    rows = []
    for i in range(rounds_count):
        rows.append(['Lyra-001', 'seed_formalized', '{"action":"formalize_wild","phenom_id":"wild_reed"}', None, 0.35])
        rows.append(['Kael-002', 'instrument_crafted', '{"action":"craft_instrument","instrument":"calorimeter"}', None, 0.65])
    tree = None if tree_round is None else dict(
        round=tree_round, active=[0, 1], profiles=[[1.0, 0.0], [0.0, 1.0]], projections=2,
        order=[0, 1], branches=[[0, 1]], nearest=[1, 0], sister=[1.0, 1.0], stride=1,
    )
    return packed(dict(
        audit=None, study='demo', model='qwen3.5-4b', protocol='neutral', top13_from_round=0,
        precision='bf16', projections=176, seed=101, size=2, wave=2, budget=4,
        campaign=dict(rounds=rounds, rows=rows, samples=[], tick=rounds_count, issue=None,
                      tree=tree, finished=False, trial='dual'),
        paper={}, phase='running', replayed=False, updated=updated,
    ))


def test_observatory_scrub_latest_and_adapter_tree_jump_controls():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js is required to run observatory UI script tests')
    html = (Path(__file__).resolve().parent / 'docs/observatory.html').read_text()
    script = re.search(r'<script>(.*)</script>', html, re.S).group(1)
    p2 = dashboard_payload(2, 2, 100)
    p3 = dashboard_payload(3, 3, 200)
    p3_r2 = dashboard_payload(3, 2, 300)
    p2_none = dashboard_payload(2, None, 400)
    harness = r'''
const assert = require("assert");
const vm = require("vm");
const [scriptSource, p2, p3, p3r2, p2none] = JSON.parse(process.argv[1]);
const listeners = {};
const intervals = [];
function makeEl(id = "") {
  const classes = new Set();
  const attrs = {};
  const el = {
    id, value: "1", max: "1", innerHTML: "", textContent: "", dataset: {}, open: false,
    clientWidth: 0, clientHeight: 0, isConnected: false, focused: 0,
    style: { setProperty() {} },
    classList: {
      toggle(k, force) { force ? classes.add(k) : classes.delete(k); },
      contains(k) { return classes.has(k); },
      add(k) { classes.add(k); },
      remove(k) { classes.delete(k); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k]; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { width: 0, height: 0 }; },
    close() { el.open = false; },
    focus() { el.focused++; },
    setSelectionRange() {},
    remove() {},
    append() {},
    parentElement: { outerHTML: "" },
    outerHTML: "",
  };
  return el;
}
const elements = {
  "#header": makeEl("header"),
  "#app": makeEl("app"),
  "#detail": makeEl("detail"),
  "#tip": makeEl("tip"),
  "#scrub": makeEl("scrub"),
  "#sky": makeEl("sky"),
  ".playback b": makeEl(),
  ".latest": makeEl(),
  ".signals": makeEl(),
  ".legend": makeEl(),
  ".front": makeEl(),
  ".feed": makeEl(),
  ".figures": makeEl(),
  ".play": makeEl(),
  "#tree-round": makeEl("tree-round"),
};
const ctx = vm.createContext({
  console, Math, Date, Number, String, Array, Object, Set, Map, JSON, RegExp, Error, Uint8Array,
  atob, Response, Blob, DecompressionStream, performance,
  requestAnimationFrame() {},
  matchMedia: () => ({ matches: true }),
  setInterval(fn) { const id = intervals.length + 1; intervals.push({ id, fn, active: true }); return id; },
  clearInterval(id) { const item = intervals.find(x => x.id === id); if (item) item.active = false; },
  window: {
    innerWidth: 1200, innerHeight: 800,
    addEventListener() {},
    scrollTo() {},
  },
  document: {
    hidden: false, activeElement: null,
    documentElement: { dataset: {} },
    head: { append() {} },
    createElement() { return makeEl(); },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    getElementById(id) { return elements["#" + id] || null; },
    querySelector(sel) { return elements[sel] || null; },
    querySelectorAll() { return []; },
  },
});
const code = scriptSource
  .replace('"__MODE__"', '"watch"')
  .replace('"__SNAPSHOT__"', JSON.stringify(p2))
  + "\n;globalThis.__probe = { get state(){return state}, get view(){return view}, handle, play, figures, selectRound, receive };";
vm.runInContext(code, ctx);
(async () => {
  const probe = ctx.__probe;
  for (let i = 0; i < 200 && !probe.view; i++) await new Promise(r => setTimeout(r, 5));
  assert.ok(probe.view);
  assert.strictEqual(probe.state.round, 0);
  assert.strictEqual(probe.view.n, 2);
  assert.ok(probe.figures().includes("Checkpoint · R2"));

  for (const fn of listeners.input || []) fn({ target: { id: "scrub", value: "1" } });
  assert.strictEqual(probe.state.round, 1);
  assert.strictEqual(probe.view.n, 1);
  const emptyHtml = elements[".figures"].innerHTML;
  assert.ok(emptyHtml.includes("The tree is available at round 2."));
  assert.ok(emptyHtml.includes('id="tree-round"'));
  assert.ok(emptyHtml.includes('data-command="tree-round"'));
  assert.ok(emptyHtml.includes("Go to round 2"));

  probe.handle({ dataset: { command: "tree-round" } });
  assert.strictEqual(probe.state.round, 0);
  assert.strictEqual(probe.view.n, 2);
  assert.ok(elements[".latest"].classList.contains("on"));
  assert.ok(elements[".figures"].innerHTML.includes("Checkpoint · R2"));

  for (const fn of listeners.input || []) fn({ target: { id: "scrub", value: "1" } });
  assert.strictEqual(probe.state.round, 1);
  assert.ok(!elements[".latest"].classList.contains("on"));

  for (const fn of listeners.input || []) fn({ target: { id: "scrub", value: "2" } });
  assert.strictEqual(probe.state.round, 0);
  assert.strictEqual(String(elements["#scrub"].value), "2");
  assert.ok(elements[".latest"].classList.contains("on"));

  await probe.receive(p3);
  assert.strictEqual(probe.state.round, 0);
  assert.strictEqual(probe.view.n, 3);
  assert.ok(probe.figures().includes("Checkpoint · R3"));

  for (const fn of listeners.input || []) fn({ target: { id: "scrub", value: "1" } });
  ctx.document.activeElement = elements["#tree-round"];
  await probe.receive(p3r2);
  assert.strictEqual(elements["#tree-round"].focused, 1);
  ctx.document.activeElement = null;
  assert.ok(probe.figures().includes("Go to round 2"));
  probe.handle({ dataset: { command: "tree-round" } });
  assert.strictEqual(probe.state.round, 2);
  assert.strictEqual(probe.view.n, 2);
  assert.ok(elements[".figures"].innerHTML.includes("Checkpoint · R2"));

  probe.handle({ dataset: { jump: "3" } });
  assert.strictEqual(probe.state.round, 0);

  probe.play();
  assert.strictEqual(probe.state.round, 1);
  const activeTimer = intervals.filter(x => x.active).at(-1);
  assert.ok(activeTimer);
  activeTimer.fn();
  assert.strictEqual(probe.state.round, 2);
  assert.strictEqual(activeTimer.active, true);
  activeTimer.fn();
  assert.strictEqual(probe.state.round, 0);
  assert.strictEqual(probe.view.n, 3);
  assert.strictEqual(activeTimer.active, false);

  await probe.receive(p2none);
  assert.ok(probe.figures().includes("A matching checkpoint with at least two active adapters is required."));
  assert.ok(!probe.figures().includes('data-command="tree-round"'));
})().catch(err => { console.error(err); process.exit(1); });
'''
    result = subprocess.run([node, '-e', harness, json.dumps([script, p2, p3, p3_r2, p2_none])],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or result.stdout
