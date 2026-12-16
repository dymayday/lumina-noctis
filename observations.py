import hashlib
import json
from collections import Counter
from functools import lru_cache

from coordination import AUTONOMOUS_PROTOCOLS, simulator_for


def paper_choice(parsed, action):
    choice = dict(parsed or {}, action=action)
    if action == 'propose_composition':
        for key in ('recipient_id', 'donor_id'):
            choice[key] = str(choice.get(key, '')).split('[', 1)[0].strip()
        target = str(choice.get('target_challenge', 'zone2_magma_rift')).split()
        choice['target_challenge'] = target[0] if target else ''
    return choice


def adapter_layout(model, config):
    scope, precision = config.get('adapter_scope'), config.get('precision')
    if scope is None and precision is None and model == 'gemma':
        return 'bf16', 258
    if scope is None and precision is None and model in ('qwen3.5-4b', 'qwen3.5-9b'):
        return '4bit', 7
    if model == 'qwen3.5-4b' and scope == 'all' and precision in ('bf16', '4bit'):
        return precision, 176
    raise ValueError('Unexpected adapter layout for this model')


def role_basis(composition, instrument, unstable, repairs, seed, reward, proposals, blocked):
    if composition:
        return 'discovery'
    if instrument:
        return 'instrument'
    if unstable:
        return 'instability'
    if repairs:
        return 'repair'
    if seed:
        return 'seed'
    if round(float(reward), 4) >= 2.20:
        return 'reward'
    if proposals - blocked >= 7:
        return 'proposals'
    return 'default'


def mentor_pairs(players):
    ranked = sorted(players, key=lambda p: p.cumulative_reward, reverse=True)
    count = max(2, len(players) // 16)
    return [[mentor.player_idx, student.player_idx]
            for mentor, student in zip(ranked[:count], ranked[-count:], strict=True)
            if mentor.cumulative_reward > student.cumulative_reward + .25]


@lru_cache(maxsize=1)
def replay(history, size, wave, seed, version):
    from swarm import world_class
    from gemma_state import replay_action

    world = world_class(version)(n_players=size, seed=seed, strict_llm_authoring=True)
    paper = version == AUTONOMOUS_PROTOCOLS['paper']
    index = {p.player_id: p.player_idx for p in world.players}
    blocked = Counter()
    frames = []
    discoveries, instruments, seeds = set(), set(), set()
    for i, line in enumerate(history):
        if i % size == 0:
            references, lineage, registered = [], [], {}
        world.tick = i // wave + 1
        if i % wave == 0:
            visible = set(list(world.registry)[-32:])
        player = world.players[i % size]
        row = json.loads(line)
        action = replay_action(world, player, row) or {}
        if paper:
            action = paper_choice(action, row['action'])
            if row['status'] == 'seed_formalized':
                registered[player.player_id] = player.last_rollout['comp_id']
            elif row['status'] == 'instrument_crafted':
                registered[player.player_id] = player.last_rollout['instrument']
        if action.get('action') == 'propose_composition':
            parents = [action.get('recipient_id'), action.get('donor_id')]
            if not paper and isinstance(action.get('support_ids'), list):
                parents.extend(action['support_ids'])
            for key in dict.fromkeys(k for k in parents if isinstance(k, str)):
                if key in visible:
                    author = index[world.registry[key].comp.creator_id]
                    if author != player.player_idx:
                        references.append([author, player.player_idx, key])
        if row['status'] == 'lean_rejected_safe_block':
            blocked[player.player_idx] += 1
        if row['status'] == 'instrument_crafted':
            instruments.add(player.player_id)
        if row['status'] in ('breakthrough_accepted', 'seed_formalized'):
            diagram = world.registry[player.last_rollout['comp_id']].comp
            creator = index[diagram.creator_id]
            authors = discoveries if row['status'] == 'breakthrough_accepted' else seeds
            authors.add(diagram.creator_id)
            for parent in diagram.parent_comp_ids:
                author = index[world.registry[parent].comp.creator_id]
                if author != creator:
                    lineage.append([author, creator, parent])
        if (i + 1) % size == 0:
            roles, proxy = [], []
            for p in world.players:
                p.reset_day_returns()
                proposals = round(p.action_counts[1] / .7)
                failures = blocked[p.player_idx]
                roles.append(role_basis(p.player_id in discoveries, p.player_id in instruments, p.ood_explosions,
                                        p.action_counts[2], p.player_id in seeds, p.cumulative_reward, proposals, failures))
                proxy.append(proposals - failures)
            frames.append(dict(roles=roles, proxy=proxy, references=references, lineage=lineage, registered=registered,
                               pairs=mentor_pairs(world.players), checks=json.dumps(world.verification, sort_keys=True)))
    return frames


def annotate(rounds, entries, cfg, settings):
    if not rounds:
        return
    version = AUTONOMOUS_PROTOCOLS[settings['protocol']]
    if (cfg.get('mode'), cfg.get('arm'), cfg.get('coordination_version'), cfg.get('simulator_version')) != (
            'principia', '1_dual_lora_lean', version, simulator_for(version)) or cfg.get('burn_library_at_tick'):
        raise ValueError('Requires a single-world Dual campaign matching the scheduled protocol')
    frames = replay(tuple(entries), settings['agents'], settings['wave'], cfg['seed'], version)
    for step, frame in zip(rounds, frames, strict=True):
        if json.dumps(step['checks'], sort_keys=True) != frame['checks']:
            raise ValueError('Verification totals differ during replay')
        expected = step['crossed']
        pairs = frame['pairs'] if step['meeting'] else []
        step.update(roles=frame['roles'], proxy=frame['proxy'], references=frame['references'],
                    lineage=frame['lineage'], mentors=pairs if len(pairs) == expected else None)
        if frame['registered']:
            step['registered'] = frame['registered']


def cluster_adapters(norms):
    import numpy as np
    from scipy.cluster.hierarchy import cophenet, leaves_list, linkage
    from scipy.spatial.distance import squareform

    lengths = np.linalg.norm(norms, axis=1)
    active = np.flatnonzero(lengths > 1e-7)
    if len(active) < 2:
        return None
    unit = norms[active] / lengths[active, None]
    distance = np.sqrt(1 - np.clip(unit @ unit.T, -1, 1))
    np.fill_diagonal(distance, 0)
    condensed = squareform(distance, checks=False)
    ward = linkage(condensed, method='ward')
    paired = squareform(cophenet(linkage(condensed, method='average')))
    np.fill_diagonal(distance, np.inf)
    np.fill_diagonal(paired, np.inf)
    return dict(active=active.tolist(), profiles=unit.tolist(), projections=norms.shape[1], order=leaves_list(ward).tolist(),
                branches=ward[:, :2].astype(int).tolist(), nearest=active[distance.argmin(axis=1)].tolist(),
                sister=paired.min(axis=1).tolist())


@lru_cache(maxsize=1)
def checkpoint_adapters(path, stamp):
    import numpy as np
    import torch

    saved = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    cfg = saved['config']
    layers = saved['layers']
    gemma = cfg.get('device') == 'mps' or cfg.get('personal_storage') == 'bfloat16'
    _, count = adapter_layout('gemma' if gemma else 'qwen3.5-4b', cfg)
    all_qwen = cfg.get('adapter_scope') == 'all'
    if (len(layers) != count or (cfg.get('device') != 'mps' and cfg.get('backend') != 'mlx')
            or (all_qwen and cfg.get('device') != 'cpu')):
        raise ValueError('Unexpected adapter layout for this model')
    if saved['version'] != 1:
        raise ValueError('Unexpected round checkpoint version')
    stride = 6 if gemma or all_qwen else 1
    norms = []
    for index, layer in enumerate(layers):
        b = layer['factors']['B_pers']
        if all_qwen and b.dtype != torch.bfloat16:
            raise ValueError('Unexpected personal adapter precision')
        if b.ndim != 3 or b.shape[0] != cfg['n_players'] or b.shape[2] != cfg['r_pers']:
            raise ValueError('Unexpected personal adapter shape')
        if index % stride:
            continue
        b = b.float().numpy()
        norms.append(np.sqrt(np.einsum('ijk,ijk->i', b, b, dtype=np.float64)))
    features = np.stack(norms, axis=1)
    if not np.isfinite(features).all():
        raise ValueError('Invalid personal adapter values')
    tree = cluster_adapters(features)
    if tree:
        tree['stride'] = stride
    return cfg, saved['tick'], json.loads(saved['timeline']), hashlib.sha256(saved['decisions']).digest(), tree


def adapter_tree(path, cfg, timeline, entries):
    if not path.is_file() or (cfg.get('backend') != 'mlx' and cfg.get('device') != 'mps'):
        return None
    stat = path.stat()
    saved, tick, history, digest, tree = checkpoint_adapters(path, (stat.st_ino, stat.st_mtime_ns))
    keys = ('arm', 'n_players', 'players_per_wave', 'seed', 'r_pers', 'simulator_version', 'coordination_version')
    layout = ('device', 'backend', 'personal_storage', 'adapter_scope', 'precision')
    n = len(history)
    if (not n or any(saved[k] != cfg[k] for k in keys) or history != timeline[:n]
            or any(saved.get(k) != cfg.get(k) for k in layout)
            or tick != history[-1]['tick'] or tick * cfg['players_per_wave'] != n * cfg['n_players']
            or digest != hashlib.sha256(b'\n'.join(entries[:n * cfg['n_players']]) + b'\n').digest()):
        raise ValueError('Checkpoint does not match the saved campaign')
    return dict(tree, round=n) if tree else None
