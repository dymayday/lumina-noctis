import ast
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

GUIDED_VERSION = 3
AUTONOMOUS_PROTOCOLS = {'neutral': 4, 'syntax': 5, 'queue': 6, 'paper': 7}
PROTOCOLS = {**AUTONOMOUS_PROTOCOLS, 'guided': GUIDED_VERSION}
COORDINATION_VERSION = PROTOCOLS['syntax']
QUARTERS = ('lowest', 'second', 'third', 'highest')


def simulator_for(version):
    return 1 if version == PROTOCOLS['paper'] else 2


def paper_action(decision):
    if decision is None:
        return None
    value = str(decision.get('action', 'formalize_wild')).strip().lower()
    if 'formalize' in value and 'formalgen' not in value and 'formal_gen' not in value:
        return 'formalize_wild'
    if 'craft' in value or 'instrument' in value:
        return 'craft_instrument'
    if 'repair' in value or 'ticket' in value or 'solve_lean' in value:
        return 'repair_lean_proof'
    return 'propose_composition'


def controls(challenge):
    from integrity import LIMITS, SOLVER_TRAITS

    return {key: bounds for key, bounds in LIMITS.items() if key in SOLVER_TRAITS[challenge]}


def search_ranges(keys):
    return ', '.join(f'{key} in [{low},{high}]' for key, (low, high) in keys.items())


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def parse_submission(text):
    try:
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def reject_constant(token):
    raise ValueError(token)


def autonomous_prompt(text, rules, notebook, version):
    head, _, tail = text.rpartition('\nQueueState:')
    if notebook:
        visible = notebook[-10:]
        while len(visible) > 1 and len(str(visible)) > 3200:
            visible.pop(0)
        head = head.partition('\nYourLabNotebook:')[0] + f'\nYourLabNotebook: {visible}'
    if version == PROTOCOLS['queue']:
        head += '\nQueueState:' + tail.split('\n', 1)[0]
    challenge = head.split('ActiveFrontierChallenge: ')[1].split()[0]
    keys = controls(challenge)
    schema = tail[tail.index('Choose ONE'):tail.index('"expr_real":')]
    formulas = ('"expr_real":"<real expression in x and y>",'
                '"lean_expr_int":"<integer expression in x and y using + - * and parentheses>",')
    if version in (PROTOCOLS['syntax'], PROTOCOLS['queue']):
        formulas = tail[tail.index('"expr_real":'):tail.index('"params":')]
        rules += (' In lean_expr_int, p.1 represents x and p.2 represents y. Never write / in lean_expr_int. '
                  'Use lean_divisor only for division of the whole integer expression. '
                  'The examples illustrate notation only.')
    params = ','.join(f'"{key}":<number>' for key in keys)
    supports = ',"support_ids":["<beam ID>","<optical ID>"]' if challenge == 'zone5_horizon_collider' else ''
    return (f'{head}\n{rules} Two distinct registered parents are required. x is the recipient output, '
            'y is the donor output.\n'
            f'ParameterSearchRanges: {search_ranges(keys)}.\n'
            f'{schema}{formulas}'
            '"lean_divisor":<optional positive integer>,'
            f'"params":{{{params}}}{supports}}}\n'
            '4) Repair the oldest pending proof: {"action":"repair_lean_proof",'
            '"proof_patches":{"behavioral":"<decide or omega>"}}\nJSON:')


def validation_feedback(outcome, decision):
    status = outcome['status']
    if status == 'invalid_lean_syntax':
        expr = decision.get('lean_expr_int')
        if isinstance(expr, str) and '/' in expr:
            return 'Division inside lean_expr_int is forbidden. Only lean_divisor can divide the full expression.'
        return ('lean_expr_int requires both parent inputs (p.1 and p.2 or x and y), integer coefficients, '
                '+ - * and parentheses only (90 characters maximum).')
    if status in ('invalid_formula_syntax', 'unsupported_formula'):
        return ('expr_real requires an input-dependent expression in x and y (140 characters maximum). '
                'Registry IDs and setting names are not variables. Use numbers, + - * and division by nonzero numeric constants.')
    if status == 'invalid_formula_divisor':
        return 'Each denominator in expr_real must be a nonzero numeric constant.'
    if status == 'invalid_lean_divisor':
        return 'lean_divisor must be a JSON integer from 1 to 1000000000 when present.'
    if status == 'lean_rejected_safe_block' and 'unsolved goals\np : Int × Int\nhp :' in outcome.get('reason', ''):
        return 'Lean could not prove the integer output stays in range over the full input domains of both parents.'
    return ''


def missing_choice(world, player, decision):
    action = decision.get('action')
    if action == 'formalize_wild':
        wild = world.wild_catalog.get(str(decision.get('phenom_id', '')))
        if not wild or wild.biome not in world.unlocked_zones or (
            wild.required_instrument and wild.required_instrument not in (player.instruments | world.global_instruments)
        ):
            return 'unavailable_phenomenon'
    elif action == 'craft_instrument':
        if decision.get('instrument') not in ('calorimeter', 'spectrometer', 'oscilloscope'):
            return 'invalid_instrument'
    elif action == 'propose_composition':
        challenge = decision.get('target_challenge')
        if not challenge or decision.get('operator', 'crossover') != 'crossover':
            return 'invalid_proposal'
        params = decision.get('params', {})
        keys = controls(challenge)
        for key, (low, high) in keys.items():
            value = params.get(key, decision.get(key))
            if value is not None and not low <= value <= high:
                return 'parameter_out_of_range'
        if any(key not in params and key not in decision for key in keys):
            return 'missing_operating_parameter'
    elif action != 'repair_lean_proof':
        return 'invalid_action'
    return None


@dataclass
class PeerNotes:
    attempts: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)
    missing: Counter = field(default_factory=Counter)
    last_trial: str = ''

    def record(self, decision, status):
        keys = controls(decision['target_challenge'])
        params = decision.get('params', {})
        point = tuple(params.get(key, decision.get(key)) for key in keys)
        self.attempts[decision['recipient_id'], decision['donor_id'], point] += 1
        self.outcomes[status] += 1
        if status == 'missing_physical_mechanism':
            self.missing[decision['recipient_id'], decision['donor_id']] += 1

    def trial(self, comp, outcome):
        m = comp.map_by_id[comp.steps[-1].map_id]
        lean = ' '.join(m.lean_expr_int.split())
        scaled = re.fullmatch(r'\((.+)\) / (\d+)', lean)
        real = ast.unparse(ast.parse(m.expr_real, mode='eval'))
        data = dict(author=comp.creator_id, parents=comp.parent_comp_ids, expr_real=real,
                    lean_expr_int=scaled[1] if scaled else lean,
                    params={k: m.params[k] for k in controls(comp.target_zone_challenge)},
                    status=outcome['status'], prediction=outcome['pde']['predicted_metric'],
                    measured=outcome['pde']['simulated_pde_metric'])
        if scaled:
            data['lean_divisor'] = int(scaled[2])
        self.last_trial = json.dumps(data, separators=(',', ':'))

    def feedback(self, version):
        if not self.attempts:
            return ''
        pairs = Counter()
        for (left, right, _), count in self.attempts.items():
            pairs[left, right] += count
        (left, right), repeats = pairs.most_common(1)[0]
        counts = ', '.join(f'{status}={count}' for status, count in self.outcomes.most_common(3))
        summary = (f'Local drafts: {self.attempts.total()} proposals, {len(self.attempts)} distinct parent/settings '
                   f'combinations. Frequent outcomes: {counts}. Most proposed pair: {left} + {right} '
                   f'({repeats} proposals). Avoid repeating a failed design unchanged.\n')
        if version >= 2 and self.missing:
            failed = ', '.join(f'{a} + {b}' for (a, b), _ in self.missing.most_common(3))
            summary += f'Missing mechanism reported for {failed}. Look for different sources.\n'
        return summary


class ResearchBoard:
    def __init__(self):
        self.notes = defaultdict(PeerNotes)

    def prompt(self, text, world, player, version):
        head, marker, tail = text.partition('ParameterSearchRanges:')
        challenge = head.split('ActiveFrontierChallenge: ')[1].split()[0]
        keys = controls(challenge)
        notes = self.notes.get(challenge, PeerNotes())
        feedback = notes.feedback(version)
        if notes.last_trial:
            feedback += f'Last local simulation (Lean passed): {notes.last_trial}\n'
        rank = next(i for i, member in enumerate(world.players) if member.player_idx == player.player_idx)
        row, first = divmod((rank + world.tick - 1) % 16, 4)
        second = (first + row) % 4
        bands = (first, second, (first + second) % 4, (first + 2 * second) % 4)
        focus = ', '.join(f'{key} {QUARTERS[band]} quarter' for key, band in zip(keys, bands))
        role = (first + world.tick) % 4
        if role == 0 and ('UnformalizedWildPhenomena: []' not in head or 'CraftableInstruments: []' not in head):
            strategy = 'Prioritize an unregistered phenomenon or an instrument that opens new possibilities.'
        elif notes.last_trial and role in (1, 2):
            strategy = ('Consider keeping the tested parents and both formulas. Vary one physical setting '
                        'to test whether the design improves. Choose the value yourself.')
        else:
            strategy = 'Explore a different combination. If a mechanism is missing, change parents or explore.'
        ranges = search_ranges(keys)
        schema = tail[tail.index('Choose ONE'):tail.index('"expr_real":')]
        repair = tail[tail.index('4) Repair '):]
        params = ','.join(f'"{key}":<number>' for key in keys)
        formulas = '"expr_real":"<formula in x and y>","lean_expr_int":"<integer formula in p.1 and p.2>"'
        if version >= 2:
            strategy += ('\nWrite two short arithmetic expressions. In both fields x and y represent the '
                         'two parent outputs. Keep them as variables. Use no assignments, functions, '
                         'parameter names or code. Integer division uses the separate lean_divisor field.')
            formulas = ('"expr_real":"<use both x and y, numbers, + - * and parentheses>",'
                        '"lean_expr_int":"<use both x and y, integers, + - * and parentheses only>"')
        if version >= 3:
            strategy += ' Never put / in lean_expr_int. Omit lean_divisor when no division is needed.'
            formulas += ',"lean_divisor":<optional positive integer dividing the whole integer expression>'
        return (f'{head}{feedback}{marker} {ranges}. Use JSON numbers for all listed settings.\n'
                f'Search focus: {focus}. These are suggestions. Choose your own action and values.\n'
                f'{strategy}\n{schema}{formulas},"params":{{{params}}}}}\n{repair}')
