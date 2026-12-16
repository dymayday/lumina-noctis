import ast
import hashlib
import json
import math
from dataclasses import dataclass, replace
from fractions import Fraction

from principia.formal.diagrams import CompositionDiagram
from principia.world.seed_phenomena import OBJ_SURGE_A, OBJ_TEMP, OBJ_WAVE_NM, build_wild_phenomena_catalog


SIMULATOR_VERSION = 2
SEEDS = {
    'wild_reed': 'grading', 'wild_phototrop': 'phototrop', 'wild_endo_salt': 'endo',
    'wild_spore': 'lum', 'wild_bragg_quartz': 'bragg', 'wild_piezo_basalt': 'piezo',
    'wild_inductive_lode': 'inductive', 'wild_supercond': 'supercond',
}
MECHANISMS = [(wild.seed_diagram.maps[0], SEEDS[key]) for key, wild in build_wild_phenomena_catalog().items()]
REQUIRED = {
    'zone2_magma_rift': ('grading', 'endo'),
    'zone3_prism_caverns': ('lum', 'bragg'),
    'zone4_piezo_peaks': ('piezo', 'inductive'),
    'zone5_horizon_collider': ('supercond', 'endo', 'grading', 'lum', 'bragg', 'piezo', 'inductive'),
}
SOLVER_TRAITS = {
    'zone2_magma_rift': ('grading', 'endo', 'fiber_angle_deg', 'endo_flux_gain'),
    'zone3_prism_caverns': ('lum', 'bragg', 'phototrop', 'endo', 'bragg_pairs'),
    'zone4_piezo_peaks': ('piezo', 'inductive', 'grading', 'endo', 'shunt_q'),
    'zone5_horizon_collider': (*REQUIRED['zone5_horizon_collider'], 'fiber_angle_deg', 'endo_flux_gain',
                               'bragg_pairs', 'shunt_q'),
}
INPUTS = {'zone2_magma_rift': OBJ_TEMP, 'zone3_prism_caverns': OBJ_WAVE_NM, 'zone4_piezo_peaks': OBJ_SURGE_A}
LIMITS = {'fiber_angle_deg': (0, 60), 'endo_flux_gain': (.2, 2), 'bragg_pairs': (1, 14), 'shunt_q': (.5, 8)}


def mechanism(m):
    for seed, trait in MECHANISMS:
        if (m.src2 is None and m.src == seed.src and m.dst == seed.dst
                and m.expr_real == seed.expr_real and m.lean_expr_int == seed.lean_expr_int
                and m.params == seed.params and m.physics_domain == seed.physics_domain):
            return trait
    return None


def coupling_traits(comp):
    maps = comp.map_by_id
    if len(maps) != len(comp.maps):
        raise ValueError('ambiguous_map')
    wires = {'in': (comp.input_obj, set())}
    for step in comp.steps:
        m = maps[step.map_id]
        src, left = wires[step.in_var]
        src2, right = wires[step.in_var2] if step.in_var2 else (None, set())
        if (src != m.src or src2 != m.src2 or step.out_var in wires
                or (step.kind == 'assembly') != (src2 is not None)):
            raise ValueError('invalid_wiring')
        trait = mechanism(m)
        wires[step.out_var] = m.dst, left | right | ({trait} if trait else set())
    dst, active = wires[comp.steps[-1].out_var]
    if dst != comp.output_obj or m.src2 is None:
        raise ValueError('invalid_assembly')
    traits = {key: float(key in active) for key in SEEDS.values()}
    for support in getattr(comp, 'supports', ()):
        connected = coupling_traits(support)
        for key in REQUIRED[support.target_zone_challenge]:
            traits[key] = max(traits[key], connected[key])
    for key, (low, high) in LIMITS.items():
        value = m.params.get(key, low)
        if not low <= value <= high:
            raise ValueError('parameter_out_of_range')
        traits[key] = value
    return {key: traits[key] for key in SOLVER_TRAITS[comp.target_zone_challenge]}


def assay(solve, comp):
    traits = coupling_traits(comp)
    outcome = solve(comp, traits)
    required = REQUIRED[outcome.challenge_id]
    outcome.passed = bool(outcome.passed and all(traits[name] for name in required))
    if not outcome.passed:
        return outcome
    a, b = required[:2]
    without_a, without_b, neither = [
        solve(comp, dict(traits, **{name: 0. for name in removed})).simulated_pde_metric
        for removed in ((a,), (b,), (a, b))
    ]
    additive = without_a + without_b - neither
    outcome.field_diagnostics.update({
        f'without_{a}': without_a, f'without_{b}': without_b, 'without_both': neither,
        'additive_prediction': additive,
    })
    outcome.is_novel_u_perp = max(without_a, without_b, neither, additive) < outcome.target_threshold
    return outcome


def rational(value):
    number = Fraction(str(value))
    return f'({number.numerator} / {number.denominator})'


def lean_formula(node):
    if isinstance(node, ast.Name) and node.id in ('x', 'y'):
        return node.id
    if isinstance(node, ast.Constant) and type(node.value) in (float, int) and abs(node.value) <= 1e9:
        return rational(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f'(-{lean_formula(node.operand)})'
    if isinstance(node, ast.BinOp):
        op = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'}.get(type(node.op))
        if op == '/' and not (isinstance(node.right, ast.Constant) and node.right.value != 0):
            raise ValueError('invalid_formula_divisor')
        if op:
            return f'({lean_formula(node.left)} {op} {lean_formula(node.right)})'
    raise ValueError('unsupported_formula')


@dataclass
class Candidate(CompositionDiagram):
    supports: tuple = ()

    def signature_hash(self):
        inputs = [self.target_zone_challenge, coupling_traits(self)]
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]

    def certificate_signature(self):
        parts = [super().signature_hash(), [m.params for m in self.maps],
                 [s.certificate_signature() for s in self.supports]]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]

    def generate_certificate_lean(self):
        step = self.steps[-1]
        assembly = self.map_by_id[step.map_id]
        formula = lean_formula(ast.parse(assembly.expr_real, mode='eval').body)
        try:
            state = self.evaluate_real(float(self.input_obj.witness_int))
        except ArithmeticError as exc:
            raise ValueError('invalid_prediction') from exc
        x, y, prediction = (state[key] for key in (step.in_var, step.in_var2, step.out_var))
        if not all(math.isfinite(v) for v in state.values()):
            raise ValueError('invalid_prediction')
        inputs = {s.out_var: f'(wire_{index}_{s.out_var}.fn {self.input_obj.witness_int})'
                  for index, s in enumerate(self.steps)}
        error_pct = {'zone4_piezo_peaks': 24, 'zone5_horizon_collider': 25}.get(self.target_zone_challenge, 22)
        return super().generate_certificate_lean() + f"""
def designSignature : String := "{self.certificate_signature()}"
def forecast (x y : Rat) : Rat := {formula}
def predicted : Rat := forecast {rational(x)} {rational(y)}
def surrogate : Rat := (composedMechanism.fn {self.input_obj.witness_int} : Int)
theorem prediction_at_operating_point :
    {assembly.lean_ident()}.fn (0, 0) = 0 ∧
    {assembly.lean_ident()}.fn ({inputs[step.in_var]}, 0) < composedMechanism.fn {self.input_obj.witness_int} ∧
    {assembly.lean_ident()}.fn (0, {inputs[step.in_var2]}) < composedMechanism.fn {self.input_obj.witness_int} ∧
    forecast 0 0 = 0 ∧
    forecast {rational(x)} 0 < predicted ∧ forecast 0 {rational(y)} < predicted ∧
    predicted >= {self.baseline_int_floor} ∧ predicted <= {self.output_obj.upper_int} ∧
    (100 - {error_pct}) * predicted <= 100 * surrogate ∧
    100 * surrogate <= (100 + {error_pct}) * predicted ∧
    predicted - {rational(prediction)} <= 1/1000000000 ∧
    {rational(prediction)} - predicted <= 1/1000000000 := by decide +kernel
#print axioms prediction_at_operating_point
"""


def checked_candidate(comp, decision, registry):
    if comp.input_obj != INPUTS.get(comp.target_zone_challenge, comp.input_obj):
        raise ValueError('wrong_operating_input')
    supports = []
    if comp.target_zone_challenge == 'zone5_horizon_collider':
        ids = decision.get('support_ids')
        if not isinstance(ids, list) or len(ids) != 2:
            raise ValueError('missing_collider_support')
        for key, challenge in zip(ids, ('zone2_magma_rift', 'zone3_prism_caverns'), strict=True):
            record = registry.get(str(key))
            if not (record and record.lean_verified and record.pde_outcome and record.pde_outcome.passed
                    and record.pde_outcome.challenge_id == challenge and key not in comp.parent_comp_ids):
                raise ValueError('invalid_collider_support')
            supports.append(record.comp)
            comp.parent_comp_ids.append(record.comp.comp_id)
    maps = [replace(m, expr_real=str(m.dst.witness_int)) if m.src2 is None and not mechanism(m) else m
            for m in comp.maps]
    divisor = decision.get('lean_divisor', 1)
    if type(divisor) is not int or not 1 <= divisor <= 10**9:
        raise ValueError('invalid_lean_divisor')
    if divisor != 1:
        maps[-1] = replace(maps[-1], lean_expr_int=f'({maps[-1].lean_expr_int}) / {divisor}')
    wires = {'in': 'in'}
    steps = []
    for index, step in enumerate(comp.steps):
        out = f'w{index}'
        steps.append(replace(step, in_var=wires[step.in_var], out_var=out,
                             in_var2=wires[step.in_var2] if step.in_var2 else None))
        wires[step.out_var] = out
    candidate = Candidate(**{**vars(comp), 'maps': maps, 'steps': steps}, supports=tuple(supports))
    traits = coupling_traits(candidate)
    if not all(traits[t] for t in REQUIRED[comp.target_zone_challenge]):
        raise ValueError('missing_physical_mechanism')
    return candidate
