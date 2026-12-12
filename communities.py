from copy import copy, deepcopy
from dataclasses import replace

from principia.evolution import real_gemma4_runner as engine
from principia.world.archipelago import ZONE_UNLOCK_CHALLENGE


ROLES = {
    'conservative': 'Prefer small changes to promising designs. Check physical units and thresholds.',
    'parameters': 'Explore an untested part of the allowed physical parameter ranges. Avoid copying example values.',
    'equations': 'Investigate a different mathematical relationship between the two parents. Check your predictions.',
    'repair': 'Prioritize repairing a pending proof. Otherwise look for a simple verifiable composition.',
    'free': '',
}
DEFAULT_GUILDS = ('conservative', 'conservative', 'parameters', 'parameters',
                  'equations', 'equations', 'repair', 'free')


class Communities:
    def __init__(self, world, cfg):
        self.cfg = cfg
        self.sites = []
        self.exchanges = []
        if cfg.mode == 'principia':
            self.sites.append(world)
            return
        for index in range(cfg.communities):
            members = world.players[index::cfg.communities]
            site = type(world)(n_players=len(members), seed=cfg.seed + index,
                               require_lean_verification=True, strict_llm_authoring=True)
            site.players = members
            self.sites.append(site)

    def index(self, player):
        return player.player_idx % len(self.sites)

    def site(self, player):
        return self.sites[self.index(player)]

    def role(self, player):
        return self.cfg.guilds[self.index(player)] if self.cfg.mode == 'guilds' else None

    def prompt(self, player):
        text = engine.build_scientific_player_prompt(self.site(player), player)
        role = self.role(player)
        if role and ROLES[role]:
            text = f'Research strategy: {ROLES[role]}\n{text}'
        return text

    def start_tick(self, tick):
        for site in self.sites:
            site.tick = tick
            if tick == self.cfg.burn_library_at_tick:
                site.burn_academy_library_()

    def verified_by_signature(self):
        records = {}
        for site in self.sites:
            for record in site.registry.values():
                if record.lean_verified and (record.pde_outcome is None or record.pde_outcome.passed):
                    records.setdefault(record.comp.signature_hash(), record)
        return records

    def exchange(self, tick):
        records = self.verified_by_signature()
        imported = []
        for site in self.sites:
            known = {r.comp.signature_hash() for r in site.registry.values()}
            additions = []
            for signature, source in records.items():
                key = source.comp.comp_id
                if signature in known or key in site.registry:
                    continue
                record = deepcopy(source)
                record.downstream_citations = 0
                record.unlocked_children_count = 0
                site.registry[key] = record
                additions.append(key)
                if record.pde_outcome:
                    site.unlocked_zones.update(zone for zone, challenge in ZONE_UNLOCK_CHALLENGE.items()
                                               if challenge == record.pde_outcome.challenge_id)
            site.discovered_wild_ids.update(key for key, wild in site.wild_catalog.items()
                                           if wild.seed_diagram.comp_id in site.registry)
            imported.append(additions)
        self.exchanges.append(dict(tick=tick, imported=imported))

    def meet(self, runner):
        if len(self.sites) == 1:
            return runner.step_real_convocation_()
        self.exchange(runner.world.tick)
        crossed = 0
        for site in self.sites:
            local = copy(runner)
            local.world = site
            local.cfg = replace(runner.cfg, n_players=len(site.players))
            if site is not self.sites[-1]:
                local.canon_text_pairs = []
            stats = local.step_real_convocation_()
            crossed += stats['apprentices_crossed']
        runner._last_distilled_canon_len = local._last_distilled_canon_len
        return dict(stats, apprentices_crossed=crossed)

    def summary(self):
        if len(self.sites) == 1:
            return self.sites[0].snapshot_summary()
        summaries = [site.snapshot_summary() for site in self.sites]
        records = self.verified_by_signature()
        discoveries = sum(1 for record in records.values()
                          if record.pde_outcome and record.pde_outcome.is_novel_u_perp)
        totals = {key: sum(s[key] for s in summaries)
                  for key in ('total_lean_checks', 'total_lean_passes', 'total_ood_explosions')}
        return dict(totals, tick=self.sites[0].tick, registry_size=len(records),
                    unlocked_zones=sorted(set.union(*(site.unlocked_zones for site in self.sites))),
                    novel_u_perp_discoveries=discoveries, communities=summaries)
