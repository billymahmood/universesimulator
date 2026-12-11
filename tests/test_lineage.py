"""Tests for lineage tracking (#23) — uids, parent_ids, ancestry helpers."""

from __future__ import annotations
import numpy as np
from sim.world import World, _INIT_CAP
from sim.elements import ELEMENTS
from sim import accretion, chemistry, outgassing


def _place(world, sym, pos, vel=(0.0, 0.0, 0.0), parent_id=-1, second_parent_id=-1):
    return world.add_particle(ELEMENTS[sym], np.array(pos, dtype=float),
                              np.array(vel, dtype=float), parent_id=parent_id,
                              second_parent_id=second_parent_id)


class TestArrays:
    def test_defaults_are_primordial(self, cfg):
        w = World(cfg)
        a = _place(w, 'H', [0, 0, 0])
        b = _place(w, 'H', [10, 0, 0])
        assert w.parent_ids[a] == -1 and w.parent_ids[b] == -1
        assert w.second_parent_ids[a] == -1 and w.second_parent_ids[b] == -1
        assert w._lineage == {}
        assert w.uids[a] != w.uids[b]
        assert w.total_births == 0

    def test_explicit_parent_recorded(self, cfg):
        w = World(cfg)
        a = _place(w, 'H', [0, 0, 0])
        b = _place(w, 'H', [10, 0, 0], parent_id=int(w.uids[a]))
        assert w.parent_ids[b] == w.uids[a]
        assert w.second_parent_ids[b] == -1
        assert w._lineage[int(w.uids[b])] == (int(w.uids[a]), -1)
        assert w.total_births == 1

    def test_second_parent_recorded(self, cfg):
        w = World(cfg)
        a = _place(w, 'H', [0, 0, 0])
        b = _place(w, 'H', [10, 0, 0])
        c = _place(w, 'H', [20, 0, 0], parent_id=int(w.uids[a]),
                   second_parent_id=int(w.uids[b]))
        assert w.second_parent_ids[c] == w.uids[b]
        assert w._lineage[int(w.uids[c])] == (int(w.uids[a]), int(w.uids[b]))
        assert w.lineage_chain(c) == [int(w.uids[c]), int(w.uids[a])]
        assert w.descendants(b) == {int(w.uids[c])}      # via second parent
        assert w.total_births == 1

    def test_arrays_grow(self, cfg):
        w = World(cfg)
        for k in range(_INIT_CAP + 5):
            _place(w, 'H', [k, 0, 0])
        assert len(w.uids) == len(w.parent_ids) == len(w.second_parent_ids) == w._cap > _INIT_CAP
        assert len(set(w.uids[:w.n].tolist())) == w.n
        assert (w.parent_ids[:w.n] == -1).all()

    def test_remove_swaps_lineage_rows(self, cfg):
        w = World(cfg)
        a = _place(w, 'H', [0, 0, 0])
        _place(w, 'H', [10, 0, 0])
        b = 1
        c = _place(w, 'H', [20, 0, 0], parent_id=int(w.uids[a]),
                   second_parent_id=int(w.uids[b]))
        uid_c, parent_c, second_c = int(w.uids[c]), int(w.parent_ids[c]), int(w.second_parent_ids[c])
        w.remove_particle(a)          # c is swapped into slot 0
        assert w.uids[0] == uid_c and w.parent_ids[0] == parent_c
        assert w.second_parent_ids[0] == second_c


class TestHelpers:
    def _family(self, cfg):
        w = World(cfg)
        g = _place(w, 'H', [0, 0, 0])
        p = _place(w, 'H', [10, 0, 0], parent_id=int(w.uids[g]))
        c = _place(w, 'H', [20, 0, 0], parent_id=int(w.uids[p]))
        other = _place(w, 'H', [30, 0, 0])
        return w, g, p, c, other

    def test_chain_and_depth(self, cfg):
        w, g, p, c, other = self._family(cfg)
        assert w.lineage_chain(c) == [int(w.uids[c]), int(w.uids[p]), int(w.uids[g])]
        assert w.ancestry_depth(c) == 2
        assert w.ancestry_depth(g) == 0
        assert w.lineage_chain(other) == [int(w.uids[other])]

    def test_descendants(self, cfg):
        w, g, p, c, other = self._family(cfg)
        assert w.descendants(g) == {int(w.uids[p]), int(w.uids[c])}
        assert w.descendants(p) == {int(w.uids[c])}
        assert w.descendants(c) == set() and w.descendants(other) == set()

    def test_chain_survives_removed_ancestor(self, cfg):
        w, g, p, c, other = self._family(cfg)
        uid_g, uid_p, uid_c = (int(w.uids[k]) for k in (g, p, c))
        w.remove_particle(p)
        c_now = int(np.flatnonzero(w.uids[:w.n] == uid_c)[0])
        assert w.lineage_chain(c_now) == [uid_c, uid_p, uid_g]
        g_now = int(np.flatnonzero(w.uids[:w.n] == uid_g)[0])
        assert w.descendants(g_now) == {uid_c}


class TestPhysicsEvents:
    def test_fusion_sets_parent(self, cfg):
        w = World(cfg)
        _place(w, 'H', [0, 0, 0], vel=[50.0, 0, 0])
        _place(w, 'H', [1.0, 0, 0], vel=[-50.0, 0, 0])
        reactant_uids = set(w.uids[:2].tolist())
        chemistry._fuse(w)
        assert w.n == 1 and w.total_fusions == 1
        assert {int(w.parent_ids[0]), int(w.second_parent_ids[0])} == reactant_uids
        assert w.total_births == 1
        assert w.ancestry_depth(0) == 1

    def test_accretion_parent_is_heavier(self, cfg):
        w = World(cfg)
        fe = _place(w, 'Fe', [0, 0, 0])
        c = _place(w, 'C', [50.0, 0, 0])
        uid_fe, uid_c = int(w.uids[fe]), int(w.uids[c])
        accretion.update(w)
        assert w.n == 1 and w.symbol_of(0) == 'Fe'
        assert w.parent_ids[0] == uid_fe
        assert w.second_parent_ids[0] == uid_c
        assert w._lineage[int(w.uids[0])] == (uid_fe, uid_c)
        assert w.total_births == 1

    def test_outgassing_parent_is_body(self, cfg):
        cfg.outgassing.rate_per_step = 1e9
        cfg.outgassing.temperature_threshold_K = 1.0
        cfg.renderer = type(cfg)(planet_mass_threshold=20.0, star_mass_threshold=200.0,
                                 hot_temperature_threshold=5e5, reference_temperature_K=20000.0)
        w = World(cfg)
        body = _place(w, 'Fe', [0, 0, 0])
        h = ELEMENTS['H']
        w.masses[body] = ELEMENTS['Fe'].mass * 300          # a star
        w.composition[body, w.elem_ids[body]] = w.masses[body] - 10 * h.mass
        _place(w, 'H', [1e6, 0, 0])                         # donor of H's elem id
        w.composition[body, w.elem_ids[1]] = 10 * h.mass
        uid_body = int(w.uids[body])
        outgassing.update(w)
        assert w.total_outgassing == 1 and w.n == 3
        assert w.parent_ids[2] == uid_body
        assert w.second_parent_ids[2] == -1
        assert w.total_births == 1
        assert w.descendants(body) == {int(w.uids[2])}
