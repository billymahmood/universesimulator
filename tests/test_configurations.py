"""#13 phase B — electron configurations, Hund's rule, promotion, valence, anions."""

from __future__ import annotations
import math
from types import SimpleNamespace
import numpy as np
import pytest

from sim import chemistry, electrons, reactions
from sim.electrons import (ELECTRON_AFFINITY_EV, PROMOTION_EV, configuration_str,
                           lone_pairs, promotes, unpaired_electrons, valence)
from sim.elements import ELEMENTS, ELEMENTS_LIST
from sim.world import World

DT = 0.01


def _place(w, sym, pos, vel=(0.0, 0.0, 0.0)):
    return w.add_particle(ELEMENTS[sym], np.array(pos, float), np.array(vel, float))


def _collide(w, a, b, sep, energy_ev):
    ea, eb = ELEMENTS[a], ELEMENTS[b]
    mu = ea.mass * eb.mass / (ea.mass + eb.mass)
    v_rel = math.sqrt(2 * energy_ev * w.cfg.thermal.ionization_energy_scale / mu)
    i = _place(w, a, [0, 0, 0], [v_rel * eb.mass / (ea.mass + eb.mass), 0, 0])
    j = _place(w, b, [sep, 0, 0], [-v_rel * ea.mass / (ea.mass + eb.mass), 0, 0])
    return i, j


def _world(cfg):
    cfg.simulation.injection_rate = 0
    return World(cfg)


# ---------------------------------------------------------------------------
# Configurations and Hund's rule
# ---------------------------------------------------------------------------

class TestConfigurations:
    @pytest.mark.parametrize('Z, bound, expected', [
        (1, 1, '1s1'),
        (6, 6, '1s2 2s2 2p2'),
        (8, 8, '1s2 2s2 2p4'),
        (19, 19, '1s2 2s2 2p6 3s2 3p6 4s1'),
        (26, 26, '1s2 2s2 2p6 3s2 3p6 4s2 3d6'),
        (26, 24, '1s2 2s2 2p6 3s2 3p6 3d6'),        # Fe²⁺ loses 4s first
        (8, 9, '1s2 2s2 2p5'),                       # O⁻
        (1, 0, ''),                                  # bare proton
    ])
    def test_aufbau(self, Z, bound, expected):
        assert configuration_str(Z, bound) == expected

    @pytest.mark.parametrize('sym, unpaired', [
        ('H', 1), ('He', 0), ('C', 2), ('N', 3), ('O', 2), ('F', 1), ('Ne', 0), ('Fe', 4),
    ])
    def test_hund_unpaired(self, sym, unpaired):
        z = ELEMENTS[sym].Z
        assert unpaired_electrons(z, z) == unpaired


# ---------------------------------------------------------------------------
# Valence derived from configuration
# ---------------------------------------------------------------------------

class TestValence:
    def test_matches_the_old_table_from_h_to_ca(self):
        """max_bonds is now only a cross-check: derived valence must agree."""
        for e in ELEMENTS_LIST:
            if e.Z > 20 or e.symbol == 'Be8':      # Be-8: nuclear transient, chemically Be
                continue
            assert valence(e.Z, e.Z) == e.max_bonds, e.symbol

    def test_promotion_explains_tetravalent_carbon(self):
        assert unpaired_electrons(6, 6) == 2
        assert PROMOTION_EV[6] == pytest.approx(4.18, abs=0.01)
        assert promotes(6) and valence(6, 6) == 4

    def test_promotion_only_where_it_pays(self):
        for z in PROMOTION_EV:
            assert promotes(z)                     # all seven pay with real bond energies
        assert not promotes(7)                     # N has no s→p promotion to make

    def test_d_block_keeps_table_value(self):
        """Decision D3 until dative bonds exist."""
        for sym in ('Ti', 'Fe', 'Ni'):
            z = ELEMENTS[sym].Z
            assert valence(z, z) == ELEMENTS[sym].max_bonds == 6
            assert unpaired_electrons(z, z) < 6

    @pytest.mark.parametrize('sym, bound_delta, expected', [
        ('O', +1, 1),     # O⁻ 2p⁵: one unpaired, like F
        ('Cl', +1, 0),    # Cl⁻: closed shell, like Ar
        ('H', +1, 0),     # H⁻ 1s²: closed shell, like He
        ('C', +1, 3),     # C⁻ 2p³: like N
    ])
    def test_anion_valence_is_isoelectronic(self, sym, bound_delta, expected):
        z = ELEMENTS[sym].Z
        assert valence(z, z + bound_delta) == expected

    @pytest.mark.parametrize('sym, pairs', [('C', 0), ('N', 1), ('O', 2), ('F', 3), ('H', 0)])
    def test_lone_pairs(self, sym, pairs):
        z = ELEMENTS[sym].Z
        assert lone_pairs(z, z) == pairs


# ---------------------------------------------------------------------------
# Chemistry uses derived valence
# ---------------------------------------------------------------------------

class TestChemistryUsesElectrons:
    def test_anion_with_closed_shell_cannot_bond(self, cfg):
        w = _world(cfg)
        r_eq = 2 * ELEMENTS['H'].covalent_radius
        a = _place(w, 'H', [0, 0, 0])
        _place(w, 'H', [r_eq * 1.1, 0, 0])
        w.bound_electrons[a] = 2                   # H⁻
        chemistry._form_bonds(w)
        assert not w.bonds

    def test_neutral_pair_still_bonds(self, cfg):
        w = _world(cfg)
        r_eq = 2 * ELEMENTS['H'].covalent_radius
        _place(w, 'H', [0, 0, 0])
        _place(w, 'H', [r_eq * 1.1, 0, 0])
        chemistry._form_bonds(w)
        assert len(w.bonds) == 1

    def test_oxide_anion_bonds_once(self, cfg):
        """O⁻ has one unpaired electron, so it takes one bond (like F)."""
        w = _world(cfg)
        o = _place(w, 'O', [0, 0, 0])
        w.bound_electrons[o] = 9
        r_eq = ELEMENTS['O'].covalent_radius + ELEMENTS['H'].covalent_radius
        _place(w, 'H', [r_eq * 1.1, 0, 0])
        _place(w, 'H', [-r_eq * 1.1, 0, 0])
        chemistry._form_bonds(w)
        assert w.bond_counts[o] == 1


# ---------------------------------------------------------------------------
# Anions from collisions
# ---------------------------------------------------------------------------

class TestAnions:
    def test_electron_affinity_data(self):
        assert ELECTRON_AFFINITY_EV[1] == pytest.approx(0.754, abs=1e-3)
        assert ELECTRON_AFFINITY_EV[17] == pytest.approx(3.613, abs=1e-3)
        for z in (2, 4, 7, 10, 12, 18):            # He, Be, N, Ne, Mg, Ar: no stable anion
            assert z not in ELECTRON_AFFINITY_EV

    def test_ion_pair_forms_between_ie_minus_ea_and_ie(self, cfg):
        """Na + Cl → Na⁺ + Cl⁻ costs 5.139 − 3.613 = 1.53 eV, below Na's 5.14 eV IE."""
        w = _world(cfg)
        na, cl = _collide(w, 'Na', 'Cl', 150.0, 3.0)
        e0 = electrons._relative_ke(w, na, cl)
        electrons.update(w, DT)
        assert w.total_charge_transfers == 1 and w.total_ionizations == 0
        assert w.bound_electrons[na] == 10 and w.bound_electrons[cl] == 18
        assert w.ionized[na] and not w.ionized[cl]
        cost = (electrons.IONIZATION_ENERGIES_EV[11][0] - ELECTRON_AFFINITY_EV[17])
        assert e0 - electrons._relative_ke(w, na, cl) == pytest.approx(
            cost * cfg.thermal.ionization_energy_scale, rel=1e-6)

    def test_no_ion_pair_below_threshold(self, cfg):
        w = _world(cfg)
        _collide(w, 'Na', 'Cl', 150.0, 1.4)
        electrons.update(w, DT)
        assert w.total_charge_transfers == 0

    def test_no_anion_for_elements_without_affinity(self, cfg):
        w = _world(cfg)
        _collide(w, 'Na', 'Ne', 150.0, 4.9)          # Ne has no stable anion
        electrons.update(w, DT)
        assert w.total_charge_transfers == 0

    def test_anion_detaches_for_its_affinity(self, cfg):
        w = _world(cfg)
        h, he = _collide(w, 'H', 'He', 100.0, 1.0)
        w.bound_electrons[h] = 2                      # H⁻, EA 0.754 eV
        electrons.update(w, DT)
        assert w.bound_electrons[h] == 1 and w.total_ionizations == 1
        assert electrons.next_ionization_ev(1, 2) == pytest.approx(0.754195)

    def test_anions_do_not_count_as_free_electrons(self, cfg):
        """An H⁺ surrounded only by anions sees no electron gas."""
        w = _world(cfg)
        p = _place(w, 'H', [0, 0, 0])
        w.bound_electrons[p] = 0
        for k in range(3):
            q = _place(w, 'Cl', [150.0 * (k + 1), 0, 0])
            w.bound_electrons[q] = 18
        cfg.electrons = SimpleNamespace(radiative_rate_scale=1e30, collision_radius_factor=2.0,
                                        density_radius=600.0)
        electrons.update(w, DT)
        assert w.total_recombinations == 0
