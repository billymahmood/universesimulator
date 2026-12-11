"""Ionisation lifecycle (#13 phase A replaces the old KE-threshold model).

Ionisation now happens in collisions, gated by NIST ionisation energies, and
``world.ionized`` is derived from the electron state (charge > 0). The
detailed physics is tested in tests/test_electrons.py; these tests cover the
plasma flag's consumers: bonds break on ionisation and ions cannot bond."""

from __future__ import annotations
import numpy as np
from sim.world import World
from sim.elements import ELEMENTS
from sim.particle import Bond
from sim import chemistry, electrons


def _place(world, sym: str, pos, vel=None):
    if vel is None:
        vel = np.zeros(3)
    return world.add_particle(ELEMENTS[sym], np.array(pos, dtype=float), np.array(vel, dtype=float))


class TestIonizedFlagIsDerived:
    def test_lone_fast_atom_is_not_ionised(self, cfg):
        """The old model ionised any atom with enough lab-frame KE. A single
        atom in vacuum has nothing to collide with, so it stays neutral."""
        w = World(cfg)
        _place(w, 'H', [0.0, 0.0, 0.0], vel=[5000.0, 0.0, 0.0])
        electrons.update(w, 0.01)
        assert not w.ionized[0]

    def test_flag_tracks_bound_electrons(self, cfg):
        w = World(cfg)
        _place(w, 'O', [0.0, 0.0, 0.0])
        w.bound_electrons[0] = 6
        electrons.update(w, 0.01)
        assert w.ionized[0]

    def test_skipped_when_thermal_cfg_absent(self, cfg):
        del cfg.thermal
        w = World(cfg)
        _place(w, 'H', [0.0, 0.0, 0.0], vel=[5000.0, 0.0, 0.0])
        _place(w, 'H', [50.0, 0.0, 0.0], vel=[-5000.0, 0.0, 0.0])
        electrons.update(w, 0.01)   # must not raise
        assert not w.ionized[:2].any()


class TestIonizationBreaksBonds:
    def test_ionising_a_bonded_atom_breaks_its_bond(self, cfg):
        w = World(cfg)
        _place(w, 'H', [0.0,  0.0, 0.0])
        _place(w, 'H', [62.0, 0.0, 0.0])
        w.bonds.append(Bond(0, 1, 62.0, 50.0, 0.8))
        w.bond_counts[0] = 1
        w.bond_counts[1] = 1

        w.ionized[0] = True
        chemistry._break_bonds(w)
        assert len(w.bonds) == 0
        assert w.bond_counts[0] == 0
        assert w.bond_counts[1] == 0

    def test_ionised_atom_cannot_form_new_bond(self, cfg):
        w = World(cfg)
        r_eq = ELEMENTS['H'].covalent_radius * 2
        _place(w, 'H', [0.0,        0.0, 0.0])
        _place(w, 'H', [r_eq * 1.2, 0.0, 0.0])
        w.ionized[0] = True
        chemistry._form_bonds(w)
        assert len(w.bonds) == 0
