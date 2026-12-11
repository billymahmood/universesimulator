"""Tests for sim/electrons.py — electrons as quantised per-atom states (#13 phase A)."""

from __future__ import annotations
import math
from types import SimpleNamespace
import numpy as np
import pytest

from sim import electrons, spectra
from sim.electrons import IONIZATION_ENERGIES_EV, h_line_nm
from sim.elements import ELEMENTS, ELEMENTS_LIST
from sim.world import World

DT = 0.01


def _place(w, sym, pos, vel=(0.0, 0.0, 0.0)):
    return w.add_particle(ELEMENTS[sym], np.array(pos, float), np.array(vel, float))


def _collide(w, a, b, sep, energy_ev):
    """Two atoms `sep` apart, CM at rest, with relative KE = energy_ev."""
    ea, eb = ELEMENTS[a], ELEMENTS[b]
    mu = ea.mass * eb.mass / (ea.mass + eb.mass)
    v_rel = math.sqrt(2 * energy_ev * w.cfg.thermal.ionization_energy_scale / mu)
    i = _place(w, a, [0, 0, 0], [v_rel * eb.mass / (ea.mass + eb.mass), 0, 0])
    j = _place(w, b, [sep, 0, 0], [-v_rel * ea.mass / (ea.mass + eb.mass), 0, 0])
    return i, j


def _rel_ke(w, i, j):
    return electrons._relative_ke(w, i, j)


def _world(cfg, **electron_cfg):
    cfg.simulation.injection_rate = 0
    cfg.electrons = SimpleNamespace(**{'radiative_rate_scale': 1.0, 'collision_radius_factor': 2.0,
                                       'density_radius': 300.0, **electron_cfg})
    return World(cfg)


def _with_photons(cfg):
    cfg.photons.speed_of_light_sim = 20000.0
    cfg.photons.emission_rate_scale = 0.0          # no thermal photons, only electron lines
    cfg.photons.absorption_cross_section = 0.0
    return cfg


# ---------------------------------------------------------------------------
# Data and units
# ---------------------------------------------------------------------------

class TestData:
    def test_every_element_has_z_successive_energies(self):
        for e in ELEMENTS_LIST:
            ies = IONIZATION_ENERGIES_EV[e.Z]
            assert len(ies) == e.Z
            assert all(b > a for a, b in zip(ies, ies[1:])), e.symbol

    def test_first_ie_matches_element_table(self):
        for e in ELEMENTS_LIST:
            assert IONIZATION_ENERGIES_EV[e.Z][0] == pytest.approx(e.ionization_energy, rel=2e-3), e.symbol

    def test_last_ie_is_hydrogen_like(self):
        """One electron left: E = Z² · 13.6 eV, up to small relativistic terms."""
        for e in ELEMENTS_LIST:
            last = IONIZATION_ENERGIES_EV[e.Z][-1]
            assert last == pytest.approx(e.Z ** 2 * 13.6057, rel=0.015), e.symbol

    def test_shell_closure_jump_sits_after_the_valence_electrons(self):
        """The big jump in successive IEs comes after the outer-shell electrons."""
        for sym, n_outer in (('Na', 1), ('Mg', 2), ('Al', 3), ('C', 4), ('O', 6)):
            ies = IONIZATION_ENERGIES_EV[ELEMENTS[sym].Z]
            ratios = [b / a for a, b in zip(ies, ies[1:])][:n_outer + 2]   # outer shell + next
            assert int(np.argmax(ratios)) + 1 == n_outer, sym

    def test_hydrogen_lines(self):
        assert h_line_nm(2, 1) == pytest.approx(121.567, abs=0.01)     # Lyman-α (vacuum)
        assert h_line_nm(3, 2) == pytest.approx(656.46, abs=0.05)      # Balmer-α (vacuum)
        assert h_line_nm(4, 2) == pytest.approx(486.27, abs=0.05)      # Balmer-β

    def test_sim_time_unit(self, cfg):
        u = electrons._Units(SimpleNamespace(thermal=SimpleNamespace(ionization_energy_scale=36770.0)))
        assert u.sim_second_s == pytest.approx(19.52e-15, rel=1e-3)


# ---------------------------------------------------------------------------
# #13 acceptance criteria (as reworded for option B)
# ---------------------------------------------------------------------------

class TestAcceptance:
    def test_neutral_h_in_vacuum_stays_neutral_and_ground(self, cfg):
        w = _world(cfg)
        _place(w, 'H', [0, 0, 0], [1500.0, 0, 0])      # fast, but alone
        for _ in range(500):
            w.step(DT)
        assert w.bound_electrons[0] == 1 and w.excitation[0] == 0 and not w.ionized[0]

    def test_ionised_h_feels_no_force_from_itself(self, cfg):
        w = _world(cfg)
        _place(w, 'H', [0, 0, 0])
        w.bound_electrons[0] = 0
        for _ in range(50):
            w.step(DT)
        assert w.ionized[0]
        np.testing.assert_array_equal(w.velocities[0], [0, 0, 0])
        np.testing.assert_array_equal(w.positions[0], [0, 0, 0])

    def test_excited_h_emits_lyman_alpha(self, cfg):
        w = _world(_with_photons(cfg), radiative_rate_scale=1e9)   # force a prompt decay
        _place(w, 'H', [0, 0, 0])
        w.excitation[0] = 1                                        # n = 2
        electrons.update(w, DT)
        assert w.excitation[0] == 0 and w.total_line_photons == 1
        k = int(np.flatnonzero(w.photons.alive)[0])
        assert w.photons.wavelengths[k] == pytest.approx(121.567, abs=0.01)
        assert w.photons.energies[k] == pytest.approx(
            spectra.energy_ev(121.567) * cfg.thermal.ionization_energy_scale, rel=1e-4)


# ---------------------------------------------------------------------------
# Collisional ionisation and excitation
# ---------------------------------------------------------------------------

class TestCollisions:
    def test_below_threshold_nothing_happens(self, cfg):
        w = _world(cfg)
        i, j = _collide(w, 'He', 'He', 100.0, 20.0)          # He first IE 24.6 eV
        electrons.update(w, DT)
        assert w.total_ionizations == 0 and not w.ionized[:2].any()

    def test_ionisation_takes_exactly_the_ionisation_energy(self, cfg):
        w = _world(cfg)
        i, j = _collide(w, 'H', 'He', 100.0, 20.0)           # H 13.6 < 20 < He 24.6
        scale = cfg.thermal.ionization_energy_scale
        e0 = _rel_ke(w, i, j)
        p0 = w.masses[:2, None] * w.velocities[:2]
        electrons.update(w, DT)
        assert w.ionized[i] and not w.ionized[j]
        assert w.bound_electrons[i] == 0
        assert e0 - _rel_ke(w, i, j) == pytest.approx(13.5984 * scale, rel=1e-6)
        np.testing.assert_allclose((w.masses[:2, None] * w.velocities[:2]).sum(0), p0.sum(0), atol=1e-9)

    def test_helium_needs_more_than_hydrogen(self, cfg):
        w = _world(cfg)
        _collide(w, 'He', 'He', 100.0, 24.0)
        electrons.update(w, DT)
        assert w.total_ionizations == 0
        w2 = _world(cfg)
        _collide(w2, 'He', 'He', 100.0, 25.0)
        electrons.update(w2, DT)
        assert w2.total_ionizations == 1

    def test_alkali_ionises_before_noble_gas(self, cfg):
        w = _world(cfg)
        na, ar = _collide(w, 'Na', 'Ar', 150.0, 10.0)        # Na 5.14 eV, Ar 15.76 eV
        electrons.update(w, DT)
        assert w.ionized[na] and not w.ionized[ar]

    def test_successive_ionisation_uses_the_next_energy(self, cfg):
        w = _world(cfg)
        i, j = _collide(w, 'He', 'He', 100.0, 40.0)
        w.bound_electrons[i] = 1                              # He⁺: next IE 54.4 eV
        w.bound_electrons[j] = 1
        electrons.update(w, DT)
        assert w.total_ionizations == 0                      # 40 eV < 54.4 eV
        assert electrons.next_ionization_ev(2, 1) == pytest.approx(54.4178)

    def test_distant_fast_pair_does_not_collide(self, cfg):
        w = _world(cfg)
        _collide(w, 'H', 'H', 1000.0, 50.0)
        electrons.update(w, DT)
        assert w.total_ionizations == 0

    def test_excitation_between_lyman_alpha_and_ionisation(self, cfg):
        w = _world(cfg)
        i, j = _collide(w, 'H', 'H', 100.0, 11.0)            # 10.2 eV ≤ 11 < 13.6 eV
        e0 = _rel_ke(w, i, j)
        electrons.update(w, DT)
        assert w.total_excitations == 1 and w.total_ionizations == 0
        assert sorted(w.excitation[:2].tolist()) == [0, 1]
        lift = (electrons.h_level_ev(1) - electrons.h_level_ev(2)) * cfg.thermal.ionization_energy_scale
        assert e0 - _rel_ke(w, i, j) == pytest.approx(lift, rel=1e-6)

    def test_excited_h_ionises_more_easily(self, cfg):
        w = _world(cfg)
        i, j = _collide(w, 'H', 'He', 100.0, 4.0)
        w.excitation[i] = 1                                   # n = 2: 3.4 eV to ionise
        electrons.update(w, DT)
        assert w.ionized[i] and w.excitation[i] == 0

    def test_collisional_ionisation_breaks_bonds(self, cfg):
        from sim.particle import Bond
        from sim import chemistry
        w = _world(cfg)
        i, j = _collide(w, 'H', 'He', 100.0, 20.0)
        k = _place(w, 'H', [-62.0, 0, 0], w.velocities[i])
        w.bonds.append(Bond(i, k, 62.0, 50.0, 0.8))
        w.bond_counts[i] = w.bond_counts[k] = 1
        electrons.update(w, DT)
        chemistry._break_bonds(w)
        assert w.ionized[i] and not w.bonds


# ---------------------------------------------------------------------------
# Radiative relaxation
# ---------------------------------------------------------------------------

class TestRelaxation:
    def test_real_lifetime_by_default(self, cfg):
        """Real A values: a 2p-averaged n = 2 lives ~2.1 ns, i.e. ~2.4 × 10⁵ test steps."""
        u = electrons._Units(cfg)
        p_step = -math.expm1(-4.6986e8 * DT * u.sim_second_s)
        assert p_step < 1e-4
        w = _world(cfg)
        _place(w, 'H', [0, 0, 0])
        w.excitation[0] = 1
        for _ in range(200):
            electrons.update(w, DT)
        assert w.excitation[0] == 1

    def test_rate_scale_speeds_relaxation(self, cfg):
        w = _world(cfg, radiative_rate_scale=1e9)
        _place(w, 'H', [0, 0, 0])
        w.excitation[0] = 2
        electrons.update(w, DT)
        assert w.excitation[0] < 2

    def test_n3_branching_follows_einstein_a(self, cfg):
        w = _world(_with_photons(cfg), radiative_rate_scale=1e9)
        cfg.photons.capacity = 5000
        to_n2 = 0
        trials = 2000
        for t in range(trials):
            w.time = t * 1e-3                                # fresh RNG stream per trial
            if w.n == 0:
                _place(w, 'H', [0, 0, 0])
            w.excitation[0] = 2
            w.velocities[0] = 0.0
            electrons.update(w, DT)
            # n = 3 → 2 (Balmer-α) then possibly 2 → 1 in the same pass is not
            # done: one transition per step.
            to_n2 += int(w.excitation[0] == 1)
        expected = 4.4101e7 / (4.4101e7 + 5.5751e7)          # 0.442
        assert to_n2 / trials == pytest.approx(expected, abs=0.035)

    def test_emission_recoil_conserves_momentum(self, cfg):
        w = _world(_with_photons(cfg), radiative_rate_scale=1e9)
        _place(w, 'H', [0, 0, 0])
        w.excitation[0] = 1
        electrons.update(w, DT)
        k = int(np.flatnonzero(w.photons.alive)[0])
        p_photon = w.photons.directions[k] * w.photons.energies[k] / cfg.photons.speed_of_light_sim
        np.testing.assert_allclose(w.masses[0] * w.velocities[0] + p_photon, 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Recombination
# ---------------------------------------------------------------------------

def _ion_cloud(cfg, spacing, speed, n_side=3, **electron_cfg):
    w = _world(cfg, **electron_cfg)
    rng = np.random.default_rng(0)
    for a in range(n_side):
        for b in range(n_side):
            for c in range(n_side):
                k = _place(w, 'H', np.array([a, b, c]) * spacing, rng.normal(0, speed, 3))
                w.bound_electrons[k] = 0
    return w


class TestRecombination:
    def test_dense_cool_plasma_recombines_quickly(self, cfg):
        """Three-body recombination dominates at liquid-like densities."""
        w = _ion_cloud(cfg, spacing=150.0, speed=1.0)
        electrons.update(w, DT)
        assert w.total_recombinations == w.n
        assert not w.ionized[:w.n].any()

    def test_diffuse_hot_plasma_stays_ionised(self, cfg):
        w = _ion_cloud(cfg, spacing=2000.0, speed=3000.0)
        for _ in range(20):
            electrons.update(w, DT)
        assert w.total_recombinations == 0

    def test_lone_ion_keeps_its_charge(self, cfg):
        """Its freed electron has left; no electron gas, no recombination."""
        w = _ion_cloud(cfg, spacing=2000.0, speed=1.0, n_side=1, radiative_rate_scale=1e30)
        for _ in range(20):
            electrons.update(w, DT)
        assert w.ionized[0] and w.total_recombinations == 0

    def test_radiative_recombination_emits_at_the_lyman_limit(self, cfg):
        # Hot (three-body negligible) ions close enough to share an electron gas.
        w = _ion_cloud(_with_photons(cfg), spacing=200.0, speed=3000.0, n_side=2,
                       radiative_rate_scale=1e30)
        electrons.update(w, DT)
        assert w.total_recombinations == w.n == w.total_line_photons
        lam = w.photons.wavelengths[w.photons.alive]
        np.testing.assert_allclose(lam, spectra.HC_EV_NM / 13.5984, rtol=1e-4)  # 91.18 nm

    def test_three_body_recombination_conserves_momentum_and_returns_energy(self, cfg):
        w = _ion_cloud(cfg, spacing=150.0, speed=1.0, n_side=2)
        p0 = (w.masses[:w.n, None] * w.velocities[:w.n]).sum(0)
        ke0 = 0.5 * float((w.masses[:w.n] * (w.velocities[:w.n] ** 2).sum(1)).sum())
        electrons.update(w, DT)
        assert w.total_recombinations == w.n
        p1 = (w.masses[:w.n, None] * w.velocities[:w.n]).sum(0)
        ke1 = 0.5 * float((w.masses[:w.n] * (w.velocities[:w.n] ** 2).sum(1)).sum())
        np.testing.assert_allclose(p1, p0, atol=1e-6)
        assert ke1 - ke0 == pytest.approx(w.n * 13.5984 * cfg.thermal.ionization_energy_scale, rel=1e-6)


# ---------------------------------------------------------------------------
# Integration with the rest of the world
# ---------------------------------------------------------------------------

def test_arrays_follow_swap_remove_and_growth(cfg):
    w = _world(cfg)
    a = _place(w, 'He', [0, 0, 0])
    _place(w, 'H', [1000, 0, 0])
    w.bound_electrons[1] = 0
    w.excitation[1] = 0
    w.remove_particle(a)                    # H swaps into slot 0
    assert w.bound_electrons[0] == 0 and w.elem_ids[0] == ELEMENTS_LIST.index(ELEMENTS['H'])
    for k in range(w._cap + 1):
        _place(w, 'C', [k * 1000.0, 5000, 0])
    assert (w.bound_electrons[1:w.n] == 6).all()


def test_ionisation_wakes_time_tiers(cfg):
    from sim.timetiers import _EVENT_COUNTERS
    assert {'total_ionizations', 'total_recombinations', 'total_excitations'} <= set(_EVENT_COUNTERS)


def test_snapshot_round_trips_electron_state(cfg, tmp_path):
    w = _world(cfg)
    _place(w, 'O', [0, 0, 0])
    _place(w, 'H', [5000, 0, 0])
    w.bound_electrons[0] = 6
    w.excitation[1] = 2
    w.total_ionizations = 7
    w.save(tmp_path / 'w.npz')
    loaded = World.load(tmp_path / 'w.npz')
    np.testing.assert_array_equal(loaded.bound_electrons[:2], [6, 1])
    np.testing.assert_array_equal(loaded.excitation[:2], [0, 2])
    assert loaded.total_ionizations == 7
