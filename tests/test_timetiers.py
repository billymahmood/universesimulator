"""Tests for sim/timetiers.py — fine / coarse time tiers (#10)."""

from __future__ import annotations
import time
from types import SimpleNamespace
import numpy as np
import pytest

from sim import diagnostics
from sim.elements import ELEMENTS
from sim.world import World

DT = 0.01


def _tiers_on(cfg, **overrides):
    p = dict(enabled=True, coarse_dt_factor=8.0, quiet_steps=5, speed_fraction=0.5,
             accel_eta=0.5, min_speedup=2.0, bond_stretch_fraction=0.8)
    p.update(overrides)
    cfg.time_tiers = SimpleNamespace(**p)
    cfg.simulation.injection_rate = 0
    cfg.accretion.accretion_radius = 0.0     # keep test atoms from merging
    return cfg


def _add(w, sym, pos, vel=(0.0, 0.0, 0.0)):
    return w.add_particle(ELEMENTS[sym], np.array(pos, float), np.array(vel, float))


def _sparse_cloud(w, n, spacing=2000.0, speed=1.0, seed=0):
    """n slow He atoms on a jittered grid, far outside every interaction range."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(n ** (1 / 3)))
    for k in range(n):
        ijk = np.array([k % side, (k // side) % side, k // side ** 2], float)
        pos = (ijk - side / 2) * spacing + rng.uniform(-50, 50, 3)
        _add(w, 'He', pos, rng.normal(0, speed, 3))


def _run(w, steps, dt=DT):
    for _ in range(steps):
        w.step(dt)


# ---------------------------------------------------------------------------
# Auto switching
# ---------------------------------------------------------------------------

class TestAutoSwitch:
    def test_disabled_by_default(self, cfg):
        w = World(cfg)
        _sparse_cloud(w, 8)
        _run(w, 30)
        assert w.tiers.coarse_steps == 0 and w.tiers.active == 'fine'

    def test_empty_world_goes_coarse(self, cfg):
        w = World(_tiers_on(cfg))
        _run(w, 7)
        assert w.tiers.active == 'coarse'
        assert w.time == pytest.approx(5 * DT + 2 * 8 * DT)   # 5 quiet fine steps, then 8× steps

    def test_vacuum_goes_coarse_within_a_few_steps(self, cfg):
        w = World(_tiers_on(cfg))
        _sparse_cloud(w, 27)
        steps = 0
        while w.tiers.active != 'coarse':
            w.step(DT)
            steps += 1
            assert steps <= 7, 'did not switch to coarse'
        assert w.tiers.label == 'coarse (auto)'

    def test_crowded_world_stays_fine(self, cfg):
        w = World(_tiers_on(cfg))
        _add(w, 'He', [0, 0, 0])
        _add(w, 'He', [100, 0, 0])          # inside the VdW / pressure cutoffs
        _run(w, 30)
        assert w.tiers.coarse_steps == 0

    def test_fast_particle_stays_fine(self, cfg):
        w = World(_tiers_on(cfg))
        _sparse_cloud(w, 8)
        w.velocities[0] = [0.6 * cfg.physics.max_velocity, 0, 0]
        _run(w, 3)
        assert not w.tiers.is_quiet(w, DT)

    def test_new_neighbour_drops_back_to_fine_next_step(self, cfg):
        w = World(_tiers_on(cfg))
        _sparse_cloud(w, 8)
        _run(w, 10)
        assert w.tiers.active == 'coarse'
        _add(w, 'He', w.positions[0] + [50.0, 0, 0])
        w.step(DT)                           # this step notices the crowding …
        w.step(DT)                           # … so this one runs fine
        assert w.tiers.active == 'fine'

    def test_coarse_dt_capped_by_acceleration(self, cfg):
        w = World(_tiers_on(cfg))
        _sparse_cloud(w, 8)
        _run(w, 2)
        w.forces_cur[0] = [1e9, 0, 0]
        eps = cfg.physics.softening_length
        a = 1e9 / w.masses[0]
        assert w.tiers.coarse_dt(w, DT) == pytest.approx(max(DT, 0.5 * np.sqrt(eps / a)))


# ---------------------------------------------------------------------------
# No missed events at the boundary
# ---------------------------------------------------------------------------

def _head_on(cfg, tiers: bool):
    if tiers:
        _tiers_on(cfg)
    else:
        cfg.simulation.injection_rate = 0
    w = World(cfg)
    _add(w, 'H', [-3000.0, 0, 0], [150.0, 0, 0])
    _add(w, 'H', [3000.0, 0, 0], [-150.0, 0, 0])
    return w


def test_fusion_still_happens_after_coarse_approach(cfg):
    import copy
    fine = _head_on(copy.deepcopy(cfg), tiers=False)
    tiered = _head_on(cfg, tiers=True)
    _run(fine, 3000)
    _run(tiered, 3000)
    assert fine.total_fusions == 1
    assert tiered.total_fusions == 1
    assert tiered.tiers.coarse_steps > 0 and tiered.tiers.transitions >= 2


def test_bond_still_forms_after_coarse_approach(cfg):
    cfg.chemistry.fusion_enabled = False
    w = _head_on(cfg, tiers=True)
    w.velocities[0] = [20.0, 0, 0]
    w.velocities[1] = [-20.0, 0, 0]
    _run(w, 20000)
    assert w.tiers.coarse_steps > 0
    assert w.total_bonds_formed >= 1


# ---------------------------------------------------------------------------
# Conservation across many tier transitions
# ---------------------------------------------------------------------------

def _pure_gravity(cfg):
    cfg.simulation.injection_rate = 0
    cfg.thermal.pressure_constant = 0.0
    cfg.thermal.vdw_strength = 0.0
    cfg.thermal.vdw_dispersion_scale = 0.0
    cfg.chemistry.fusion_enabled = False
    cfg.accretion.accretion_radius = 0.0
    cfg.reactions.reaction_radius = 0.0
    cfg.physics.gravity_constant = 2.0e4
    cfg.physics.softening_length = 40.0
    w = World(cfg)
    _sparse_cloud(w, 27, spacing=600.0, speed=0.0, seed=3)
    w.velocities[:w.n] = 0.0
    return w


def test_energy_conserved_across_transitions(cfg):
    w = _pure_gravity(_tiers_on(cfg))
    w._recompute_forces()
    e0 = diagnostics.total_energy(w)
    p0 = diagnostics.linear_momentum(w)
    for k in range(60):                   # 60 forced transitions
        w.tiers.mode = 'coarse' if k % 2 else 'fine'
        _run(w, 10)
    assert w.tiers.transitions >= 59
    assert np.linalg.norm(w.vel, axis=1).max() > 10.0   # the cluster actually moved
    drift = abs(diagnostics.total_energy(w) - e0) / abs(e0)
    assert drift < 1e-3, f'energy drift {drift:.2e}'
    p_scale = float(np.sum(w.masses[:w.n] * np.linalg.norm(w.vel, axis=1)))
    np.testing.assert_allclose(diagnostics.linear_momentum(w), p0, atol=1e-8 * p_scale)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------

def test_coarse_is_at_least_5x_faster_per_sim_second(cfg):
    def wall_per_sim_second(mode):
        w = World(_tiers_on(cfg))
        _sparse_cloud(w, 200, spacing=1200.0)
        w.tiers.mode = mode
        _run(w, 5)
        t0, s0 = time.perf_counter(), w.time
        while w.time - s0 < 1.0:
            w.step(DT)
        return (time.perf_counter() - t0) / (w.time - s0), w.n

    fine, n_fine = wall_per_sim_second('fine')
    coarse, n_coarse = wall_per_sim_second('coarse')
    assert n_fine == n_coarse == 200
    assert fine / coarse >= 5.0, f'only {fine / coarse:.1f}x faster'


# ---------------------------------------------------------------------------
# Manual override and persistence
# ---------------------------------------------------------------------------

def test_manual_toggle_cycles_and_is_respected(cfg):
    w = World(_tiers_on(cfg))
    _add(w, 'He', [0, 0, 0])
    _add(w, 'He', [100, 0, 0])            # crowded: auto would stay fine
    assert w.tiers.cycle_mode() == 'fine'
    assert w.tiers.cycle_mode() == 'coarse'
    _run(w, 3)
    assert w.tiers.active == 'coarse' and w.tiers.label == 'coarse (coarse)'
    assert w.tiers.cycle_mode() == 'auto'
    _run(w, 2)
    assert w.tiers.active == 'fine'        # auto takes over again


def test_forced_fine_never_goes_coarse(cfg):
    w = World(_tiers_on(cfg))
    _sparse_cloud(w, 8)
    w.tiers.mode = 'fine'
    _run(w, 30)
    assert w.tiers.coarse_steps == 0


def test_snapshot_mid_coarse_resumes_identically(cfg, tmp_path):
    w = World(_tiers_on(cfg))
    _sparse_cloud(w, 27)
    _run(w, 12)
    assert w.tiers.active == 'coarse'
    w.save(tmp_path / 'w.npz')
    loaded = World.load(tmp_path / 'w.npz')
    assert loaded.tiers.state_dict() == w.tiers.state_dict()
    _add(w, 'He', w.positions[0] + [80.0, 0, 0])
    _add(loaded, 'He', loaded.positions[0] + [80.0, 0, 0])
    _run(w, 20)
    _run(loaded, 20)
    np.testing.assert_array_equal(w.positions[:w.n], loaded.positions[:loaded.n])
    assert w.tiers.state_dict() == loaded.tiers.state_dict()
