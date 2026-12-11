"""Tests for scenario presets (#9) — presets/*.yaml + sim/scenarios.py."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest
import yaml

from sim.elements import ELEMENTS_LIST
from sim.persistence import _to_ns
from sim.polymers import identify_polymers
from sim.world import World

PRESETS_DIR = Path(__file__).resolve().parent.parent / 'presets'
PRESETS = ('early_universe', 'protoplanetary_disk', 'primordial_soup')


def _cfg(name):
    with open(PRESETS_DIR / f'{name}.yaml') as f:
        return _to_ns(yaml.safe_load(f))


def _mass_ratios(w):
    elem_masses = np.array([ELEMENTS_LIST[e].mass for e in w.elem_ids[:w.n]])
    return w.masses[:w.n] / elem_masses


def test_early_universe_is_exact_copy_of_settings():
    root = PRESETS_DIR.parent
    with open(root / 'settings.yaml') as a, open(PRESETS_DIR / 'early_universe.yaml') as b:
        assert yaml.safe_load(a) == yaml.safe_load(b)


@pytest.mark.parametrize('name', PRESETS)
def test_preset_runs(name):
    cfg = _cfg(name)
    w = World(cfg)
    for _ in range(100):
        w.step(cfg.simulation.time_step)
    assert w.n > 0
    assert np.isfinite(w.pos).all() and np.isfinite(w.vel).all()


@pytest.mark.parametrize('name', ('protoplanetary_disk', 'primordial_soup'))
def test_seeded_particles_are_primordial_not_injected(name):
    w = World(_cfg(name))
    assert w.n > 0
    assert w.total_injected == 0 and w.total_births == 0
    assert (w.parent_ids[:w.n] == -1).all()


def test_star_disk_is_deterministic():
    a, b = World(_cfg('protoplanetary_disk')), World(_cfg('protoplanetary_disk'))
    assert a.n == b.n
    for name in ('positions', 'velocities', 'masses', 'elem_ids'):
        np.testing.assert_array_equal(getattr(a, name)[:a.n], getattr(b, name)[:b.n])


def test_star_disk_central_body_is_a_star():
    cfg = _cfg('protoplanetary_disk')
    w = World(cfg)
    assert _mass_ratios(w)[0] >= cfg.renderer.star_mass_threshold
    assert np.allclose(w.positions[0], 0.0)


def test_star_disk_starts_on_circular_orbits():
    cfg = _cfg('protoplanetary_disk')
    w = World(cfg)
    M, G = w.masses[0], cfg.physics.gravity_constant
    pos, vel = w.positions[1:w.n], w.velocities[1:w.n]
    r = np.linalg.norm(pos[:, :2], axis=1)
    v_tan = np.abs(pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]) / r
    ratio = v_tan / np.sqrt(G * M / r)
    np.testing.assert_allclose(ratio, 1.0, atol=0.01)
    assert (np.abs(vel[:, 2]) < 0.05 * np.linalg.norm(vel[:, :2], axis=1)).all()


def test_star_disk_rejects_sub_stellar_mass():
    cfg = _cfg('protoplanetary_disk')
    cfg.initial_state.generators[0].central_mass = 10.0
    with pytest.raises(ValueError, match='would not be a star'):
        World(cfg)


def test_soup_box_temperature_and_bounds():
    cfg = _cfg('primordial_soup')
    w = World(cfg)
    soup = cfg.initial_state.generators[0]
    n = soup.n_particles
    assert (np.abs(w.positions[:n]) <= soup.half_size).all()
    ke = 0.5 * w.masses[:n] * np.sum(w.velocities[:n] ** 2, axis=1)
    from sim.scenarios import mean_ke_for_temperature
    expected = mean_ke_for_temperature(cfg, soup.temperature)
    assert 0.8 * expected < ke.mean() < 1.2 * expected


def test_reflective_boundary_contains_particles():
    cfg = _cfg('primordial_soup')
    w = World(cfg)
    L = cfg.boundary.half_size
    w.velocities[:w.n] *= 50.0          # hot enough to hit the walls quickly
    for _ in range(100):
        w.step(cfg.simulation.time_step)
    assert (np.abs(w.positions[:w.n]) <= L).all()


def test_boundary_off_by_default(cfg):
    from sim.elements import ELEMENTS
    w = World(cfg)
    w.add_particle(ELEMENTS['He'], np.array([0.0, 0, 0]), np.array([1e4, 0, 0]))
    w.step(0.01)
    assert w.positions[0, 0] > 50.0       # nothing stopped it


def test_snapshot_of_preset_reloads_without_reseeding(tmp_path):
    cfg = _cfg('protoplanetary_disk')
    w = World(cfg)
    for _ in range(5):
        w.step(cfg.simulation.time_step)
    w.save(tmp_path / 'disk.npz')
    loaded = World.load(tmp_path / 'disk.npz')
    assert loaded.n == w.n
    np.testing.assert_array_equal(loaded.positions[:w.n], w.positions[:w.n])


# ---------------------------------------------------------------------------
# Slow: emergent outcomes (run with `pytest -m slow`)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_protoplanetary_disk_forms_planet_within_30s():
    cfg = _cfg('protoplanetary_disk')
    planet_t, star_t = cfg.renderer.planet_mass_threshold, cfg.renderer.star_mass_threshold
    w = World(cfg)
    dt = cfg.simulation.time_step
    while w.time < 30.0:
        w.step(dt)
        r = _mass_ratios(w)
        if ((r >= planet_t) & (r < star_t)).any():
            return
    pytest.fail(f'no planet by t={w.time:.1f}; largest non-star body ratio '
                f'{np.sort(_mass_ratios(w))[-2]:.1f} (planet needs {planet_t})')


@pytest.mark.slow
def test_primordial_soup_builds_polymers_within_60s():
    """Non-trivial polymer activity: a bonded chain of >= 6 atoms appears."""
    cfg = _cfg('primordial_soup')
    w = World(cfg)
    dt = cfg.simulation.time_step
    biggest = 0
    step = 0
    while w.time < 60.0:
        w.step(dt)
        step += 1
        if step % 50 == 0:
            biggest = max([biggest] + [p.size for p in identify_polymers(w)])
            if biggest >= 6:
                return
    pytest.fail(f'largest polymer by t={w.time:.1f} had {biggest} atoms (need 6)')


# ---------------------------------------------------------------------------
# Generators not used by a shipped preset, and the absent-block case
# ---------------------------------------------------------------------------

def test_particles_generator_places_explicit_atoms(cfg):
    cfg.initial_state = _to_ns({'seed': 1, 'generators': [{'type': 'particles', 'particles': [
        {'element': 'C', 'pos': [1.0, 2.0, 3.0], 'vel': [0.5, 0.0, -0.5]},
        {'element': 'O', 'pos': [10.0, 0.0, 0.0]},
    ]}]})
    w = World(cfg)
    assert w.n == 2 and [w.symbol_of(i) for i in range(2)] == ['C', 'O']
    np.testing.assert_array_equal(w.positions[0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(w.velocities[0], [0.5, 0.0, -0.5])
    np.testing.assert_array_equal(w.velocities[1], [0.0, 0.0, 0.0])
    assert w.total_injected == 0 and (w.parent_ids[:2] == -1).all()


def test_no_initial_state_means_empty_world(cfg):
    assert not hasattr(cfg, 'initial_state')
    assert World(cfg).n == 0


def test_unknown_generator_type_raises(cfg):
    cfg.initial_state = _to_ns({'seed': 1, 'generators': [{'type': 'nebula'}]})
    with pytest.raises(ValueError, match="unknown generator type 'nebula'"):
        World(cfg)
