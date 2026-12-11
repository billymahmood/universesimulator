"""Tests for sim/persistence.py — save/load round-trips bit-exactly (#8)."""

from __future__ import annotations
import json
from types import SimpleNamespace
import numpy as np
import pytest
from sim import persistence
from sim.world import World

DT = 0.01


def _busy_cfg(cfg):
    """Dense, hot config so injection, bonds, fusion, accretion, outgassing
    and photons all fire within a few hundred steps."""
    cfg.simulation.injection_rate = 300
    cfg.simulation.injection_radius_initial = 600.0
    cfg.simulation.max_particles = 120
    cfg.injection.elements = SimpleNamespace(H=60.0, He=10.0, C=10.0, O=10.0, Fe=10.0)
    cfg.outgassing.rate_per_step = 5.0
    cfg.outgassing.temperature_threshold_K = 1.0
    cfg.photons.speed_of_light_sim = 300.0
    cfg.photons.emission_rate_scale = 1e12
    cfg.renderer = SimpleNamespace(
        planet_mass_threshold=2.0, star_mass_threshold=20.0,
        hot_temperature_threshold=5e5, reference_temperature_K=20000.0,
    )
    return cfg


def _state(w):
    n = w.n
    out = {name: getattr(w, name)[:n].copy() for name in persistence._PARTICLE_ARRAYS}
    out['bonds'] = [(b.i, b.j, b.length_eq, b.D_e, b.a, b.order) for b in w.bonds]
    out['scalars'] = (n, w.time, w._inject_acc, w._next_uid,
                      {k: v for k, v in vars(w).items() if k.startswith('total_')})
    out['lineage'] = dict(w._lineage)
    if w.photons is not None:
        for name in persistence._PHOTON_ARRAYS:
            out[f'photon_{name}'] = getattr(w.photons, name).copy()
        out['photon_slot'] = w.photons._next_slot
    return out


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            assert a[k] == b[k], k


def _busy_world(cfg):
    w = World(_busy_cfg(cfg))
    w.injector._rng = np.random.default_rng(1)     # reproducible test scenario
    return w


def _run(w, steps):
    for _ in range(steps):
        w.step(DT)


@pytest.mark.parametrize('pre_steps', [0, 100])
def test_reload_continues_identically(cfg, tmp_path, pre_steps):
    w = _busy_world(cfg)
    _run(w, pre_steps)
    path = tmp_path / 'snaps' / 'world.npz'       # parent dir is created
    w.save(path)
    assert path.exists() and path.with_suffix('.json').exists()

    loaded = World.load(path)
    _assert_same(_state(w), _state(loaded))        # exact round-trip

    _run(w, 100)
    _run(loaded, 100)
    _assert_same(_state(w), _state(loaded))        # and identical afterwards


def test_busy_run_exercises_everything(cfg):
    """Guard: the determinism test above must actually cover the hidden state."""
    w = _busy_world(cfg)
    _run(w, 100)                                   # the save point above
    assert w.n > 0 and w.bonds and not np.isnan(w.pos).any()
    assert w.photons.alive.any()
    assert w.total_fusions and w.total_accretions and w.total_births
    assert w.total_outgassing and w.total_photons_emitted
    assert w._lineage and w.injector._seeds is not None


def test_round_trip_without_photons(cfg, tmp_path):
    cfg.simulation.injection_rate = 2000
    w = World(cfg)
    assert w.photons is None
    _run(w, 50)
    w.save(tmp_path / 'w.npz')
    loaded = World.load(tmp_path / 'w.npz')
    _run(w, 50)
    _run(loaded, 50)
    _assert_same(_state(w), _state(loaded))


def test_capacity_grows_on_load(cfg, tmp_path, monkeypatch):
    w = World(cfg)
    _run(w, 300)
    assert w.n > 4
    w.save(tmp_path / 'w.npz')
    monkeypatch.setattr('sim.world._INIT_CAP', 4)
    loaded = World.load(tmp_path / 'w.npz')
    assert loaded._cap >= loaded.n == w.n
    _assert_same(_state(w), _state(loaded))


def test_schema_mismatch_raises(cfg, tmp_path):
    w = World(cfg)
    path = tmp_path / 'w.npz'
    w.save(path)
    meta_path = path.with_suffix('.json')
    meta = json.loads(meta_path.read_text())
    meta['schema_version'] = 99
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r'snapshot schema v99, this build expects v2'):
        World.load(path)


def test_v1_snapshot_migrates_to_ground_state_electrons(cfg, tmp_path):
    """Pre-#13 snapshots have no electron arrays: atoms load neutral, or one
    electron short where the old ionised flag was set."""
    w = World(cfg)
    _run(w, 30)
    assert w.n >= 2
    path = tmp_path / 'w.npz'
    w.save(path)
    meta_path = path.with_suffix('.json')
    meta = json.loads(meta_path.read_text())
    meta['schema_version'] = 1
    meta_path.write_text(json.dumps(meta))
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files if k not in ('bound_electrons', 'excitation')}
    arrays['ionized'] = arrays['ionized'].copy()
    arrays['ionized'][0] = True
    with open(path, 'wb') as f:
        np.savez(f, **arrays)
    loaded = World.load(path)
    from sim.elements import ELEMENTS_LIST
    z0 = ELEMENTS_LIST[loaded.elem_ids[0]].Z
    assert loaded.bound_electrons[0] == z0 - 1
    for k in range(1, loaded.n):
        assert loaded.bound_electrons[k] == ELEMENTS_LIST[loaded.elem_ids[k]].Z
    assert (loaded.excitation[:loaded.n] == 0).all()
