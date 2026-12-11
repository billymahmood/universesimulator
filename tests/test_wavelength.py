"""Tests for photon wavelengths and spectra (#18)."""

from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pytest

from sim import photons, spectra
from sim.elements import ELEMENTS
from sim.world import World


def _photon_world(cfg, **photon_overrides):
    cfg.renderer = SimpleNamespace(hot_temperature_threshold=500000.0,
                                   reference_temperature_K=20000.0,
                                   planet_mass_threshold=20.0, star_mass_threshold=200.0)
    p = dict(speed_of_light_sim=20000.0, emission_rate_scale=1.0, absorption_cross_section=0.0,
             energy_per_photon=1.0, cull_distance=1e9, capacity=5000)
    p.update(photon_overrides)
    cfg.photons = SimpleNamespace(**p)
    cfg.simulation.injection_rate = 0
    return World(cfg)


# ---------------------------------------------------------------------------
# Planck-Einstein relation and the wavelength field
# ---------------------------------------------------------------------------

def test_planck_einstein_relation():
    assert spectra.energy_ev(656.28) == pytest.approx(1.8892, rel=1e-4)    # Balmer-α
    assert spectra.wavelength_nm(10.2) == pytest.approx(121.55, rel=1e-3)  # Lyman-α


def test_photons_carry_wavelength(cfg):
    w = _photon_world(cfg)
    assert w.photons.wavelengths.shape == (w.photons.cap,)


def test_emit_one_derives_energy_from_wavelength_and_back(cfg):
    w = _photon_world(cfg)
    scale = w.photons.energy_per_ev
    assert scale == cfg.thermal.ionization_energy_scale
    a = w.photons.emit_one(np.zeros(3), np.array([1.0, 0, 0]), wavelength_nm=500.0)
    assert w.photons.energies[a] == pytest.approx(spectra.energy_ev(500.0) * scale)
    b = w.photons.emit_one(np.zeros(3), np.array([1.0, 0, 0]), energy=2.0 * scale)
    assert w.photons.wavelengths[b] == pytest.approx(spectra.HC_EV_NM / 2.0)
    with pytest.raises(ValueError):
        w.photons.emit_one(np.zeros(3), np.array([1.0, 0, 0]))


# ---------------------------------------------------------------------------
# Blackbody sampling obeys Wien's law
# ---------------------------------------------------------------------------

def _mode_nm(samples, lo, hi):
    hist, edges = np.histogram(samples, bins=np.linspace(lo, hi, 121))
    k = int(np.argmax(hist))
    return 0.5 * (edges[k] + edges[k + 1])


@pytest.mark.parametrize('T, expected_peak_nm, lo, hi', [
    (5800.0, 500.0, 100.0, 1500.0),
    (20000.0, 145.0, 30.0, 450.0),
])
def test_blackbody_peak_follows_wien(T, expected_peak_nm, lo, hi):
    rng = np.random.default_rng(0)
    lam = spectra.sample_blackbody_nm(T, rng, size=400_000)
    assert spectra.WIEN_B_NM_K / T == pytest.approx(expected_peak_nm, rel=0.01)
    assert _mode_nm(lam, lo, hi) == pytest.approx(expected_peak_nm, rel=0.06)


def test_sampling_matches_planck_mean():
    # Mean of λ·T under B_λ, integrated numerically from Planck's law.
    x = np.logspace(5, 9, 200_000)
    pdf = spectra._planck_x(x)
    dx = np.diff(x)
    mean_x = (np.sum(0.5 * (pdf[1:] * x[1:] + pdf[:-1] * x[:-1]) * dx)
              / np.sum(0.5 * (pdf[1:] + pdf[:-1]) * dx))
    rng = np.random.default_rng(1)
    lam = spectra.sample_blackbody_nm(6000.0, rng, size=400_000)
    assert lam.mean() * 6000.0 == pytest.approx(mean_x, rel=0.01)


def test_thermal_emission_uses_emitter_temperature(cfg):
    w = _photon_world(cfg, emission_rate_scale=1e6)
    h = ELEMENTS['H']
    # Kinetic temperature T = (KE / 5e5) · 20000 K → pick KE for 5800 K
    ke = 5800.0 / 20000.0 * 500000.0
    speed = np.sqrt(2 * ke / h.mass)
    for k in range(400):
        w.add_particle(h, np.array([k * 1e5, 0, 0]), np.array([0, speed, 0]))
    photons.update(w, dt=0.01)
    lam = w.photons.wavelengths[w.photons.alive]
    assert len(lam) > 300
    # Doppler from the emitters' own motion is ±β ≈ ±5%: the median stays near
    # the Planck median for 5800 K (x_median ≈ 4.11e6 nm·K → ~709 nm).
    x_med = np.interp(0.5, spectra._CDF_TABLE, spectra._X_TABLE)
    assert np.median(lam) == pytest.approx(x_med / 5800.0, rel=0.1)


# ---------------------------------------------------------------------------
# Doppler shift on emission
# ---------------------------------------------------------------------------

def test_receding_emitter_is_redshifted_and_approaching_blueshifted(cfg, monkeypatch):
    w = _photon_world(cfg, emission_rate_scale=1e9)
    c = cfg.photons.speed_of_light_sim
    h = ELEMENTS['H']
    v = 0.2 * c
    w.add_particle(h, np.zeros(3), np.array([v, 0, 0]))
    monkeypatch.setattr(spectra, 'sample_blackbody_nm',
                        lambda T, rng, size=None: np.full(np.shape(T), 500.0))
    photons.update(w, dt=0.01)
    k = int(np.flatnonzero(w.photons.alive)[0])
    d = w.photons.directions[k]
    lam = w.photons.wavelengths[k]
    beta = v * d[0] / c
    assert lam == pytest.approx(500.0 * (1.0 - beta))
    # Seen from +x the emitter approaches; from −x it recedes.
    if d[0] > 0:
        assert lam < 500.0
    else:
        assert lam > 500.0


# ---------------------------------------------------------------------------
# Wavelength → colour
# ---------------------------------------------------------------------------

def test_spectral_colours():
    red, green, blue = spectra.wavelength_rgb([650.0, 530.0, 450.0])
    assert red.argmax() == 0 and green.argmax() == 1 and blue.argmax() == 2
    uv, ir = spectra.wavelength_rgb([121.6, 1500.0])
    assert uv.max() < 1e-3 and ir.max() < 1e-3      # invisible, not false-coloured


def test_snapshot_round_trips_wavelengths(cfg, tmp_path):
    w = _photon_world(cfg)
    w.photons.emit_one(np.zeros(3), np.array([1.0, 0, 0]), wavelength_nm=656.3)
    w.save(tmp_path / 'w.npz')
    loaded = World.load(tmp_path / 'w.npz')
    np.testing.assert_array_equal(loaded.photons.wavelengths, w.photons.wavelengths)


def test_each_emitter_gets_its_own_draw():
    lam = spectra.sample_blackbody_nm(np.full(1000, 5800.0), np.random.default_rng(3))
    assert len(np.unique(lam)) == 1000
