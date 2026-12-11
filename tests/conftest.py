"""Shared test fixtures."""

from __future__ import annotations
import pytest
from types import SimpleNamespace


def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: long emergent-behaviour runs; skipped unless -m slow')


def pytest_collection_modifyitems(config, items):
    if 'slow' in (config.getoption('-m') or ''):
        return
    skip = pytest.mark.skip(reason='slow test; run with `pytest -m slow`')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def cfg():
    """Minimal simulation config covering all modules."""
    return _to_ns({
        'simulation': {
            'injection_rate': 10,
            'injection_radius_initial': 500.0,
            'injection_radius_expansion': 0.0,
            'injection_velocity_max': 5.0,
            'time_step': 0.01,
            'steps_per_frame': 1,
            'max_particles': 200,
        },
        'physics': {
            'gravity_constant': 100.0,
            'softening_length': 1.0,
            'max_velocity': 1e6,
        },
        'thermal': {
            'pressure_constant': 0.4,
            'pressure_cutoff': 200.0,
            'vdw_strength': 25.0,        # legacy fallback for tests
            'vdw_dispersion_scale': 0.0,  # new London scale (off in tests by default)
            'vdw_cutoff':   300.0,
            # Scale chosen so H ionises at KE = 13.598 × 7355 ≈ 100k sim units,
            # matching the pre-physicalisation test calibration. He's threshold
            # is now 24.587 × 7355 ≈ 181k, automatically — real NIST physics.
            'ionization_energy_scale': 7355.0,
            'recombination_fraction':  0.1,
            'plasma_repulsion_factor': 2.0,
        },
        'chemistry': {
            'bond_formation_factor': 1.4,
            'bond_velocity_threshold': 1000.0,
            'bond_spring_constant': 0.8,
            'bond_energy_scale': 0.184,   # sim energy per kJ/mol (H-H ≈ 80 sim energy)
            'bond_break_factor': 2.8,
            'catalysis_factor':  1.0,   # OFF by default in tests
            'catalysis_radius':  0.0,
            # Tiny Coulomb scale → barriers are trivially small → fusion easy
            # to trigger in tests. Production scale is 9600 (≈ MeV regime).
            'coulomb_barrier_scale': 1.0,
            'fusion_enabled': True,
            'q_value_scale': 1.0,
            'gamow_sim_to_mev': 0.0,    # Gamow OFF in tests by default
            'gamow_strength':   0.0,
            'radiation_radius': 500.0,
            'radiation_energy_scale': 100.0,
        },
        'accretion': {
            'accretion_radius': 150.0,
        },
        'reactions': {
            'reaction_radius':          150.0,
            'activation_energy_scale':  200.0,
            'heat_release_scale':         0.5,
        },
        'outgassing': {
            'rate_per_step':            0.0,    # OFF by default in tests
            'temperature_threshold_K':  3000.0,
            'light_element_mass_max':   5.0,
        },
        'photons': {
            'speed_of_light_sim':       0.0,    # OFF by default in tests
            'emission_rate_scale':      0.5,
            'absorption_cross_section': 8.0,
            'energy_per_photon':        100.0,
            'cull_distance':            50000.0,
            'capacity':                 200,
        },
        'cosmology': {
            'hubble_initial': 0.01,
            'n_density_seeds': 3,
            'perturbation_amplitude': 2.0,
            'perturbation_scale': 0.2,
        },
        'injection': {
            'elements': {'H': 90.0, 'He': 10.0},
        },
    })
