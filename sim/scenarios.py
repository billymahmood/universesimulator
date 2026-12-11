"""
Procedural initial states for scenario presets (#9).

A settings file may carry an optional ``initial_state`` block:

    initial_state:
      seed: 12345
      generators:
        - type: star_disk    # central star + thin Keplerian disk
        - type: soup_box     # uniform box of atoms at a temperature
        - type: particles    # explicit list of {element, pos, vel}

World calls ``apply(world, cfg)`` at the end of ``__init__``. All particles
created here are primordial (parent_id -1) and are not counted as injected.
Every generator draws from one ``np.random.default_rng(seed)``, so the same
seed always produces the same arrays.

Temperature convention: the same KE → temperature mapping the renderer,
outgassing and photon emission use,

    T_K = (KE / hot_temperature_threshold) · reference_temperature_K

so a box "at T" has mean per-particle KE = (T / T_ref) · hot_T_sim.
"""

from __future__ import annotations
import numpy as np

from sim.elements import ELEMENTS, SYMBOL_TO_ID


def _ns_dict(obj) -> dict:
    return dict(vars(obj)) if hasattr(obj, '__dict__') else dict(obj)


def _composition(gen) -> tuple[list[str], np.ndarray]:
    raw = _ns_dict(gen.composition)
    symbols = [s for s in raw if s in ELEMENTS]
    unknown = set(raw) - set(symbols)
    if unknown:
        raise ValueError(f'initial_state: unknown elements {sorted(unknown)}')
    weights = np.array([float(raw[s]) for s in symbols], dtype=np.float64)
    return symbols, weights / weights.sum()


def _thresholds(cfg) -> tuple[float, float]:
    rend = getattr(cfg, 'renderer', None)
    return (float(getattr(rend, 'planet_mass_threshold', 20.0)),
            float(getattr(rend, 'star_mass_threshold', 200.0)))


def mean_ke_for_temperature(cfg, temperature_K: float) -> float:
    rend = getattr(cfg, 'renderer', None)
    hot_T_sim = float(getattr(rend, 'hot_temperature_threshold', 5e5))
    ref_T_K   = float(getattr(rend, 'reference_temperature_K', 20000.0))
    return (float(temperature_K) / ref_T_K) * hot_T_sim


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def _star_disk(world, cfg, gen, rng) -> None:
    """A single heavy star at the origin plus a thin disk on circular orbits.

    The star's mass is ``central_mass``; it must give a mass ratio of at
    least ``star_mass_threshold`` (the same rule the viewer uses to draw a
    star), otherwise this raises.
    """
    star_elem = ELEMENTS[str(getattr(gen, 'central_element', 'H'))]
    _, star_threshold = _thresholds(cfg)
    M = float(gen.central_mass)
    if M / star_elem.mass < star_threshold:
        raise ValueError(
            f'star_disk: central_mass {M} gives mass ratio {M / star_elem.mass:.1f} '
            f'< star_mass_threshold {star_threshold}; it would not be a star'
        )
    star = world.add_particle(star_elem, np.zeros(3), np.zeros(3))
    world.masses[star] = M
    world.composition[star, :] = 0.0
    world.composition[star, SYMBOL_TO_ID[star_elem.symbol]] = M

    G = float(cfg.physics.gravity_constant)
    r_in, r_out = float(gen.disk_inner), float(gen.disk_outer)
    thickness = float(getattr(gen, 'thickness', 0.0))
    symbols, weights = _composition(gen)
    n = int(gen.n_particles)

    chosen = rng.choice(len(symbols), size=n, p=weights)
    # Uniform in area: r = sqrt(U(r_in², r_out²))
    r   = np.sqrt(rng.uniform(r_in ** 2, r_out ** 2, size=n))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    z   = rng.normal(0.0, thickness, size=n) if thickness > 0 else np.zeros(n)
    v_circ = np.sqrt(G * M / r)
    # Small vertical jitter: 1% of the orbital speed.
    vz = rng.normal(0.0, 0.01, size=n) * v_circ

    for k in range(n):
        c, s = np.cos(phi[k]), np.sin(phi[k])
        pos = np.array([r[k] * c, r[k] * s, z[k]])
        vel = np.array([-v_circ[k] * s, v_circ[k] * c, vz[k]])   # prograde, in-plane
        world.add_particle(ELEMENTS[symbols[chosen[k]]], pos, vel)


def _soup_box(world, cfg, gen, rng) -> None:
    """Atoms uniformly filling a cube, with Maxwell-Boltzmann velocities at
    ``temperature`` (K). ``center`` (default origin) lets a second, hot box
    sit at one side of a cold one as an energy source. ``min_separation``
    (default 0) rejects positions closer than that to an earlier atom, so
    no pair starts deep inside the other's repulsive bond wall."""
    half = float(gen.half_size)
    center = np.array(getattr(gen, 'center', [0.0, 0.0, 0.0]), dtype=np.float64)
    ke_mean = mean_ke_for_temperature(cfg, float(gen.temperature))
    symbols, weights = _composition(gen)
    n = int(gen.n_particles)

    min_sep = float(getattr(gen, 'min_separation', 0.0))
    chosen = rng.choice(len(symbols), size=n, p=weights)
    pos = np.empty((n, 3))
    for k in range(n):
        for _attempt in range(1000):
            p = center + rng.uniform(-half, half, size=3)
            if k == 0 or min_sep <= 0.0 or np.min(np.sum((pos[:k] - p) ** 2, axis=1)) >= min_sep ** 2:
                break
        else:
            raise ValueError(f'soup_box: cannot place {n} atoms {min_sep} apart in a '
                             f'box of half_size {half}; lower n_particles or min_separation')
        pos[k] = p
    for k in range(n):
        elem = ELEMENTS[symbols[chosen[k]]]
        # <½mv²> = ke_mean with 3 Gaussian components → σ² = 2·ke_mean / (3m)
        sigma = np.sqrt(2.0 * ke_mean / (3.0 * elem.mass))
        world.add_particle(elem, pos[k], rng.normal(0.0, sigma, size=3))


def _particles(world, cfg, gen, rng) -> None:
    for p in gen.particles:
        p = _ns_dict(p)
        world.add_particle(
            ELEMENTS[str(p['element'])],
            np.array(p.get('pos', [0.0, 0.0, 0.0]), dtype=np.float64),
            np.array(p.get('vel', [0.0, 0.0, 0.0]), dtype=np.float64),
        )


GENERATORS = {
    'star_disk': _star_disk,
    'soup_box':  _soup_box,
    'particles': _particles,
}


def apply(world, cfg) -> None:
    """Populate ``world`` from ``cfg.initial_state``; no-op if absent."""
    init = getattr(cfg, 'initial_state', None)
    if init is None:
        return
    rng = np.random.default_rng(int(getattr(init, 'seed', 0)))
    injected_before = world.total_injected
    for gen in getattr(init, 'generators', None) or []:
        kind = str(gen.type)
        if kind not in GENERATORS:
            raise ValueError(f'initial_state: unknown generator type {kind!r} '
                             f'(expected one of {sorted(GENERATORS)})')
        GENERATORS[kind](world, cfg, gen, rng)
    # Seeded particles are primordial, not injected.
    world.total_injected = injected_before
