"""
Electrons as quantised per-atom states (#13, phase A).

Design: docs/design/13-explicit-electrons.md (option B, approved 2026-12-11).

Bound electrons are not integrated particles. Each atom carries

    bound_electrons   how many electrons its nucleus holds (neutral = Z)
    excitation        how far its outer electron sits above the ground
                      level (hydrogen only in phase A: n = 1 + excitation)

and everything else is derived: charge = Z − bound_electrons, and
``world.ionized`` = charge > 0. This is the Born–Oppenheimer separation
taken to its limit — electrons settle into quantised levels instantly
relative to nuclear motion — so an atom is stable because it is quantised,
not because an orbit is propped up.

Freed electrons join a quasi-neutral background gas (decision D2). The
electron density an ion sees is the summed charge of the *other* ions within
``density_radius``: an isolated ion's own electron has escaped, so a lone
ion in vacuum stays ionised while a dense plasma recombines.

Processes (all gated by measured energies; each sim photon here carries a
real energy E = hc/λ):

  collisional ionisation   a close pair whose centre-of-mass kinetic energy
                           exceeds the next ionisation energy of either atom
                           ionises the easier one; that energy is taken out
                           of the pair's relative motion.
  collisional excitation   a neutral H in a close pair with enough energy is
                           lifted one level (n → n+1).
  radiative relaxation     an excited H decays with the NIST Einstein A rate,
                           emitting a line photon (Lyman-α 121.6 nm,
                           Balmer-α 656.5 nm vacuum, …).
  radiative recombination  case-B rate α_B(T)·n_e; emits a photon carrying
                           the ionisation energy.
  three-body recombination α₃(T)·n_e² (Hinnov & Hirschberg 1962); no photon,
                           the ionisation energy returns to local motion.
                           This dominates in dense, cool gas.

``electrons.radiative_rate_scale`` (default 1.0 = real) multiplies the two
radiative rates (decision D4). Real lifetimes are long in sim time:
Lyman-α's 1.6 ns is ~4 × 10⁶ steps.

Units. ``thermal.ionization_energy_scale`` (sim energy per eV) with mass
in amu and length in pm fixes the sim time unit: 1 sim-second =
√(scale · amu · pm² / eV) ≈ 19.5 fs at the default 36 770. Real rates
(s⁻¹) are converted with that, and k_B with the same scale.

Not modelled yet: excitation of anything but H, collisional de-excitation,
the recombination cascade (recombining ions land in the ground level), and
ion–ion Coulomb forces (phase C).

Data
----
IONIZATION_ENERGIES_EV  successive ionisation energies, NIST Atomic Spectra
                        Database (Kramida, Ralchenko, Reader & NIST ASD
                        Team), retrieved 2026-12-11.
H_EINSTEIN_A            level-averaged H I transition probabilities n → n',
                        NIST ASD (Wiese & Fuhr 2009, JPCRD 38, 565).
"""

from __future__ import annotations
import math
import numpy as np

from sim import spectra
from sim.elements import ELEMENTS_LIST

EV_J = 1.602176634e-19
AMU_KG = 1.66053906660e-27
PM_M = 1e-12
K_B_EV = 8.617333262e-5          # Boltzmann constant, eV/K
PM3_TO_CM3 = 1e-30

# Successive ionisation energies (eV), index q = ion charge before removal.
IONIZATION_ENERGIES_EV: dict[int, tuple[float, ...]] = {
     1: (13.5984,),
     2: (24.5874, 54.4178,),
     3: (5.39171, 75.6401, 122.454,),
     4: (9.3227, 18.2111, 153.896, 217.719,),
     5: (8.29802, 25.1548, 37.9306, 259.374, 340.226,),
     6: (11.2603, 24.3831, 47.8878, 64.4935, 392.091, 489.993,),
     7: (14.5341, 29.6013, 47.4453, 77.4735, 97.8901, 552.067, 667.046,),
     8: (13.6181, 35.1211, 54.9355, 77.4135, 113.899, 138.119, 739.327, 871.41,),
     9: (17.4228, 34.9708, 62.708, 87.175, 114.249, 157.163, 185.187, 953.898,
         1103.12,),
    10: (21.5645, 40.963, 63.4233, 97.19, 126.247, 157.934, 207.271, 239.097,
         1195.81, 1362.2,),
    11: (5.13908, 47.2864, 71.62, 98.936, 138.404, 172.23, 208.504, 264.192,
         299.856, 1465.1, 1648.7,),
    12: (7.64624, 15.0353, 80.1436, 109.265, 141.33, 186.76, 225.02, 265.924,
         327.99, 367.489, 1761.8, 1962.66,),
    13: (5.98577, 18.8285, 28.4476, 119.992, 153.825, 190.49, 241.76, 284.64,
         330.21, 398.65, 442.005, 2085.98, 2304.14,),
    14: (8.15168, 16.3458, 33.493, 45.1418, 166.767, 205.279, 246.57, 303.59,
         351.28, 401.38, 476.273, 523.415, 2437.66, 2673.18,),
    15: (10.4867, 19.7695, 30.2026, 51.4439, 65.0251, 220.43, 263.57, 309.6,
         372.31, 424.4, 479.44, 560.62, 611.741, 2816.91, 3069.84,),
    16: (10.36, 23.3379, 34.86, 47.222, 72.5945, 88.0529, 280.954, 328.794,
         379.84, 447.7, 504.55, 564.41, 651.96, 706.994, 3223.78, 3494.19,),
    17: (12.9676, 23.8136, 39.8, 53.24, 67.68, 96.94, 114.201, 348.306,
         400.851, 456.7, 530, 591.58, 656.3, 750.23, 809.198, 3658.34,
         3946.29,),
    18: (15.7596, 27.6297, 40.735, 59.58, 74.84, 91.29, 124.41, 143.457,
         422.6, 479.76, 540.4, 619, 685.5, 755.13, 855.5, 918.375,
         4120.67, 4426.22,),
    19: (4.34066, 31.625, 45.8031, 60.917, 82.66, 99.44, 117.56, 154.87,
         175.817, 503.67, 565.6, 631.1, 714.7, 786.3, 860.92, 967.7,
         1034.54, 4610.81, 4934.05,),
    20: (6.11315, 11.8717, 50.9132, 67.2732, 84.34, 108.78, 127.21, 147.24,
         188.54, 211.275, 591.6, 658.2, 728.6, 817.2, 894, 973.7,
         1086.8, 1157.73, 5128.86, 5469.86,),
    22: (6.82812, 13.5755, 27.4917, 43.2672, 99.299, 119.533, 140.68, 170.5,
         192.1, 215.92, 265.07, 291.5, 787.67, 864, 944.5, 1042.5,
         1130.2, 1220.3, 1346.3, 1425.26, 6249.02, 6625.81,),
    26: (7.90247, 16.1992, 30.651, 54.91, 75, 98.985, 124.967, 151.06,
         233.6, 262.1, 290.9, 330.8, 361, 392.2, 456.2, 489.312,
         1262.7, 1357.8, 1460, 1575.6, 1687, 1798.4, 1950.4, 2045.76,
         8828.19, 9277.69,),
    28: (7.63988, 18.1688, 35.187, 54.92, 76.06, 108, 132, 162,
         193.2, 224.7, 319.5, 351.6, 384.5, 429.3, 462.8, 495.4,
         571.07, 607.02, 1540.1, 1646, 1758, 1880, 2008.1, 2130.5,
         2295.6, 2399.26, 10288.9, 10775.4,),}

H_IONIZATION_EV = IONIZATION_ENERGIES_EV[1][0]      # 13.598 eV (H I)
H_N_MAX = 4                                          # levels tracked in phase A

# NIST level-averaged A(n_upper → n_lower), s⁻¹.
H_EINSTEIN_A: dict[tuple[int, int], float] = {
    (2, 1): 4.6986e8,
    (3, 1): 5.5751e7, (3, 2): 4.4101e7,
    (4, 1): 1.2785e7, (4, 2): 8.4193e6, (4, 3): 8.9860e6,
}

# Case-B radiative recombination of hydrogen (Osterbrock & Ferland 2006,
# Table 2.1): α_B ≈ 2.59e-13 (T / 10⁴ K)^-0.7 cm³ s⁻¹. Hydrogenic ions use
# the standard scaling α(Z, T) = Z · α_H(T / Z²).
ALPHA_B_1E4 = 2.59e-13
# Three-body recombination (Hinnov & Hirschberg 1962, Phys. Rev. 125, 795):
# α₃ = 8.75e-27 · T_e[eV]^-4.5 cm⁶ s⁻¹ for hydrogen, scaled Z³ for ions.
ALPHA_3B = 8.75e-27
_T_FLOOR_EV = 0.05               # keeps T^-4.5 finite for nearly-still gas


def h_level_ev(n: int) -> float:
    """Binding energy of hydrogen level n (eV, positive)."""
    return H_IONIZATION_EV / (n * n)


def h_line_nm(n_upper: int, n_lower: int) -> float:
    """Vacuum wavelength of the H transition n_upper → n_lower."""
    return float(spectra.HC_EV_NM / (h_level_ev(n_lower) - h_level_ev(n_upper)))


def next_ionization_ev(Z: int, bound: int, excitation: int = 0) -> float:
    """Energy to remove one more electron; inf when fully stripped."""
    if bound <= 0:
        return math.inf
    if Z == 1 and bound == 1:
        return h_level_ev(1 + excitation)
    return IONIZATION_ENERGIES_EV[Z][Z - bound]


class _Units:
    def __init__(self, cfg):
        th = getattr(cfg, 'thermal', None)
        self.energy_per_ev = float(getattr(th, 'ionization_energy_scale', 0.0) or 0.0)
        self.enabled = self.energy_per_ev > 0.0
        self.sim_second_s = (math.sqrt(self.energy_per_ev * AMU_KG * PM_M ** 2 / EV_J)
                             if self.enabled else 0.0)
        self.k_b = K_B_EV * self.energy_per_ev          # sim energy per kelvin
        ecfg = getattr(cfg, 'electrons', None)
        self.radiative_rate_scale = float(getattr(ecfg, 'radiative_rate_scale', 1.0))
        self.collision_radius_factor = float(getattr(ecfg, 'collision_radius_factor', 2.0))
        self.density_radius = float(getattr(ecfg, 'density_radius', 300.0))


# ---------------------------------------------------------------------------
# Energy exchange with a pair's relative motion (momentum-conserving)
# ---------------------------------------------------------------------------

def _set_relative_ke(world, i: int, j: int, new_ke: float, rng) -> None:
    m_i, m_j = world.masses[i], world.masses[j]
    v_i, v_j = world.velocities[i].copy(), world.velocities[j].copy()
    v_cm = (m_i * v_i + m_j * v_j) / (m_i + m_j)
    mu = m_i * m_j / (m_i + m_j)
    v_rel = v_i - v_j
    speed = float(np.linalg.norm(v_rel))
    if speed > 1e-12:
        direction = v_rel / speed
    else:
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction)
    new_speed = math.sqrt(max(new_ke, 0.0) * 2.0 / mu)
    v_rel_new = direction * new_speed
    world.velocities[i] = v_cm + v_rel_new * (m_j / (m_i + m_j))
    world.velocities[j] = v_cm - v_rel_new * (m_i / (m_i + m_j))


def _relative_ke(world, i: int, j: int) -> float:
    m_i, m_j = world.masses[i], world.masses[j]
    dv = world.velocities[i] - world.velocities[j]
    return 0.5 * m_i * m_j / (m_i + m_j) * float(np.dot(dv, dv))


# ---------------------------------------------------------------------------
# Per-step update
# ---------------------------------------------------------------------------

def update(world, dt: float) -> None:
    n = world.n
    if n == 0:
        return
    u = _Units(world.cfg)
    if not u.enabled:
        return
    rng = np.random.default_rng(int(world.time * 1e6) + 23)
    _collisions(world, u, rng)
    dt_s = dt * u.sim_second_s
    _relax(world, u, dt_s, rng)
    _recombine(world, u, dt_s, rng)
    z = _z(world)
    world.ionized[:world.n] = world.bound_electrons[:world.n] < z


def _z(world) -> np.ndarray:
    return np.array([ELEMENTS_LIST[e].Z for e in world.elem_ids[:world.n]], dtype=np.int16)


def _collisions(world, u: _Units, rng) -> None:
    n = world.n
    if n < 2:
        return
    pos = world.positions[:n]
    vel = world.velocities[:n]
    m = world.masses[:n]
    rc = np.array([ELEMENTS_LIST[e].covalent_radius for e in world.elem_ids[:n]])
    diff = pos[:, None, :] - pos[None, :, :]
    d_sq = np.einsum('ijk,ijk->ij', diff, diff)
    reach = (u.collision_radius_factor * (rc[:, None] + rc[None, :])) ** 2
    pi, pj = np.where(np.triu(d_sq <= reach, k=1))
    if len(pi) == 0:
        return
    dv = vel[pi] - vel[pj]
    mu = m[pi] * m[pj] / (m[pi] + m[pj])
    rel_ke = 0.5 * mu * np.einsum('ij,ij->i', dv, dv)
    # Cheapest possible event: a first ionisation, the n=1→2 H excitation, or
    # ionising the most excited H. Pairs below it can be skipped.
    cheapest_ev = min(min(IONIZATION_ENERGIES_EV[ELEMENTS_LIST[e].Z][0] for e in set(world.elem_ids[:n].tolist())),
                      h_level_ev(1) - h_level_ev(2),
                      h_level_ev(1 + int(world.excitation[:n].max())))
    hot = rel_ke >= cheapest_ev * u.energy_per_ev * 0.999
    if not hot.any():
        return
    z = _z(world)
    used: set[int] = set()
    for h in np.argsort(-rel_ke):
        if not hot[h]:
            break
        i, j = int(pi[h]), int(pj[h])
        if i in used or j in used:
            continue
        e_rel = _relative_ke(world, i, j)
        # Ionise whichever partner is cheaper to ionise, if affordable.
        costs = [(next_ionization_ev(int(z[k]), int(world.bound_electrons[k]),
                                     int(world.excitation[k])) * u.energy_per_ev, k) for k in (i, j)]
        cost, k = min(costs)
        if cost <= e_rel:
            world.bound_electrons[k] -= 1
            world.excitation[k] = 0
            world.total_ionizations += 1
            _set_relative_ke(world, i, j, e_rel - cost, rng)
            used.update((i, j))
            continue
        # Otherwise lift a neutral H one level, if affordable.
        for k in (i, j):
            if z[k] == 1 and world.bound_electrons[k] == 1 and world.excitation[k] < H_N_MAX - 1:
                n_now = 1 + int(world.excitation[k])
                lift = (h_level_ev(n_now) - h_level_ev(n_now + 1)) * u.energy_per_ev
                if lift <= e_rel:
                    world.excitation[k] += 1
                    world.total_excitations += 1
                    _set_relative_ke(world, i, j, e_rel - lift, rng)
                    used.update((i, j))
                    break


def _emit(world, k: int, wavelength_nm: float, rng) -> None:
    """Emit a real-energy photon from particle k, with recoil."""
    world.total_line_photons += 1
    ph = world.photons
    if ph is None:
        return            # photons disabled: the energy simply leaves as radiation
    d = rng.standard_normal(3)
    d /= np.linalg.norm(d)
    slot = ph.emit_one(world.positions[k], d, emitter_idx=int(k), wavelength_nm=wavelength_nm)
    if slot < 0:
        return
    world.total_photons_emitted += 1
    c = float(getattr(world.cfg.photons, 'speed_of_light_sim', 0.0))
    if c > 0:
        world.velocities[k] -= d * (ph.energies[slot] / (world.masses[k] * c))


def _relax(world, u: _Units, dt_s: float, rng) -> None:
    excited = np.flatnonzero(world.excitation[:world.n] > 0)
    for k in excited:
        n_up = 1 + int(world.excitation[k])
        rates = np.array([H_EINSTEIN_A[(n_up, lo)] for lo in range(1, n_up)])
        total = float(rates.sum()) * u.radiative_rate_scale
        if rng.random() >= -math.expm1(-total * dt_s):
            continue
        n_low = 1 + int(rng.choice(len(rates), p=rates / rates.sum()))
        world.excitation[k] = n_low - 1
        _emit(world, int(k), h_line_nm(n_up, n_low), rng)


def _recombine(world, u: _Units, dt_s: float, rng) -> None:
    n = world.n
    z = _z(world)
    charge = z - world.bound_electrons[:n]
    ions = np.flatnonzero(charge > 0)
    if len(ions) == 0:
        return
    pos = world.positions[:n]
    vel = world.velocities[:n]
    m = world.masses[:n]
    R = u.density_radius
    volume_cm3 = (4.0 / 3.0) * math.pi * R ** 3 * PM3_TO_CM3
    d_sq = np.sum((pos[ions][:, None, :] - pos[None, :, :]) ** 2, axis=2)   # (ions, n)
    near = d_sq <= R * R
    others = near.copy()
    others[np.arange(len(ions)), ions] = False                             # not its own electron
    n_e = (others * charge[None, :]).sum(axis=1) / volume_cm3               # cm⁻³
    # Local thermal temperature: ion KE relative to the mass-weighted mean
    # velocity of its neighbourhood (so bulk flow is not counted as heat).
    w = near * m[None, :]
    v_local = (w @ vel) / w.sum(axis=1)[:, None]
    ke_th = 0.5 * m[ions] * np.sum((vel[ions] - v_local) ** 2, axis=1)
    T_K = np.maximum(ke_th / (1.5 * u.k_b), _T_FLOOR_EV / K_B_EV)
    T_eV = T_K * K_B_EV
    q = charge[ions].astype(np.float64)
    alpha_rad = q * ALPHA_B_1E4 * (T_K / (1e4 * q * q)) ** -0.7 * u.radiative_rate_scale
    alpha_3b = (q ** 3) * ALPHA_3B * T_eV ** -4.5
    rate_rad = alpha_rad * n_e
    # Three-body recombination needs a third body to carry the energy away.
    has_neighbour = others.any(axis=1)
    rate_3b = np.where(has_neighbour, alpha_3b * n_e * n_e, 0.0)
    p = -np.expm1(-(rate_rad + rate_3b) * dt_s)
    for idx, k in enumerate(ions):
        if rng.random() >= p[idx]:
            continue
        k = int(k)
        world.bound_electrons[k] += 1
        world.excitation[k] = 0
        world.total_recombinations += 1
        gain_ev = next_ionization_ev(int(z[k]), int(world.bound_electrons[k]))
        if rng.random() < rate_rad[idx] / (rate_rad[idx] + rate_3b[idx]):
            _emit(world, k, float(spectra.HC_EV_NM / gain_ev), rng)
        else:
            # Third body: the binding energy goes into local motion, shared
            # with the nearest neighbour so momentum is conserved.
            nbrs = np.flatnonzero(others[idx])
            if len(nbrs):
                j = int(nbrs[np.argmin(d_sq[idx, nbrs])])
                _set_relative_ke(world, k, j, _relative_ke(world, k, j) + gain_ev * u.energy_per_ev, rng)
