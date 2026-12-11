"""
World — holds all simulation state and drives the step loop.

Data layout
-----------
All per-particle data lives in pre-allocated numpy arrays indexed 0..n-1.
Particle removal (fusion / accretion) uses swap-with-last so the arrays
stay contiguous and no shifting is needed.  Bond indices are patched after
every swap.

Step order
----------
  1. Inject new particles
  2. Velocity-Verlet first half  (position update)
  3. Recompute forces: gravity + bond + thermal pressure
  4. Velocity-Verlet second half (velocity update)
  5. Clamp velocity
  6. Chemistry  (bond break/form, nuclear fusion + radiation kick)
  7. Accretion  (gravitationally bound inert pairs merge)
  8. Advance time

Chemistry fires before accretion so light fusable elements (H, He) fuse
rather than accrete into rocky bodies.
"""

from __future__ import annotations
import numpy as np

from sim import physics, chemistry, accretion, reactions, outgassing, photons, scenarios
from sim.timetiers import TierController
from sim.elements import (
    ELEMENTS_LIST, SYMBOL_TO_ID, Element, IONIZATION_ENERGIES_EV,
)
from sim.injector import Injector
from sim.particle import Bond
from sim.thermal import add_thermal_pressure
from sim.vdw import add_vdw_forces

_INIT_CAP = 8_192   # initial allocation; doubles when full


class World:
    def __init__(self, cfg, apply_initial_state: bool = True):
        self.cfg = cfg
        cap = _INIT_CAP

        # Per-particle state  (allocated, only [:n] is valid)
        self.positions   = np.zeros((cap, 3), dtype=np.float64)
        self.velocities  = np.zeros((cap, 3), dtype=np.float64)
        self.forces_cur  = np.zeros((cap, 3), dtype=np.float64)
        self.forces_prev = np.zeros((cap, 3), dtype=np.float64)
        self.masses      = np.zeros(cap,       dtype=np.float64)
        self.elem_ids    = np.zeros(cap,       dtype=np.int32)   # index into ELEMENTS_LIST
        self.bond_counts = np.zeros(cap,       dtype=np.int32)
        self.ionized     = np.zeros(cap,       dtype=bool)       # plasma flag
        # Per-particle composition history: how much mass of each element
        # this body has accreted. For a freshly injected atom this is just
        # its own element. For an accreted body it grows as it absorbs more
        # material; for a fusion product it resets to the product nucleus.
        # Drives Phase-3 planetary differentiation rendering.
        self.composition = np.zeros((cap, len(ELEMENTS_LIST)), dtype=np.float64)
        # Lineage (#23). Slot indices are recycled by swap-with-last, so
        # ancestry is keyed on a stable per-particle uid instead:
        #   uids[i]       unique id of the particle in slot i (never reused)
        #   parent_ids[i] uid of its parent, or -1 (primordial / injected)
        #   second_parent_ids[i] uid of the other reactant for two-body
        #                 births (fusion / accretion), else -1
        # _lineage maps uid -> (parent uid, second parent uid) for every
        # particle born with a parent, and outlives the particles so chains
        # can be walked through ancestors that have since been removed.
        self.uids              = np.zeros(cap, dtype=np.int64)
        self.parent_ids        = np.full(cap, -1, dtype=np.int64)
        self.second_parent_ids = np.full(cap, -1, dtype=np.int64)
        self._next_uid: int = 0
        self._lineage: dict[int, tuple[int, int]] = {}

        self._cap = cap
        self.n: int = 0
        self.time: float = 0.0
        self.bonds: list[Bond] = []

        # Counters for HUD
        self.total_injected:        int = 0
        self.total_fusions:         int = 0
        self.total_bonds_formed:    int = 0
        self.total_accretions:      int = 0
        self.total_reactions:       int = 0     # Phase-4 chemical bond swaps
        self.total_outgassing:      int = 0     # atoms released from hot bodies
        self.total_photons_emitted: int = 0     # thermal photons spawned
        self.total_photons_absorbed: int = 0    # photons captured by matter
        self.total_births:          int = 0     # particles born with a parent (fusion / accretion / outgassing)
        self.total_velocity_clamps: int = 0    # diagnostics: each clamp breaks momentum conservation

        # Deferred injection accumulator (fractional particles)
        self._inject_acc: float = 0.0

        self.injector = Injector(cfg)
        self.tiers = TierController(cfg)    # fine / coarse time tiers (#10)

        # Photon population — explicit radiation transport.  Disabled when
        # cfg.photons is absent; otherwise pre-allocate the photon buffer.
        photon_cfg = getattr(cfg, 'photons', None)
        if photon_cfg is not None and float(getattr(photon_cfg, 'speed_of_light_sim', 0.0)) > 0:
            thermal_cfg = getattr(cfg, 'thermal', None)
            self.photons: photons.PhotonState | None = photons.PhotonState(
                capacity=int(getattr(photon_cfg, 'capacity', 5000)),
                energy_per_ev=float(getattr(thermal_cfg, 'ionization_energy_scale', 1.0) or 1.0),
            )
        else:
            self.photons = None

        # Optional scenario seeding (presets). Skipped when restoring a
        # snapshot, which overwrites the particle state anyway.
        if apply_initial_state:
            scenarios.apply(self, cfg)

    # ------------------------------------------------------------------
    # Array growth
    # ------------------------------------------------------------------

    def _grow(self) -> None:
        new_cap = self._cap * 2

        def _ext2(arr: np.ndarray) -> np.ndarray:
            z = np.zeros((new_cap, 3), dtype=arr.dtype)
            z[:self._cap] = arr
            return z

        def _ext1(arr: np.ndarray) -> np.ndarray:
            z = np.zeros(new_cap, dtype=arr.dtype)
            z[:self._cap] = arr
            return z

        def _extN(arr: np.ndarray) -> np.ndarray:
            z = np.zeros((new_cap, arr.shape[1]), dtype=arr.dtype)
            z[:self._cap] = arr
            return z

        self.positions   = _ext2(self.positions)
        self.velocities  = _ext2(self.velocities)
        self.forces_cur  = _ext2(self.forces_cur)
        self.forces_prev = _ext2(self.forces_prev)
        self.masses      = _ext1(self.masses)
        self.elem_ids    = _ext1(self.elem_ids)
        self.bond_counts = _ext1(self.bond_counts)
        self.ionized     = _ext1(self.ionized)
        self.composition = _extN(self.composition)
        self.uids        = _ext1(self.uids)
        self.parent_ids  = _ext1(self.parent_ids)
        self.second_parent_ids = _ext1(self.second_parent_ids)
        self._cap = new_cap

    # ------------------------------------------------------------------
    # Particle management
    # ------------------------------------------------------------------

    def add_particle(self, element: Element, pos: np.ndarray, vel: np.ndarray,
                     parent_id: int = -1, second_parent_id: int = -1) -> int:
        """Add a particle. `parent_id` / `second_parent_id` are parent uids
        (-1 = none); a second parent is only recorded alongside a first."""
        if self.n >= self._cap:
            self._grow()
        i = self.n
        self.positions[i]   = pos
        self.velocities[i]  = vel
        self.forces_cur[i]  = 0.0
        self.forces_prev[i] = 0.0
        self.masses[i]      = element.mass
        self.elem_ids[i]    = SYMBOL_TO_ID[element.symbol]
        self.bond_counts[i] = 0
        self.ionized[i]     = False
        # Composition starts as pure of this element
        self.composition[i, :]       = 0.0
        self.composition[i, SYMBOL_TO_ID[element.symbol]] = element.mass
        uid = self._next_uid
        self._next_uid += 1
        parent_id = int(parent_id)
        second_parent_id = int(second_parent_id) if parent_id >= 0 else -1
        self.uids[i]              = uid
        self.parent_ids[i]        = parent_id
        self.second_parent_ids[i] = second_parent_id
        if parent_id >= 0:
            self._lineage[uid] = (parent_id, second_parent_id)
            self.total_births += 1
        self.n += 1
        self.total_injected += 1
        return i

    def remove_particle(self, i: int) -> None:
        """Remove particle i using swap-with-last strategy. O(bonds) cost."""
        surviving = []
        for b in self.bonds:
            if b.i == i or b.j == i:
                other = b.j if b.i == i else b.i
                # Free the matching valence — decrement by the bond's order
                self.bond_counts[other] = max(0, self.bond_counts[other] - b.order)
            else:
                surviving.append(b)
        self.bonds = surviving

        last = self.n - 1
        if i != last:
            self.positions[i]   = self.positions[last]
            self.velocities[i]  = self.velocities[last]
            self.forces_cur[i]  = self.forces_cur[last]
            self.forces_prev[i] = self.forces_prev[last]
            self.masses[i]      = self.masses[last]
            self.elem_ids[i]    = self.elem_ids[last]
            self.bond_counts[i] = self.bond_counts[last]
            self.ionized[i]     = self.ionized[last]
            self.composition[i] = self.composition[last]
            self.uids[i]        = self.uids[last]
            self.parent_ids[i]  = self.parent_ids[last]
            self.second_parent_ids[i] = self.second_parent_ids[last]
            for b in self.bonds:
                if b.i == last: b.i = i
                if b.j == last: b.j = i

        self.n -= 1

    # ------------------------------------------------------------------
    # Persistence (see sim/persistence.py)
    # ------------------------------------------------------------------

    def save(self, path) -> None:
        from sim import persistence
        persistence.save(self, path)

    @classmethod
    def load(cls, path) -> 'World':
        from sim import persistence
        return persistence.load(path)

    # ------------------------------------------------------------------
    # Lineage helpers (all return uids, since ancestors may no longer exist)
    # ------------------------------------------------------------------

    def lineage_chain(self, i: int) -> list[int]:
        """Uids from particle i back to its primordial ancestor, self first.
        Follows the primary parent only; second parents are side branches."""
        uid = int(self.uids[i])
        chain = [uid]
        while uid in self._lineage:
            uid = self._lineage[uid][0]
            chain.append(uid)
        return chain

    def ancestry_depth(self, i: int) -> int:
        return len(self.lineage_chain(i)) - 1

    def descendants(self, i: int) -> set[int]:
        """Uids of all living particles descended from particle i, through
        either parent."""
        target = int(self.uids[i])
        out: set[int] = set()
        for k in np.flatnonzero(self.parent_ids[:self.n] >= 0):
            stack = [int(self.parent_ids[k]), int(self.second_parent_ids[k])]
            seen: set[int] = set()
            while stack:
                uid = stack.pop()
                if uid < 0 or uid in seen:
                    continue
                if uid == target:
                    out.add(int(self.uids[k]))
                    break
                seen.add(uid)
                stack.extend(self._lineage.get(uid, ()))
        return out

    # ------------------------------------------------------------------
    # Element helpers
    # ------------------------------------------------------------------

    def element_of(self, i: int) -> Element:
        return ELEMENTS_LIST[self.elem_ids[i]]

    def symbol_of(self, i: int) -> str:
        return ELEMENTS_LIST[self.elem_ids[i]].symbol

    # ------------------------------------------------------------------
    # Active-slice views (read-only numpy slices for physics code)
    # ------------------------------------------------------------------

    @property
    def pos(self) -> np.ndarray:
        return self.positions[:self.n]

    @property
    def vel(self) -> np.ndarray:
        return self.velocities[:self.n]

    @property
    def frc(self) -> np.ndarray:
        return self.forces_cur[:self.n]

    @property
    def mass(self) -> np.ndarray:
        return self.masses[:self.n]

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def _recompute_forces(self, coarse: bool = False) -> None:
        """Forces at the current positions. Coarse tier: gravity + bonds only."""
        f = self.forces_cur[:self.n]
        f[:] = 0.0
        if self.n == 0:
            return
        physics.add_gravity(self, f)
        physics.add_bond_forces(self, f)
        if not coarse:
            add_thermal_pressure(self, f)
            add_vdw_forces(self, f)

    def step(self, dt: float) -> None:
        # 0. Time tier: coarse steps are longer and skip short-range work
        base_dt = dt
        coarse, dt = self.tiers.before_step(self, dt)

        # 1. Inject
        self.injector.inject(self, dt)

        if self.n == 0:
            self.time += dt
            self.tiers.after_step(self, base_dt)
            return

        n      = self.n
        pos    = self.positions[:n]
        vel    = self.velocities[:n]
        f_cur  = self.forces_cur[:n]
        f_prev = self.forces_prev[:n]
        m      = self.masses[:n]

        # 2. Velocity-Verlet first half: x(t+dt) = x(t) + v·dt + ½a·dt²
        pos += vel * dt + 0.5 * (f_cur / m[:, np.newaxis]) * dt * dt

        # 3. Recompute forces
        f_prev[:] = f_cur
        self._recompute_forces(coarse)

        # 4. Velocity-Verlet second half: v(t+dt) = v(t) + ½(a_old+a_new)·dt
        vel += 0.5 * ((f_prev + f_cur) / m[:, np.newaxis]) * dt

        # 5. Soft velocity saturation
        # Replaces the previous hard cap. New rule (continuous, C¹ smooth):
        #
        #     |v_new| = v_max · tanh(|v| / v_max)
        #
        # which is identity for |v|=0, ~0.76·v_max at |v|=v_max, asymptotes
        # to v_max for |v|→∞.  Direction is preserved, so any "clamp" still
        # affects only magnitude (momentum is no longer conserved exactly
        # for fast particles — same theoretical issue as the hard cap, but
        # the discontinuity in dynamics is gone). The counter below tracks
        # particles whose unfiltered speed exceeded v_max — i.e. those that
        # would have been hard-clamped under the old rule — so HUD diagnostic
        # continuity is preserved.
        v_max  = float(self.cfg.physics.max_velocity)
        speeds = np.linalg.norm(vel, axis=1)
        would_clamp = speeds > v_max
        if np.any(would_clamp):
            self.total_velocity_clamps += int(np.count_nonzero(would_clamp))
        # ratio = |v_new| / |v| ; guard the |v|→0 limit explicitly
        ratio = np.where(speeds > 1e-12,
                         v_max * np.tanh(speeds / v_max) / np.where(speeds > 1e-12, speeds, 1.0),
                         1.0)
        vel *= ratio[:, np.newaxis]

        # 5b. Optional reflective box (cfg.boundary, off by default)
        self._apply_boundary()

        # 6. Ionisation flag update (must precede chemistry so ionised
        #    atoms drop their bonds this step)
        self._update_ionization()

        # 7. Chemistry: bonds + fusion + radiation kicks
        if not coarse:
            chemistry.update(self)

        # 8. Reactions: electronegativity-driven bond swaps (exothermic)
        if not coarse:
            reactions.update(self)

        # 9. Accretion: heavy inert particles merge into bodies
        accretion.update(self)

        # 10. Outgassing: hot bodies release light elements (H, He) back as gas
        if not coarse:
            outgassing.update(self)

        # 11. Explicit photon transport — thermal emission, propagation,
        #     absorption with real radiation pressure.  No-op if photons
        #     are disabled in cfg (no PhotonState created).
        if self.photons is not None:
            photons.update(self, dt)

        self.time += dt
        self.tiers.after_step(self, base_dt)

    # ------------------------------------------------------------------
    # Reflective box — the only containment in the physics, and optional.
    # ------------------------------------------------------------------
    #   boundary:
    #     enabled: true
    #     half_size: 400.0     # walls at ±half_size on every axis
    # A particle past a wall is mirrored back inside and that velocity
    # component flips sign (elastic, energy-conserving).

    def _apply_boundary(self) -> None:
        cfg = getattr(self.cfg, 'boundary', None)
        if cfg is None or not bool(getattr(cfg, 'enabled', False)):
            return
        L = float(cfg.half_size)
        pos = self.positions[:self.n]
        vel = self.velocities[:self.n]
        for lim in (L, -L):
            out = pos > L if lim > 0 else pos < -L
            if out.any():
                pos[out] = 2.0 * lim - pos[out]
                vel[out] = -vel[out]
        np.clip(pos, -L, L, out=pos)    # a particle more than 2L out lands on the wall

    # ------------------------------------------------------------------
    # Ionisation — per-element thresholds from real first-IE data
    # ------------------------------------------------------------------
    # A particle is flagged ionised when its kinetic energy exceeds its
    # element's measured first ionization energy (NIST), scaled by a single
    # unit-conversion factor (eV → sim KE) set in settings.yaml. Recombination
    # uses hysteresis: an ionised atom stays ionised until its KE drops below
    # recombination_fraction × its ionization threshold.
    #
    # Why this is real physics:
    #   - The relative difficulty of ionising different elements is determined
    #     entirely by their measured first-IE values (NIST). Hydrogen ionises
    #     at 13.598 eV, helium at 24.587 eV — He is genuinely ~1.8× harder.
    #   - Only one calibration constant remains (the eV→sim-KE conversion),
    #     and it exists only because the simulation runs in a custom time
    #     scaling. With consistent SI units it would vanish.
    # ------------------------------------------------------------------

    def _update_ionization(self) -> None:
        cfg = getattr(self.cfg, 'thermal', None)
        if cfg is None:
            return
        scale    = float(getattr(cfg, 'ionization_energy_scale', 0.0))
        recomb_f = float(getattr(cfg, 'recombination_fraction',  0.0))
        if scale <= 0.0:
            return

        n = self.n
        if n == 0:
            return

        ke = 0.5 * self.masses[:n] * np.sum(self.velocities[:n] ** 2, axis=1)

        # Per-particle ionization thresholds from real measured IE data
        ion_e_ev      = IONIZATION_ENERGIES_EV[self.elem_ids[:n]]
        ion_thresh    = ion_e_ev * scale
        recomb_thresh = ion_thresh * recomb_f

        currently = self.ionized[:n]
        becoming  = ke > ion_thresh
        staying   = currently & (ke > recomb_thresh)
        self.ionized[:n] = becoming | staying
