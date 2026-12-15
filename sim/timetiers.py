"""
Time tiers — fast-forward through quiet periods (#10).

The world runs in one of two tiers:

  fine    the normal step: every force and every event module, at dt.
  coarse  a larger step (up to ``coarse_dt_factor`` × dt) that keeps only
          the long-range dynamics: gravity, bond springs, accretion,
          injection, ionisation flags and photon transport. The short-range
          forces (thermal pressure, van der Waals) and the event modules
          (bond making/breaking, fusion, reactions, outgassing) are skipped.

Auto mode drops into coarse after ``quiet_steps`` consecutive quiet fine
steps, and returns to fine the moment the world stops being quiet. A step
is quiet when:

  1. no fusion, bond formation, reaction, accretion, outgassing, collisional
     ionisation / excitation or recombination happened;
  2. the fastest particle is below ``speed_fraction`` × physics.max_velocity;
  3. the coarse step, capped by the standard N-body accuracy criterion
     dt ≤ accel_eta·√(softening / |a|max), is still ≥ ``min_speedup`` × dt;
  4. no bond is stretched past ``bond_stretch_fraction`` of its break length;
  5. no two particles from different molecules are within the event radius
     plus a safety skin. The event radius is the largest range any skipped
     module looks at (pressure and VdW cutoffs, reaction radius, bond
     formation and fusion distances, accretion radius). The skin is the
     furthest two particles can close in one coarse step (2·v·dt + a·dt²).

Rule 5 is what keeps events from being missed: a pair that is outside
radius + skin after a coarse step cannot reach the event radius during the
next one, so the tier is back to fine before any skipped module would have
fired.

Energy: both tiers use velocity-Verlet. On every tier change the forces
are recomputed at the current positions with the new tier's force set, so
the integrator never mixes force laws inside one step.

Manual override (viewer key T) cycles auto → fine → coarse → auto. A forced
tier is not overridden by the activity checks.
"""

from __future__ import annotations
import numpy as np

from sim.elements import ELEMENTS_LIST

MODES = ('auto', 'fine', 'coarse')

# Counters that mark activity. All of them stay frozen in coarse mode except
# accretion, which still runs (and still counts as activity if it fires).
_EVENT_COUNTERS = ('total_fusions', 'total_bonds_formed', 'total_reactions',
                   'total_accretions', 'total_outgassing',
                   'total_ionizations', 'total_recombinations', 'total_excitations',
                   'total_charge_transfers')

_DEFAULTS = dict(
    enabled=False,
    coarse_dt_factor=8.0,
    quiet_steps=5,
    speed_fraction=0.5,
    accel_eta=0.5,
    min_speedup=2.0,
    bond_stretch_fraction=0.8,
)


class TierController:
    def __init__(self, cfg):
        tcfg = getattr(cfg, 'time_tiers', None)
        p = {k: getattr(tcfg, k, v) if tcfg is not None else v for k, v in _DEFAULTS.items()}
        self.enabled = bool(p['enabled'])
        self.coarse_dt_factor = float(p['coarse_dt_factor'])
        self.quiet_steps = int(p['quiet_steps'])
        self.speed_fraction = float(p['speed_fraction'])
        self.accel_eta = float(p['accel_eta'])
        self.min_speedup = float(p['min_speedup'])
        self.bond_stretch_fraction = float(p['bond_stretch_fraction'])

        self.mode = 'auto'          # 'auto' | 'fine' | 'coarse' (manual override)
        self.active = 'fine'        # tier used by the step that just ran
        self.next = 'fine'          # auto decision for the next step
        self.quiet_streak = 0
        self.transitions = 0
        self.coarse_steps = 0
        self._counters: tuple[int, ...] | None = None

    # ------------------------------------------------------------------
    # Public API used by World / Viewer / persistence
    # ------------------------------------------------------------------

    @property
    def label(self) -> str:
        return f'{self.active} ({self.mode})'

    def cycle_mode(self) -> str:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.quiet_streak = 0
        self.next = self.active
        return self.mode

    def before_step(self, world, dt: float) -> tuple[bool, float]:
        """Pick this step's tier and dt; re-prime forces on a tier change."""
        if not self.enabled and self.mode == 'auto':
            return False, dt
        want = self.next if self.mode == 'auto' else self.mode
        dt_eff = dt
        if want == 'coarse':
            dt_eff = self.coarse_dt(world, dt)
            if self.mode == 'auto' and dt_eff < self.min_speedup * dt:
                want, dt_eff = 'fine', dt
        if want != self.active:
            world._recompute_forces(coarse=(want == 'coarse'))
            self.active = want
            self.transitions += 1
        if want == 'coarse':
            self.coarse_steps += 1
        return want == 'coarse', dt_eff

    def after_step(self, world, dt: float) -> None:
        """Update the auto decision from what the step just did."""
        counters = tuple(int(getattr(world, c)) for c in _EVENT_COUNTERS)
        had_event = self._counters is not None and counters != self._counters
        self._counters = counters
        if self.mode != 'auto' or not self.enabled:
            return
        quiet = not had_event and self.is_quiet(world, dt)
        if self.active == 'coarse':
            if not quiet:
                self.next, self.quiet_streak = 'fine', 0
            return
        self.quiet_streak = self.quiet_streak + 1 if quiet else 0
        if self.quiet_streak >= self.quiet_steps:
            self.next = 'coarse'

    # ------------------------------------------------------------------
    # Activity detection
    # ------------------------------------------------------------------

    def coarse_dt(self, world, dt: float) -> float:
        dt_c = self.coarse_dt_factor * dt
        n = world.n
        if n == 0:
            return dt_c
        a = np.linalg.norm(world.forces_cur[:n], axis=1) / world.masses[:n]
        a_max = float(a.max())
        if a_max > 0.0:
            eps = float(world.cfg.physics.softening_length)
            dt_c = min(dt_c, self.accel_eta * np.sqrt(eps / a_max))
        return max(dt_c, dt)

    def is_quiet(self, world, dt: float) -> bool:
        n = world.n
        if n == 0:
            return True
        vel = world.velocities[:n]
        v_max = float(np.sqrt(np.einsum('ij,ij->i', vel, vel).max()))
        if v_max >= self.speed_fraction * float(world.cfg.physics.max_velocity):
            return False
        dt_c = self.coarse_dt(world, dt)
        if dt_c < self.min_speedup * dt:
            return False
        if self._bond_stretched(world):
            return False
        a_max = float((np.linalg.norm(world.forces_cur[:n], axis=1) / world.masses[:n]).max())
        skin = 2.0 * v_max * dt_c + a_max * dt_c * dt_c
        return not self._close_pair(world, event_radius(world) + skin)

    def _bond_stretched(self, world) -> bool:
        if not world.bonds:
            return False
        chem = getattr(world.cfg, 'chemistry', None)
        factor = float(getattr(chem, 'bond_break_factor', np.inf)) * self.bond_stretch_fraction
        pos = world.positions
        for b in world.bonds:
            if np.linalg.norm(pos[b.j] - pos[b.i]) > factor * b.length_eq:
                return True
        return False

    @staticmethod
    def _close_pair(world, radius: float) -> bool:
        """Any two particles from different bonded molecules within radius?"""
        n = world.n
        if n < 2:
            return False
        pos = world.positions[:n]
        labels = _molecule_labels(world)
        r_sq = radius * radius
        block = 512
        for start in range(0, n, block):
            p = pos[start:start + block]
            d_sq = np.sum((p[:, None, :] - pos[None, :, :]) ** 2, axis=2)
            close = d_sq < r_sq
            idx = np.arange(start, start + len(p))
            close &= idx[:, None] < np.arange(n)[None, :]            # each pair once
            close &= labels[idx][:, None] != labels[None, :]         # not same molecule
            if close.any():
                return True
        return False

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            'mode': self.mode, 'active': self.active, 'next': self.next,
            'quiet_streak': self.quiet_streak, 'transitions': self.transitions,
            'coarse_steps': self.coarse_steps,
            'counters': None if self._counters is None else list(self._counters),
        }

    def load_state(self, state: dict | None) -> None:
        if not state:
            return
        self.mode, self.active, self.next = state['mode'], state['active'], state['next']
        self.quiet_streak = int(state['quiet_streak'])
        self.transitions = int(state['transitions'])
        self.coarse_steps = int(state['coarse_steps'])
        c = state['counters']
        self._counters = None if c is None else tuple(int(x) for x in c)


def event_radius(world) -> float:
    """Largest interaction range among the modules coarse mode skips."""
    cfg = world.cfg
    th = getattr(cfg, 'thermal', None)
    ch = getattr(cfg, 'chemistry', None)
    rx = getattr(cfg, 'reactions', None)
    ac = getattr(cfg, 'accretion', None)
    present = np.unique(world.elem_ids[:world.n])
    max_rc = max((ELEMENTS_LIST[e].covalent_radius for e in present), default=0.0)
    return max(
        float(getattr(th, 'pressure_cutoff', 0.0)),
        float(getattr(th, 'vdw_cutoff', 0.0)),
        float(getattr(rx, 'reaction_radius', 0.0)),
        float(getattr(ch, 'bond_formation_factor', 0.0)) * 2.0 * max_rc,
        4.0 * max_rc,                                  # fusion: 2·(rc_i + rc_j)
        float(getattr(ac, 'accretion_radius', 0.0)),
    )


def _molecule_labels(world) -> np.ndarray:
    """Connected-component label per particle over the bond graph."""
    n = world.n
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in world.bonds:
        ri, rj = find(b.i), find(b.j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)]) if world.bonds else parent
