"""
Save / load a World so that a reloaded run continues bit-identically (#8).

A snapshot is two files: ``name.npz`` (all arrays, plus time and the
injection accumulator as float64 so they round-trip exactly) and a
``name.json`` sidecar (schema version, counters, lineage, RNG state, config).
"""

from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim.particle import Bond

SCHEMA_VERSION = 2          # v2 (#13): bound_electrons + excitation arrays
_READABLE_VERSIONS = (1, 2)

_PARTICLE_ARRAYS = (
    'positions', 'velocities', 'forces_cur', 'forces_prev', 'masses',
    'elem_ids', 'bond_counts', 'ionized', 'composition',
    'uids', 'parent_ids', 'second_parent_ids',
    'bound_electrons', 'excitation',
)
_PHOTON_ARRAYS = ('positions', 'directions', 'energies', 'wavelengths', 'alive', 'emitter')


def _to_plain(obj):
    if isinstance(obj, SimpleNamespace):
        return {k: _to_plain(v) for k, v in vars(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def _paths(path) -> tuple[Path, Path]:
    path = Path(path)
    return path, path.with_suffix('.json')


def save(world, path) -> None:
    npz_path, json_path = _paths(path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    n = world.n

    arrays = {name: getattr(world, name)[:n] for name in _PARTICLE_ARRAYS}
    arrays['time']       = np.float64(world.time)
    arrays['inject_acc'] = np.float64(world._inject_acc)
    # Bonds: (M, 6) float64 = i, j, length_eq, D_e, a, order; order also as int.
    arrays['bonds'] = np.array(
        [[b.i, b.j, b.length_eq, b.D_e, b.a, b.order] for b in world.bonds],
        dtype=np.float64,
    ).reshape(-1, 6)
    arrays['bond_orders'] = np.array([b.order for b in world.bonds], dtype=np.int64)
    if world.photons is not None:
        for name in _PHOTON_ARRAYS:
            arrays[f'photon_{name}'] = getattr(world.photons, name)
    # Density seeds are drawn lazily from the injector RNG; without them a
    # reloaded injector would redraw and diverge.
    if world.injector._seeds is not None:
        arrays['injector_seeds'] = world.injector._seeds

    meta = {
        'schema_version': SCHEMA_VERSION,
        'n': n,
        'counters': {k: int(v) for k, v in vars(world).items() if k.startswith('total_')},
        'next_uid': int(world._next_uid),
        'lineage': {str(k): list(v) for k, v in world._lineage.items()},
        'injector_rng_state': world.injector._rng.bit_generator.state,
        'photons_next_slot': None if world.photons is None else int(world.photons._next_slot),
        'time_tiers': world.tiers.state_dict(),
        'config': _to_plain(world.cfg),
    }

    with open(npz_path, 'wb') as f:
        np.savez(f, **arrays)
    with open(json_path, 'w') as f:
        json.dump(meta, f)


def load(path):
    from sim.world import World

    npz_path, json_path = _paths(path)
    with open(json_path, 'r') as f:
        meta = json.load(f)
    version = meta.get('schema_version')
    if version not in _READABLE_VERSIONS:
        raise ValueError(
            f'snapshot schema v{version}, this build expects v{SCHEMA_VERSION}'
        )

    world = World(_to_ns(meta['config']), apply_initial_state=False)
    n = int(meta['n'])
    while world._cap < n:
        world._grow()

    with np.load(npz_path) as data:
        for name in _PARTICLE_ARRAYS:
            if name in data:
                getattr(world, name)[:n] = data[name]
        if 'bound_electrons' not in data:
            # v1 snapshot: atoms in their ground state, one electron short if
            # they were flagged ionised.
            from sim.elements import ELEMENTS_LIST
            z = np.array([ELEMENTS_LIST[e].Z for e in world.elem_ids[:n]], dtype=np.int16)
            world.bound_electrons[:n] = z - world.ionized[:n].astype(np.int16)
            world.excitation[:n] = 0
        world.n = n
        world.time        = float(data['time'])
        world._inject_acc = float(data['inject_acc'])

        # Bypass Bond.__init__ (it re-derives `a` from k) so values are bit-exact.
        world.bonds = []
        for row, order in zip(data['bonds'], data['bond_orders']):
            b = Bond.__new__(Bond)
            b.i, b.j = int(row[0]), int(row[1])
            b.length_eq, b.D_e, b.a = float(row[2]), float(row[3]), float(row[4])
            b.order = int(order)
            world.bonds.append(b)

        if world.photons is not None and meta['photons_next_slot'] is not None:
            for name in _PHOTON_ARRAYS:
                if f'photon_{name}' in data:          # wavelengths are absent before #18
                    getattr(world.photons, name)[:] = data[f'photon_{name}']
            world.photons._next_slot = int(meta['photons_next_slot'])

        if 'injector_seeds' in data:
            world.injector._seeds = data['injector_seeds'].copy()

    for k, v in meta['counters'].items():
        setattr(world, k, int(v))
    world._next_uid = int(meta['next_uid'])
    # JSON stringified the int keys and turned the tuples into lists.
    world._lineage = {int(k): (int(v[0]), int(v[1])) for k, v in meta['lineage'].items()}
    world.injector._rng.bit_generator.state = meta['injector_rng_state']
    world.tiers.load_state(meta.get('time_tiers'))     # absent in older snapshots
    return world
