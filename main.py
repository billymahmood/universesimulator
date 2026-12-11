"""
Universe Simulator — entry point.

Usage:
    python main.py
    python main.py --settings path/to/settings.yaml
    python main.py --preset primordial_soup   (a scenario from presets/)
    python main.py --load snapshot.npz     (resume a saved world)
    python main.py --save snapshot.npz     (save on exit, and on S)
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from sim.world  import World
from sim.viewer import Viewer

PRESETS_DIR = Path(__file__).resolve().parent / 'presets'


def available_presets() -> list[str]:
    return sorted(p.stem for p in PRESETS_DIR.glob('*.yaml'))


def _to_ns(obj):
    """Recursively convert dicts to SimpleNamespace for dot-access."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def load_cfg(path: str = 'settings.yaml') -> SimpleNamespace:
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    return _to_ns(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description='Universe Simulator')
    parser.add_argument('--settings', default=None, help='Path to settings YAML (default: settings.yaml)')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--preset', default=None, metavar='NAME',
                       help=f'Start from presets/NAME.yaml (overrides --settings); '
                            f'one of: {", ".join(available_presets())}')
    start.add_argument('--load', default=None, metavar='PATH.npz', help='Resume from a saved world snapshot')
    parser.add_argument('--save', default=None, metavar='PATH.npz', help='Save the world on exit (and on S)')
    args = parser.parse_args()

    if args.load:
        if args.settings is not None:
            print('Warning: --settings is ignored with --load; using the snapshot\'s config.',
                  file=sys.stderr)
        try:
            world = World.load(args.load)
        except (OSError, ValueError) as e:
            print(f'Error: could not load snapshot {args.load}: {e}', file=sys.stderr)
            sys.exit(1)
        cfg = world.cfg
    else:
        if args.preset:
            if args.preset not in available_presets():
                print(f'Error: unknown preset {args.preset!r}. Available presets: '
                      f'{", ".join(available_presets())}', file=sys.stderr)
                sys.exit(1)
            if args.settings is not None:
                print('Warning: --settings is ignored with --preset.', file=sys.stderr)
            settings_path = PRESETS_DIR / f'{args.preset}.yaml'
        else:
            settings_path = Path(args.settings or 'settings.yaml')
        if not settings_path.exists():
            print(f'Error: settings file not found: {settings_path}', file=sys.stderr)
            sys.exit(1)
        cfg = load_cfg(str(settings_path))
        world = World(cfg)

    viewer = Viewer(world, cfg)
    viewer.save_path = args.save or 'snapshot.npz'

    print('Universe Simulator starting.')
    print(f'  Injection rate : {cfg.simulation.injection_rate} particles/s')
    print(f'  Max particles  : {cfg.simulation.max_particles}')
    print(f'  Gravity G      : {cfg.physics.gravity_constant}')
    print(f'  Fusion         : {"enabled" if cfg.chemistry.fusion_enabled else "disabled"}')
    print()
    print('Controls:')
    print('  Left-drag        → orbit   |  Right-drag / Scroll → zoom  |  Middle → pan')
    print('  Arrow keys       → orbit   |  Page Up/Down        → zoom')
    print('  Space            → pause   |  +/-                 → speed up/down')
    print('  F                → cinematic camera (auto orbit)')
    print('  P                → toggle astronomy colour palette')
    print('  S                → save snapshot')
    print('  T                → time tier: auto → fine → coarse')
    print('  R                → reset camera  |  Q / Esc → quit')
    print('  Left-click       → inspect particle')
    print()

    viewer.run()

    if args.save:
        world.save(args.save)
        print(f'Saved world to {args.save}')


if __name__ == '__main__':
    main()
