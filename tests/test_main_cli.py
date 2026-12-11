"""Tests for main.py flags (--preset / --load / --save) without opening the viewer."""

from __future__ import annotations
import sys
import types
import pytest


@pytest.fixture
def run_main(monkeypatch):
    """Import main.py with a stub viewer and return a runner for argv lists."""
    started = []

    class FakeViewer:
        def __init__(self, world, cfg):
            self.world, self.cfg = world, cfg
            started.append(self)

        def run(self):
            self.world.step(self.cfg.simulation.time_step)

    monkeypatch.setitem(sys.modules, 'sim.viewer', types.SimpleNamespace(Viewer=FakeViewer))
    monkeypatch.delitem(sys.modules, 'main', raising=False)
    import main

    def run(*argv):
        monkeypatch.setattr(sys, 'argv', ['main.py', *argv])
        main.main()
        return started[-1]
    run.main = main
    return run


def test_preset_loads_preset_file(run_main):
    viewer = run_main('--preset', 'protoplanetary_disk')
    assert viewer.cfg.simulation.injection_rate == 0
    assert viewer.world.n > 1


def test_preset_overrides_settings_with_warning(run_main, capsys):
    viewer = run_main('--preset', 'primordial_soup', '--settings', 'settings.yaml')
    assert 'ignored with --preset' in capsys.readouterr().err
    assert viewer.cfg.boundary.enabled is True


def test_unknown_preset_lists_available(run_main, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main('--preset', 'nope')
    assert exc.value.code == 1
    err = capsys.readouterr().err
    for name in ('early_universe', 'protoplanetary_disk', 'primordial_soup'):
        assert name in err


def test_preset_and_load_are_mutually_exclusive(run_main, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main('--preset', 'early_universe', '--load', 'x.npz')
    assert exc.value.code == 2
    assert 'not allowed with' in capsys.readouterr().err


def test_save_on_exit_then_load(run_main, tmp_path, capsys):
    snap = tmp_path / 'snap.npz'
    first = run_main('--preset', 'protoplanetary_disk', '--save', str(snap))
    assert snap.exists()
    resumed = run_main('--load', str(snap), '--settings', 'settings.yaml')
    assert 'ignored with --load' in capsys.readouterr().err
    dt = first.cfg.simulation.time_step
    assert resumed.world.time == pytest.approx(2 * dt)     # saved after 1 step, resumed for 1 more
