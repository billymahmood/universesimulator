"""Tests for sim/viewer.py particle-picking logic.

Exercises the real vispy projection transform — confirms that clicking on
a particle's projected screen position selects it, and clicks far away
do not.
"""

from __future__ import annotations
import numpy as np
import pytest
from types import SimpleNamespace

from sim.world import World
from sim.elements import ELEMENTS

vispy = pytest.importorskip("vispy")
from sim.viewer import Viewer  # noqa: E402


class _FakeMouseEvent:
    def __init__(self, x: float, y: float, button: int = 1):
        self.pos    = (x, y)
        self.button = button


@pytest.fixture
def viewer_cfg(cfg):
    cfg.renderer = SimpleNamespace(
        width=800, height=600,
        background=[0.0, 0.0, 0.0],
        fov=60.0,
        camera_distance=2000.0,
        particle_size_base=4.0,
        particle_size_scale=0.05,
        show_bonds=True,
        bond_alpha=0.6,
        planet_mass_threshold=20.0,
        star_mass_threshold=200.0,
        body_size_scale=3.0,
    )
    return cfg


@pytest.fixture
def viewer(viewer_cfg):
    cfg = viewer_cfg
    w = World(cfg)
    w.add_particle(ELEMENTS['H'],  np.array([0.0,    0.0, 0.0]),  np.zeros(3))
    w.add_particle(ELEMENTS['Fe'], np.array([200.0,  0.0, 0.0]),  np.zeros(3))
    w.add_particle(ELEMENTS['C'],  np.array([0.0,  200.0, 0.0]),  np.zeros(3))

    v = Viewer(w, cfg)
    v._update_visuals()
    from vispy import app
    app.process_events()
    yield v
    v.canvas.close()


class TestProjection:
    def test_origin_particle_projects_to_canvas_centre(self, viewer):
        screen_xy, in_front = viewer._project_to_canvas(viewer.world.positions[:1])
        cx, cy = viewer.canvas.size[0] / 2.0, viewer.canvas.size[1] / 2.0
        assert in_front[0]
        np.testing.assert_allclose(screen_xy[0], [cx, cy], atol=2.0)

    def test_in_front_mask_all_true_for_visible_particles(self, viewer):
        _, in_front = viewer._project_to_canvas(viewer.world.positions[:viewer.world.n])
        assert in_front.all()


class TestPicking:
    def test_click_on_particle_selects_it(self, viewer):
        screen_xy, _ = viewer._project_to_canvas(viewer.world.positions[:viewer.world.n])
        assert viewer._selected is None
        x, y = screen_xy[1]
        viewer._on_mouse_press(_FakeMouseEvent(float(x), float(y)))
        assert viewer._selected == 1

    def test_click_far_away_deselects(self, viewer):
        viewer._selected = 0
        viewer._on_mouse_press(_FakeMouseEvent(-9999.0, -9999.0))
        assert viewer._selected is None

    def test_click_same_particle_twice_toggles_off(self, viewer):
        screen_xy, _ = viewer._project_to_canvas(viewer.world.positions[:viewer.world.n])
        x, y = screen_xy[0]
        viewer._on_mouse_press(_FakeMouseEvent(float(x), float(y)))
        assert viewer._selected == 0
        viewer._on_mouse_press(_FakeMouseEvent(float(x), float(y)))
        assert viewer._selected is None

    def test_click_different_particle_switches(self, viewer):
        screen_xy, _ = viewer._project_to_canvas(viewer.world.positions[:viewer.world.n])
        viewer._on_mouse_press(_FakeMouseEvent(float(screen_xy[0, 0]), float(screen_xy[0, 1])))
        assert viewer._selected == 0
        viewer._on_mouse_press(_FakeMouseEvent(float(screen_xy[2, 0]), float(screen_xy[2, 1])))
        assert viewer._selected == 2

    def test_right_click_ignored(self, viewer):
        screen_xy, _ = viewer._project_to_canvas(viewer.world.positions[:viewer.world.n])
        x, y = screen_xy[1]
        viewer._on_mouse_press(_FakeMouseEvent(float(x), float(y), button=2))
        assert viewer._selected is None


class TestParticleInfo:
    def test_info_string_contains_element_and_kind(self, viewer):
        info = viewer._particle_info(0)
        assert 'Hydrogen' in info or 'H' in info
        assert 'atom' in info or 'PLANET' in info or 'STAR' in info
        assert 'mass' in info
        assert 'pos' in info
        assert 'speed' in info

    def test_info_for_invalid_index_does_not_crash(self, viewer):
        # Out-of-range index would raise IndexError — verify the protection
        # that lives in _update_visuals (selected reset when >= n)
        viewer._selected = 999
        viewer._update_visuals()
        assert viewer._selected is None


class TestTimeTierKey:
    """#10: T cycles the time tier and the HUD title shows it."""

    class _Key:
        def __init__(self, name):
            self.key = SimpleNamespace(name=name)

    def test_t_key_cycles_mode(self, viewer):
        assert viewer.world.tiers.mode == 'auto'
        for expected in ('fine', 'coarse', 'auto'):
            viewer._on_key(self._Key('T'))
            assert viewer.world.tiers.mode == expected

    def test_hud_shows_tier(self, viewer):
        viewer._update_title()
        assert 'tier=fine (auto)' in viewer.canvas.title


class TestCMBBackground:
    """#12: the background is the 2.725 K CMB blackbody, not a painted colour."""

    def test_cmb_renders_black(self, viewer_cfg):
        from sim.viewer import cmb_background_rgba
        r, g, b, a = cmb_background_rgba(viewer_cfg.renderer)
        assert a == 1.0
        assert max(r, g, b) < 1.0 / 255.0          # below one 8-bit level
        assert r > 0.0                              # computed, not a hardcoded zero

    def test_background_follows_temperature(self, viewer_cfg):
        from sim.viewer import cmb_background_rgba
        viewer_cfg.renderer.cmb_temperature_K = 20000.0
        viewer_cfg.renderer.reference_temperature_K = 20000.0
        rgb = cmb_background_rgba(viewer_cfg.renderer)[:3]
        assert min(rgb) > 0.5                       # a 20,000 K sky would be bright blue-white

    def test_canvas_uses_cmb(self, viewer):
        from sim.viewer import cmb_background_rgba
        expected = cmb_background_rgba(viewer.cfg.renderer)
        np.testing.assert_allclose(viewer.canvas.bgcolor.rgba, expected, atol=1e-6)


class TestPhotonRendering:
    """#18: live photons are drawn in their wavelength's colour."""

    def test_photons_coloured_by_wavelength(self, viewer_cfg):
        from sim import photons as ph
        viewer_cfg.photons = SimpleNamespace(speed_of_light_sim=20000.0, emission_rate_scale=0.0,
                                             absorption_cross_section=0.0, energy_per_photon=1.0,
                                             cull_distance=1e9, capacity=10)
        w = World(viewer_cfg)
        w.add_particle(ELEMENTS['H'], np.zeros(3), np.zeros(3))
        w.photons.emit_one(np.zeros(3), np.array([1.0, 0, 0]), wavelength_nm=650.0)
        w.photons.emit_one(np.zeros(3), np.array([0, 1.0, 0]), wavelength_nm=121.6)
        v = Viewer(w, viewer_cfg)
        try:
            pos, rgba = v._photon_rgba()
            assert len(pos) == 2
            assert rgba[0, 0] > rgba[0, 2] and rgba[0, 3] > 0.1     # red and visible
            assert rgba[1, 3] < 1e-3                                # UV invisible
            v._update_visuals()
        finally:
            v.canvas.close()


class TestElectronInspect:
    """#13 phase A: the inspect panel shows charge and H excitation."""

    def test_neutral_ground_atom_shows_no_electron_line(self, viewer):
        assert 'electrons:' not in viewer._particle_info(0)

    def test_ion_and_excited_h_are_shown(self, viewer):
        viewer.world.bound_electrons[1] = 24          # Fe²⁺
        assert 'electrons: 24/26  charge: +2' in viewer._particle_info(1)
        viewer.world.excitation[0] = 2                # H at n = 3
        assert 'level: n=3' in viewer._particle_info(0)


class TestConfigurationInspect:
    """#13 phase B: single atoms show their configuration and derived valence."""

    def test_config_line(self, viewer):
        info = viewer._particle_info(2)                       # C
        assert 'config: 1s2 2s2 2p2  valence: 4' in info
        viewer.world.bound_electrons[0] = 2                   # H⁻
        assert 'config: 1s2  valence: 0  lone pairs: 1' in viewer._particle_info(0)
        assert 'charge: -1' in viewer._particle_info(0)
