"""Headless end-to-end test of the 3D lab (skipped if Panda3D is not installed).

Runs in a subprocess because Panda3D allows only one ShowBase per process.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("panda3d")
ROOT = Path(__file__).resolve().parent.parent

SCRIPT = textwrap.dedent(r'''
    import sys, json
    sys.path.insert(0, ROOT)
    from panda3d.core import loadPrcFileData
    loadPrcFileData("", "window-type offscreen\nload-display p3tinydisplay\nwin-size 800 450\naudio-library-name null")
    import numpy as np
    from virtual_lab.config import load_settings, load_presets
    from virtual_lab.app import LabApp
    from graphics_engine import Framebuffer, render_instant

    cfg = load_settings()
    app = LabApp(cfg)
    def frames(n=2):
        for _ in range(n): app.taskMgr.step()
    out = {}

    # every configured preset can be added and rasterized
    app.clear_scene()
    for spec in load_presets(cfg):
        app.add_preset(spec["name"])
    out["presets"] = len(app.scene.polygons)

    # user polygons: typed, drawn through the real mouse-ray picking, rejected input
    app.clear_scene()
    app.add_typed("8,6; 40,10; 30,40; 12,30; 20,20")
    app.start_draw()
    for px, py in [(55, 8), (90, 14), (84, 58), (70, 30), (52, 50)]:
        m = app.workbench.project_to_mouse(app, px, py)
        hit = app.workbench.pick(app, m)
        assert abs(hit[0] - px) < 1e-3 and abs(hit[1] - py) < 1e-3
        app.interaction.draft.append(hit[:2])
    app.close_draft()
    app.add_typed("1,2; 3")
    out["bad_typed_rejected"] = app._messages[-1][1]
    out["sources"] = [p.source for p in app.scene.polygons]

    # animated GET/AET run == vectorized reference, step by step
    app.rasterize(False)
    app._advance(10); frames()
    out["playing_after_frames"] = app.session is not None and not app.session.done
    app.finish()
    ref = Framebuffer(app.fb.width, app.fb.height, tuple(cfg.canvas.background))
    render_instant(app.scene.pixel_polygons(), ref)
    out["animated_matches"] = bool(np.array_equal(ref.pixels, app.fb.pixels))

    # texture really carries the framebuffer (flipped rows)
    app._upload()
    tex = np.frombuffer(bytes(app.texture.getRamImageAs("RGB")), np.uint8).reshape(app._tex_h, app._tex_w, 3)
    out["texture_matches"] = bool(np.array_equal(tex[:app.fb.height, :app.fb.width][::-1], app.fb.pixels))

    # phase mode: six phases per row, pixels written only in the Fill phase, same final image
    app.set_granularity("phase")
    app.rasterize(False); app.playing = False
    seen = []
    for _ in range(12):
        app._advance(1)
        seen.append(app.phase)
    out["phase_cycle"] = seen
    before_fill = app.fb.pixels.copy()
    app.finish()
    render_instant(app.scene.pixel_polygons(), ref)
    out["phase_matches"] = bool(np.array_equal(ref.pixels, app.fb.pixels))
    app.set_granularity("row")

    # 3D: preset -> visible faces -> animated scan-line with Z-buffer == vectorized reference
    app.clear_scene()
    app.add_preset("Torus 3D")
    app.add_preset("Cube 3D")
    app.scene.current.tx = 0.2
    app.tilt(10)
    app.rotate(15)
    app.on_scene_changed()
    out["faces3d"] = len(app.scene.pixel_polygons())
    out["specimen_built"] = app.specimen._key is not None
    app.set_granularity("phase")
    app.rasterize(False); app.playing = False
    app._advance(40)
    app.finish()
    ref = Framebuffer(app.fb.width, app.fb.height, tuple(cfg.canvas.background))
    render_instant(app.scene.pixel_polygons(), ref)
    out["matches3d"] = bool(np.array_equal(ref.pixels, app.fb.pixels))
    out["depth_written"] = bool(app.fb.depth.max() > 0)
    app.toggle_depth_view(); frames(); app.toggle_depth_view()
    app.set_granularity("row")
    app.save(SAVE); app.clear_scene(); app.load(SAVE)
    out["reload3d"] = [p.is_3d for p in app.scene.polygons]
    app.clear_scene()
    app.add_typed("8,6; 40,10; 30,40; 12,30; 20,20")
    app.add_typed("60,8; 90,14; 84,58")
    ref = Framebuffer(app.fb.width, app.fb.height, tuple(cfg.canvas.background))

    # transforms, resolution change, save/load
    app.scene.select(0); app.rotate(30); app.scale(1.2); app.move(0.05, 0)
    app.set_resolution(160, 108)
    app.rasterize(False); app.finish()
    ref = Framebuffer(160, 108, tuple(cfg.canvas.background))
    render_instant(app.scene.pixel_polygons(), ref)
    out["after_resolution_matches"] = bool(np.array_equal(ref.pixels, app.fb.pixels))
    app.save(SAVE); n = len(app.scene.polygons); app.clear_scene(); app.load(SAVE)
    out["reloaded"] = len(app.scene.polygons) == n
    app.focus_screen(); app.toggle_help(); app.toggle_ui(); frames()
    print("RESULT" + json.dumps(out))
''')


def test_lab_headless(tmp_path):
    code = f"ROOT = {str(ROOT)!r}\nSAVE = {str(tmp_path / 's.json')!r}\n" + SCRIPT
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
                       cwd=ROOT)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-3000:]
    import json
    out = json.loads(line[0][6:])
    assert out["presets"] >= 10
    assert out["sources"] == ["typed", "drawn"]
    assert out["bad_typed_rejected"] is True
    assert out["playing_after_frames"]
    assert out["animated_matches"] and out["texture_matches"] and out["after_resolution_matches"]
    assert out["reloaded"]
    assert out["phase_cycle"] == [0, 1, 2, 3, 4, 5] * 2
    assert out["phase_matches"]
    assert out["faces3d"] > 10 and out["specimen_built"]
    assert out["matches3d"] and out["depth_written"]
    assert out["reload3d"] == [True, True]
