"""LabApp: wires the engine, scene model, 3D lab, visualizers and UI together.

Screen layout (all sizes from settings.json -> layout):

  +------------------------------ top bar ------------------------------+
  | sidebar  |            3D viewport (own display region)  | inspector |
  | (tabs)   |                                               | algorithm |
  +--------------------------- playback bar ----------------------------+
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from direct.showbase.ShowBase import ShowBase
from panda3d.core import Point3, SamplerState, Texture

from graphics_engine import Framebuffer
from graphics_engine.edge_table import GlobalEdgeTable, build_edges
from graphics_engine.mesh3d import MeshError
from graphics_engine.polygon import DepthPolygon
from graphics_engine.polygon_io import PolygonError, parse_vertices_text
from graphics_engine.session import RasterSession, render_instant
from ui.bars import PlaybackBar, TopBar
from ui.sidebar import Sidebar
from ui.widgets import Theme, panel, text
from visualization.aet_visualizer import AETVisualizer
from visualization.algorithm_panel import PHASES, AlgorithmInspector
from visualization.scanline_visualizer import ScanlineVisualizer, edge_key

from .camera import FirstPersonCamera
from .config import ROOT, load_presets
from .environment import LabEnvironment
from .interaction import Interaction
from .scene_model import SceneModel
from .specimen import Specimen
from .virtual_screen import VirtualScreen
from .workbench import Workbench


class LabApp(ShowBase):
    def __init__(self, cfg, scene_file: str | None = None, extra_polygons: list[str] | None = None):
        super().__init__()
        self.cfg = cfg
        self.theme = Theme(cfg)
        self.presets = {p["name"]: p for p in load_presets(cfg)}
        self.setBackgroundColor(*self.theme["app_bg"][:3])

        w, h = cfg.canvas.default_resolution
        self.fb = Framebuffer(w, h, tuple(cfg.canvas.background))
        self.scene = SceneModel(w, h, cfg.palette, cfg.render3d.raw())
        self.texture = Texture("framebuffer")
        self.depth_texture = Texture("zbuffer")
        self.depth_view = False
        self._setup_texture()

        # state
        self.mode = cfg.animation.default_mode
        self.granularity = cfg.animation.default_granularity
        self.rows_per_second = float(cfg.animation.rows_per_second)
        self.live_fill = bool(cfg.animation.live_fill)
        self.snap = bool(cfg.interaction.snap_to_grid)
        self.show_grid = bool(cfg.canvas.show_grid)
        self.aet3d_enabled = bool(cfg.lab.aet_panel.enabled)
        self.panels_visible = True
        self.typing = False
        self.session: RasterSession | None = None
        self.playing = False
        self._row_budget = 0.0
        self._dirty_tex = True
        self._last_event = None
        self._messages: list[tuple[str, bool]] = []
        # phase-mode bookkeeping
        self.phase: int | None = None
        self._pending = None
        self._pending_filled = False
        self._prev_edges: dict = {}
        self._before_edges: list[dict] = []
        self._added: set = set()
        self._removed: list[dict] = []

        # 3D world (rendered into the centre display region)
        self.viewport = (0.0, 1.0, 0.0, 1.0)
        dr = self.camNode.getDisplayRegion(0)
        dr.setClearColorActive(True)
        dr.setClearColor((*cfg.window.background, 1))
        self.environment = LabEnvironment(self.render, cfg)
        self.workbench = Workbench(self.render, cfg, self.texture)
        self.workbench.build(w, h, self.uv_scale)
        self.screen = VirtualScreen(self.render, cfg, self.texture)
        self.screen.build(w, h, self.uv_scale)
        self.cam_ctl = FirstPersonCamera(self, cfg, self.environment.bounds)
        self.specimen = Specimen(self.render, cfg)
        self.scan_viz = ScanlineVisualizer(self.workbench, cfg)
        self.aet_viz = AETVisualizer(self.workbench, cfg)

        # UI: bar backgrounds live on the left anchors, so draw centre/right anchors after them
        for anchor in (self.a2dTopCenter, self.a2dBottomCenter, self.a2dTopRight, self.a2dBottomRight):
            anchor.reparentTo(self.aspect2d, 10)
        self.topbar = TopBar(self, self.theme)
        self.playbar = PlaybackBar(self, self.theme)
        self.inspector = AlgorithmInspector(self, self.theme)
        self.interaction = Interaction(self)
        self.sidebar = Sidebar(self, self.theme)
        self.help_frame = None
        self._relayout()
        self.topbar.set_view("Board")

        self.message("Ready. Pick a preset or draw your own polygon, then press Fill all.")
        for name in cfg.startup_presets:
            if name in self.presets:
                self.scene.add_from_spec(self.presets[name])
        if scene_file:
            self.load(scene_file)
        for t in extra_polygons or []:
            self.add_typed(t)

        self.on_scene_changed()
        self.taskMgr.add(self._update, "lab_update")

    # ================================================================ layout
    def adjustWindowAspectRatio(self, aspectRatio):
        super().adjustWindowAspectRatio(aspectRatio)
        if hasattr(self, "sidebar"):
            self._relayout()

    def _relayout(self) -> None:
        L = self.cfg.layout
        a = self.getAspectRatio()
        lw = L.left_width if self.panels_visible else 0.0
        rw = L.right_width if self.panels_visible else 0.0
        l, r = lw / (2 * a), 1 - rw / (2 * a)
        b, t = L.bottom_height / 2, 1 - L.top_height / 2
        self.viewport = (l, r, b, t)
        self.camNode.getDisplayRegion(0).setDimensions(l, r, b, t)
        if self.win is not None:
            w_px = self.win.getXSize() * (r - l)
            h_px = self.win.getYSize() * (t - b)
            if h_px > 0:
                # keep the VERTICAL field of view fixed so framing survives any viewport shape
                v = self.cfg.camera.fov_vertical
                hfov = 2 * math.degrees(math.atan(math.tan(math.radians(v / 2)) * w_px / h_px))
                self.camLens.setFov(hfov, v)
        self.topbar.relayout(a)
        self.playbar.relayout(a)

    def mouse_in_viewport(self):
        """Window mouse -> film coordinates of the 3D viewport, or None if outside."""
        mw = self.mouseWatcherNode
        if mw is None or not mw.hasMouse():
            return None
        m = mw.getMouse()
        fx, fy = (m.x + 1) / 2, (m.y + 1) / 2
        l, r, b, t = self.viewport
        if not (l <= fx <= r and b <= fy <= t):
            return None
        return (fx - l) / (r - l) * 2 - 1, (fy - b) / (t - b) * 2 - 1

    def toggle_ui(self) -> None:
        self.panels_visible = not self.panels_visible
        for w in (self.sidebar.root, self.inspector.root):
            w.show() if self.panels_visible else w.hide()
        self._relayout()

    # ================================================================ texture
    def _setup_texture(self) -> None:
        # Padded to powers of two so it works on every GPU / the software renderer;
        # surfaces only show the used corner via a UV scale.
        self._tex_w = 1 << (self.fb.width - 1).bit_length()
        self._tex_h = 1 << (self.fb.height - 1).bit_length()
        self.uv_scale = (self.fb.width / self._tex_w, self.fb.height / self._tex_h)
        self._padded = np.zeros((self._tex_h, self._tex_w, 3), dtype=np.uint8)
        for tex in (self.texture, self.depth_texture):
            tex.setup2dTexture(self._tex_w, self._tex_h, Texture.T_unsigned_byte, Texture.F_rgb)
            tex.setMagfilter(SamplerState.FT_nearest)
            tex.setMinfilter(SamplerState.FT_nearest)
            tex.setWrapU(SamplerState.WM_clamp)
            tex.setWrapV(SamplerState.WM_clamp)
        self._dirty_tex = True

    def _upload(self) -> None:
        self._padded[:self.fb.height, :self.fb.width] = self.fb.pixels[::-1]
        self.texture.setRamImageAs(self._padded.tobytes(), "RGB")
        if self.depth_view:
            self._padded[:self.fb.height, :self.fb.width] = self.fb.depth_image()[::-1]
            self.depth_texture.setRamImageAs(self._padded.tobytes(), "RGB")
        self._dirty_tex = False

    # ================================================================ messages
    def message(self, msg: str, error: bool = False) -> None:
        self._messages.append((msg, error))
        if hasattr(self, "playbar"):
            self.playbar.set_status(msg, error)

    def on_typing(self, active: bool) -> None:
        self.typing = active
        self.cam_ctl.enabled = not active
        if active:
            self.cam_ctl.release_all()

    def preset_names(self) -> list[str]:
        return list(self.presets)

    # ================================================================ scene events
    def on_scene_changed(self, live: bool = False) -> None:
        if self.session is not None:  # any edit discards the current / finished run
            self._stop_session(keep_canvas=False)
        if self.live_fill:
            render_instant(self.scene.pixel_polygons(), self.fb)
            self._dirty_tex = True
        self.workbench.draw_scene(self.scene, show_handles=self.interaction.mode == "select")
        self._update_specimen()
        self._refresh_ui(sync_sidebar=not live)

    def on_selection_changed(self) -> None:
        self.workbench.draw_scene(self.scene)
        self._update_specimen()
        self._refresh_ui()

    def _update_specimen(self) -> None:
        """Pedestal shows the selected 3D object, else the most recently added one."""
        sp = self.scene.current
        if sp is None or not sp.is_3d:
            sp = next((p for p in reversed(self.scene.polygons) if p.is_3d and p.visible), None)
        self.specimen.show(sp)

    def on_draft_changed(self) -> None:
        self.workbench.draw_draft(self.interaction.draft, None)
        self._refresh_ui()

    def begin_edit(self) -> None:
        if self.session is not None and not self.session.done:
            self._stop_session(keep_canvas=False)

    # ================================================================ shape actions
    def add_preset(self, name: str) -> None:
        spec = self.presets.get(name)
        if spec is None:
            return self.message(f"Unknown preset '{name}'", True)
        try:
            sp = self.scene.add_from_spec(spec)
        except (PolygonError, MeshError) as e:
            return self.message(f"Preset '{name}' is invalid: {e}", True)
        k = self.cfg.keys
        self.message(f"Added {sp.name} (3D mesh, {len(sp.mesh.faces)} faces). Shift-drag it to rotate in "
                     f"3D, {k.tilt_up} {k.tilt_down} tilt, Rotate spins." if sp.is_3d else
                     f"Added {sp.name}. Drag it to move, drag a corner to reshape.")
        self.on_scene_changed()

    def start_draw(self) -> None:
        if self.interaction.mode == "draw":
            return
        self.interaction.start_draw()
        self.workbench.draw_scene(self.scene, show_handles=False)
        self.message("Click on the board to place points. Click the first point or press Enter "
                     "to close. Backspace undoes, Esc cancels.")
        self._refresh_ui()

    def close_draft(self) -> None:
        it = self.interaction
        if it.mode != "draw":
            return
        try:
            sp = self.scene.add_from_pixels(it.draft, "Drawn", "drawn")
        except PolygonError as e:
            return self.message(f"Cannot close yet: {e}", True)
        it.stop_draw()
        self.message(f"Created {sp.name} ({len(sp.vertices)} vertices, {sp.kind()}).")
        self.on_scene_changed()

    def undo_point(self) -> None:
        if self.interaction.mode == "draw" and self.interaction.draft:
            self.interaction.draft.pop()
            self.on_draft_changed()

    def cancel_draft(self) -> None:
        if self.interaction.mode == "draw":
            self.interaction.stop_draw()
            self.message("Drawing cancelled.")
            self.on_scene_changed()

    def add_typed(self, value: str) -> bool:
        try:
            pts = parse_vertices_text(value)
            sp = self.scene.add_from_pixels(pts, "Typed", "typed")
        except PolygonError as e:
            self.message(f"Typed polygon rejected: {e}", True)
            return False
        self.message(f"Added {sp.name}: {len(sp.vertices)} vertices, {sp.kind()}.")
        self.on_scene_changed()
        return True

    def duplicate(self) -> None:
        if self.scene.duplicate():
            self.on_scene_changed()

    def delete_selected(self) -> None:
        if self.scene.current is not None:
            name = self.scene.current.name
            self.scene.remove()
            self.message(f"Deleted {name}.")
            self.on_scene_changed()

    def delete_index(self, i: int) -> None:
        if 0 <= i < len(self.scene.polygons):
            self.scene.select(i)
            self.delete_selected()

    def select_index(self, i: int) -> None:
        if 0 <= i < len(self.scene.polygons):
            self.scene.select(i)
            self.on_selection_changed()

    def toggle_visible(self, i: int) -> None:
        if 0 <= i < len(self.scene.polygons):
            sp = self.scene.polygons[i]
            sp.visible = not sp.visible
            self.on_scene_changed()

    def clear_scene(self) -> None:
        self.scene.clear()
        self.message("Scene cleared.")
        self.on_scene_changed()

    def select_next(self) -> None:
        self.scene.select_next()
        self.on_selection_changed()

    # ================================================================ transforms
    def _with_selected(self, fn) -> None:
        sp = self.scene.current
        if sp is None:
            return self.message("Select a polygon first (click it on the board or in the scene list).", True)
        fn(sp)
        self.on_scene_changed()

    def move(self, dx: float, dy: float) -> None:
        self._with_selected(lambda sp: (setattr(sp, "tx", sp.tx + dx), setattr(sp, "ty", sp.ty + dy)))

    def reset_position(self) -> None:
        self._with_selected(lambda sp: (setattr(sp, "tx", 0.0), setattr(sp, "ty", 0.0)))

    def rotate(self, deg: float) -> None:
        self._with_selected(lambda sp: setattr(sp, "rotation", (sp.rotation + deg) % 360))

    def scale(self, f: float) -> None:
        self._with_selected(lambda sp: (setattr(sp, "sx", sp.sx * f), setattr(sp, "sy", sp.sy * f)))

    def tilt(self, deg: float) -> None:
        sp = self.scene.current
        if sp is not None and not sp.is_3d:
            return self.message("Tilt applies to 3D objects - add one from the 3D presets.", True)
        self._with_selected(lambda sp: setattr(sp, "pitch", max(-89.0, min(89.0, sp.pitch + deg))))

    def toggle_depth_view(self) -> None:
        self.depth_view = not self.depth_view
        self.screen.show_texture(self.depth_texture if self.depth_view else self.texture, self.depth_view)
        self._dirty_tex = True
        self.message("Output display shows the Z-buffer (near = bright)." if self.depth_view
                     else "Output display shows the colour framebuffer.")

    def reset_transform(self) -> None:
        self._with_selected(lambda sp: sp.reset_transform())

    def bake_transform(self) -> None:
        self._with_selected(lambda sp: sp.bake(self.scene.width, self.scene.height))

    def set_color(self, color) -> None:
        sp = self.scene.current
        color = tuple(int(c) for c in color)
        if sp is not None and color != sp.color:  # sliders also fire when synced: ignore no-ops
            sp.color = color
            self.on_scene_changed(live=True)
            self.sidebar.sync()

    def toggle_snap(self) -> None:
        self.snap = not self.snap
        self.message(f"Snap to pixel grid {'on' if self.snap else 'off'}.")
        self._refresh_ui()

    def toggle_grid(self) -> None:
        self.show_grid = not self.show_grid
        self.workbench.set_grid_visible(self.show_grid)
        self._refresh_ui()

    def toggle_aet3d(self) -> None:
        self.aet3d_enabled = not self.aet3d_enabled
        if not self.aet3d_enabled:
            self.aet_viz.reset()
        else:
            self.focus_overview()
        self._show_current()
        self._refresh_ui()

    # ================================================================ rasterization
    def rasterize(self, selected_only: bool) -> None:
        polys = self.scene.pixel_polygons(only_selected=selected_only)
        if not polys:
            return self.message("Nothing to fill" + (" - select a polygon first." if selected_only else "."), True)
        self._stop_session(keep_canvas=True)
        if self.mode == "instant":
            n = render_instant(polys, self.fb)
            self._dirty_tex = True
            self.message(f"Vectorized render: {len(polys)} polygon(s), {n} pixels in one pass.")
            self._refresh_ui()
            return
        self.session = RasterSession(polys, self.fb)
        self.playing = True
        self._row_budget = 0.0
        self._dirty_tex = True
        self.message(f"Filling {len(polys)} polygon(s) with the scan-line algorithm. "
                     f"Space pauses, N steps.")
        self._refresh_ui()

    def toggle_play(self) -> None:
        if self.session is None or self.session.done:
            return self.rasterize(False)
        self.playing = not self.playing
        self.message("Paused - press Step to advance one at a time." if not self.playing else "Playing.")
        self._refresh_ui()

    def step_once(self) -> None:
        if self.session is None or self.session.done:
            if self.mode == "instant":
                self.set_mode("animated")
            self.rasterize(False)
        self.playing = False
        self._advance(1)

    def finish(self) -> None:
        if self.session is not None and not self.session.done:
            self._complete_pending()
            self.session.run_to_end()
            self._dirty_tex = True
            self._on_session_done()

    def reset_run(self) -> None:
        self._stop_session(keep_canvas=False)
        if not self.live_fill:
            self.fb.clear()
            self._dirty_tex = True
        self.message("Run reset.")
        self._refresh_ui()

    def clear_canvas(self) -> None:
        self._stop_session(keep_canvas=True)
        self.fb.clear()
        self._dirty_tex = True
        self._refresh_ui()

    def toggle_live(self) -> None:
        self.live_fill = not self.live_fill
        if not self.live_fill and self.session is None:
            self.fb.clear()
            self._dirty_tex = True
        self.on_scene_changed()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.message("Rasterizer: " + ("GET/AET scan-line, animated." if mode == "animated"
                                       else "vectorized NumPy, instant."))
        self._refresh_ui()

    def set_granularity(self, g: str) -> None:
        self.granularity = g
        self.message("Each step is one scan-line." if g == "row" else
                     "Each step is one of the six phases of a scan-line.")
        self._refresh_ui()

    def toggle_granularity(self) -> None:
        self.set_granularity("phase" if self.granularity == "row" else "row")

    def set_speed(self, v: float) -> None:
        self.rows_per_second = float(v)

    def set_resolution(self, w: int, h: int) -> None:
        if (w, h) == (self.fb.width, self.fb.height):
            return
        self._stop_session(keep_canvas=False)
        self.fb = Framebuffer(w, h, tuple(self.cfg.canvas.background))
        self.scene.set_resolution(w, h)
        self._setup_texture()
        self.workbench.build(w, h, self.uv_scale)
        self.screen.build(w, h, self.uv_scale)
        self.aet_viz.reposition()
        self.message(f"Canvas is now {w} x {h} pixels.")
        self.on_scene_changed()

    def _stop_session(self, keep_canvas: bool) -> None:
        self.session = None
        self.playing = False
        self._last_event = None
        self._pending = None
        self.phase = None
        self._prev_edges = {}
        self.scan_viz.clear()
        self.aet_viz.reset()
        if not keep_canvas and self.live_fill:
            render_instant(self.scene.pixel_polygons(), self.fb)
            self._dirty_tex = True

    # ---------------------------------------------------------------- stepping
    def _set_event(self, ev) -> None:
        if ev.first_row:
            self._prev_edges = {}
            self.aet_viz.reset()
        cur = {edge_key(e): e for e in ev.step.active_edges}
        self._added = set(cur) - set(self._prev_edges)
        self._removed = [e for k, e in self._prev_edges.items() if k not in cur]
        self._before_edges = list(self._prev_edges.values()) + [cur[k] for k in self._added]
        self._last_event = ev

    def _complete_pending(self) -> None:
        if self._pending is None:
            return
        if not self._pending_filled:
            self.session.fill(self._pending)
            self._dirty_tex = True
        self._prev_edges = {edge_key(e): e for e in self._pending.step.active_edges}
        self._pending = None

    def _advance_one(self) -> bool:
        s = self.session
        if self.granularity == "row":
            self._complete_pending()
            ev = s.step(fill=True)
            if ev is None:
                return False
            self._set_event(ev)
            self._prev_edges = {edge_key(e): e for e in ev.step.active_edges}
            self.phase = None
            self._dirty_tex = True
            return True
        if self._pending is None or self.phase is None or self.phase >= len(PHASES) - 1:
            self._complete_pending()
            ev = s.step(fill=False)
            if ev is None:
                return False
            self._set_event(ev)
            self._pending, self._pending_filled, self.phase = ev, False, 0
            return True
        self.phase += 1
        if self.phase == 4 and not self._pending_filled:  # pixels are written in the Fill phase
            s.fill(self._pending)
            self._pending_filled = True
            self._dirty_tex = True
        return True

    def _advance(self, units: int) -> None:
        if self.session is None:
            return
        for _ in range(units):
            if not self._advance_one():
                break
        if self.session.done:
            self._on_session_done()
        else:
            self._show_current()
            self._refresh_ui()

    def _show_current(self) -> None:
        ev = self._last_event
        if ev is None or self.session is None or self.session.done:
            return
        self.scan_viz.show(ev.step, self.phase, self._before_edges, self._added, self._removed)
        if self.aet3d_enabled:
            self.aet_viz.show(ev.step, ev.get_info, ev.polygon.name, ev.first_row)

    def _on_session_done(self) -> None:
        s = self.session
        self.playing = False
        self._pending = None
        self.phase = None
        self.scan_viz.clear()
        self.message(f"Done: {len(s.polygons)} polygon(s), {s.rows_done} scan-lines, "
                     f"{s.pixels_done} pixels filled.")
        self._refresh_ui()

    # ================================================================ files
    def save(self, path: str) -> None:
        try:
            p = self.scene.save(self._resolve(path))
            self.message(f"Saved {len(self.scene.polygons)} polygon(s) to {p}.")
        except OSError as e:
            self.message(f"Save failed: {e}", True)

    def load(self, path: str) -> None:
        try:
            errors = self.scene.load(self._resolve(path))
        except (OSError, ValueError, MeshError) as e:
            return self.message(f"Load failed: {e}", True)
        msg = f"Loaded {len(self.scene.polygons)} polygon(s)."
        if errors:
            msg += f" Skipped {len(errors)}: {errors[0]}"
        self.message(msg, bool(errors))
        self.on_scene_changed()

    @staticmethod
    def _resolve(path: str) -> Path:
        p = Path(path.strip()).expanduser()
        return p if p.is_absolute() else ROOT / p

    # ================================================================ camera views
    def focus_board(self) -> None:
        self.cam_ctl.focus(self.workbench.center_world(), self.workbench.normal_world(),
                           self.cfg.camera.board_view_distance)
        self.topbar.set_view("Board")

    def focus_screen(self) -> None:
        self.cam_ctl.focus(self.screen.center_world(), self.screen.normal_world(),
                           self.cfg.camera.screen_view_distance)
        self.topbar.set_view("Display")

    def focus_overview(self) -> None:
        c = self.cfg.camera
        self.cam_ctl.set_position(Point3(*c.overview_pos))
        self.camera.lookAt(Point3(*c.overview_look_at))
        self.topbar.set_view("Overview")

    # ================================================================ help overlay
    def toggle_help(self) -> None:
        if self.help_frame is not None:
            self.help_frame.destroy()
            self.help_frame = None
            return
        k, t, L = self.cfg.keys, self.theme, self.cfg.layout
        rows = [("Walk", f"{k.forward.upper()} {k.left.upper()} {k.back.upper()} {k.right.upper()}"
                         f"   {k.down.upper()}/{k.up.upper()} down/up   hold {k.fast} faster"),
                ("Look around", "hold the right mouse button and move"),
                ("Camera", f"{k.focus_board.upper()} board   {k.focus_screen.upper()} display   "
                           f"{k.view_overview.upper()} overview"),
                ("Select / move", "click a polygon, drag it; drag a corner to reshape"),
                ("Draw", f"Draw button, click points, {k.close_shape} or first point closes, "
                         f"{k.undo_point} undo, {k.cancel} cancel"),
                ("Transform", f"arrows move   {k.rotate_ccw} {k.rotate_cw} rotate   "
                              f"{k.scale_down} {k.scale_up} scale"),
                ("Animate", f"{k.rasterize_all.upper()} fill all   {k.play_pause} play/pause   "
                            f"{k.step.upper()} step   {k.finish.upper()} finish"),
                ("Step size", f"{k.toggle_granularity.upper()} switches row / phase"),
                ("3D objects", f"shift-drag rotates   {k.tilt_up} {k.tilt_down} tilt   Rotate spins   "
                               f"{k.toggle_depth_view.upper()} Z-buffer view"),
                ("Other", f"{k.next_polygon} next   {k.delete} delete   {k.toggle_snap.upper()} snap   "
                          f"{k.toggle_ui.upper()} hide panels   {k.toggle_help.upper()} help")]
        w = 1.5
        lh = L.text * 1.55
        h = len(rows) * lh + 0.2
        a = self.getAspectRatio()
        lw = L.left_width if self.panels_visible else 0
        rw = L.right_width if self.panels_visible else 0
        cx = -a + lw + (2 * a - lw - rw) / 2
        cz = (1 - L.top_height + (-1 + L.bottom_height)) / 2
        self.help_frame = panel(self.aspect2d, cx - w / 2, cz + h / 2, w, h, t["panel"], interactive=True)
        self.help_frame.reparentTo(self.aspect2d, 100)
        panel(self.help_frame, 0, 0, w, 0.006, t["accent"])
        text(self.help_frame, "CONTROLS", 0.04, -0.04, L.header_text, t["accent"])
        text(self.help_frame, "press ? or H to close", w - 0.04, -0.04, L.small_text, t["text_dim"], "right")
        for i, (label, desc) in enumerate(rows):
            z = -0.11 - i * lh
            text(self.help_frame, label, 0.04, z, L.small_text * 1.05, t["text_dim"])
            text(self.help_frame, desc, 0.36, z, L.small_text * 1.05, t["text"])

    # ================================================================ UI refresh
    def _state(self) -> str:
        if self.interaction.mode == "draw":
            return "DRAWING"
        if self.session is None:
            return "IDLE"
        if self.session.done:
            return "DONE"
        return "PLAYING" if self.playing else "PAUSED"

    def _refresh_ui(self, sync_sidebar: bool = True) -> None:
        if sync_sidebar:
            self.sidebar.sync()
        mode = "GET/AET  |  " + self.granularity if self.mode == "animated" else "Vectorized"
        self.topbar.update(self._state(), f"{self.fb.width} x {self.fb.height}", mode)

        s = self.session
        ev = self._last_event
        has_run = s is not None and not s.done
        if s is None:
            frac, cap = 0.0, "Press Fill all to start the scan-line animation"
        elif s.done:
            frac, cap = 1.0, f"Complete  |  {s.rows_done} scan-lines  |  {s.pixels_done} pixels"
        else:
            pname = f"{ev.polygon.name}  |  " if ev else ""
            row = f"row {ev.step.y}  |  " if ev else ""
            ph = f"phase {self.phase + 1}/6  |  " if self.phase is not None else ""
            frac = s.progress
            cap = (f"Polygon {s.index + 1}/{len(s.polygons)}  |  {pname}{row}{ph}"
                   f"{frac * 100:.0f}%")
        unit = "scan-lines per second" if self.granularity == "row" else "phases per second"
        self.playbar.update(self.playing, has_run, self.scene.polygons != [] or has_run, frac, cap, unit)
        self.inspector.update(self._inspector_data())

    def _inspector_data(self) -> dict:
        s, ev = self.session, self._last_event
        L = self.cfg.layout
        if s is None or ev is None or s.done and self.phase is None and not s.polygons:
            return self._idle_inspector()
        if s.done:
            d = self._idle_inspector()
            d["explain"] = (f"Finished. {len(s.polygons)} polygon(s) filled in {s.rows_done} "
                            f"scan-lines, {s.pixels_done} pixels written. Edit a shape or press "
                            f"Fill all to run again.")
            return d
        st, gi, phase = ev.step, ev.get_info, self.phase
        pairs = [(st.intersections[i], st.intersections[i + 1])
                 for i in range(0, len(st.intersections) - 1, 2)]
        k = len(st.active_edges)

        aet = []
        if phase == 0:
            src = self._before_edges
        elif phase == 1:
            src = st.active_edges + self._removed
        else:
            src = st.active_edges
        removed_keys = {edge_key(e) for e in self._removed}
        for e in src[:L.aet_rows]:
            key = edge_key(e)
            status = ("new" if key in self._added else "out" if key in removed_keys and phase in (1, None)
                      else "")
            x = e["x"] + (e["inv_slope"] if phase == 5 else 0)
            aet.append((f"{x:.2f}", str(e["y_max"]), f"{e['inv_slope']:+.3f}", status))

        xs = "  ".join(f"{x:.1f}" for x in st.intersections[:10]) or "none"
        spans = "  ".join(f"[{a},{b})" for a, b in st.spans[:6]) or "none"
        n_add, n_rem = len(self._added), len(self._removed)
        y = st.y
        if phase is None:
            explain = (f"Row {y}: {n_add} edge(s) entered and {n_rem} left the AET. The scan-line at "
                       f"y = {y}.5 crosses {k} edge(s) at x = {xs}. Pairing them fills "
                       f"{spans} ({st.pixels} px).")
        elif phase == 0:
            explain = (f"Row {y}: the GET bucket for y = {y} holds {n_add} edge(s); they move into the "
                       f"AET." if n_add else f"Row {y}: no GET bucket starts at y = {y}, so no edge "
                       f"enters the AET.")
        elif phase == 1:
            explain = (f"{n_rem} edge(s) reached y_max <= {y} and leave the AET." if n_rem else
                       f"No edge ends at y = {y}; the AET keeps its {k} edge(s).")
        elif phase == 2:
            explain = f"Sort the {k} active edge(s) by their current x so they can be paired left to right."
        elif phase == 3:
            explain = (f"The scan-line through pixel centres (y = {y}.5) crosses the polygon at "
                       f"x = {xs}.")
        elif phase == 4:
            pr = "  ".join(f"({a:.1f}, {b:.1f})" for a, b in pairs[:4])
            explain = (f"Even-odd rule: inside between {pr}. Pixels whose centre lies inside: "
                       f"{spans} -> {st.pixels} px written." if pairs else
                       "No pairs on this row, nothing to fill.")
        else:
            explain = (f"Every edge steps down one row: x += 1/m. Next scan-line: y = {y + 1}. "
                       f"Edges with y_max = {y + 1} will be removed there.")

        poly = ev.polygon
        if isinstance(poly, DepthPolygon):
            if ev.first_row and phase in (None, 0):
                explain = (f"New 3D face ({poly.name}): its vertices were rotated, perspective-projected "
                           f"and flat-shaded; now it is filled like any polygon. ") + explain
            if phase in (None, 4, 5):
                w = s.last_written
                explain += (f" Z-buffer: {w} of {st.pixels} px were nearer than what was already drawn"
                            + (" (the rest are hidden)." if w < st.pixels else "."))

        buckets = sorted(gi.buckets.items())
        nxt = next((b for b, _ in buckets if b >= y), None)
        get_rows = [(f"y = {b:<4}  {n} edge{'s' if n != 1 else ''}"
                     f"{'   <- now' if b == y else '   next' if b == nxt and b != y else ''}",
                     b == y or b == nxt) for b, n in buckets]
        if nxt is not None:
            idx = [b for b, _ in buckets].index(nxt)
            start = max(0, min(idx - 1, len(get_rows) - L.get_rows))
            get_rows = get_rows[start:start + L.get_rows]
        else:
            get_rows = get_rows[-L.get_rows:]
        return {"context": f"Polygon {s.index + 1}/{len(s.polygons)}  {ev.polygon.name}",
                "context_right": f"y = {y}", "swatch": ev.polygon.color,
                "phase": "all" if phase is None else phase, "explain": explain, "aet": aet,
                "xs": f"intersections   {xs}", "spans": f"spans   {spans}",
                "get": get_rows,
                "get_title": f"{gi.edges} edges, rows {gi.y_first}-{gi.y_last - 1}"}

    def _idle_inspector(self) -> dict:
        sp = self.scene.current
        d = {"context": "Idle", "context_right": "", "swatch": None, "phase": None,
             "aet": [], "aet_empty": "(the AET fills during a run)", "xs": "", "spans": "",
             "get": [], "get_title": ""}
        if sp is None:
            d["explain"] = ("Select or add a polygon. Fill all runs the scan-line algorithm on every "
                            "visible polygon; switch Animation step to Phase (Canvas tab) to see each "
                            "stage of a scan-line.")
            return d
        sc = self.scene
        polys = sp.to_polygons(sc.width, sc.height, sc.r3d, sc.face_order)
        get = GlobalEdgeTable(build_edges(polys[0].vertices)) if polys else GlobalEdgeTable([])
        d["context"] = sp.name
        d["swatch"] = sp.color
        if sp.is_3d:
            info = sp.info(sc.width, sc.height, sc.r3d)
            d["explain"] = (f"{sp.name}: {info['n_vertices']} vertices, {len(sp.mesh.faces)} faces. At this "
                            f"rotation {len(polys)} face(s) point at the camera; the rest are culled. "
                            f"Each visible face is projected, shaded and filled by the scan-line "
                            f"algorithm with a Z-buffer test. Shift-drag to rotate.")
            d["get_title"] = f"face 1 preview, {len(get)} edges" if len(get) else ""
        else:
            d["explain"] = (f"{sp.name} is {sp.kind()} with {len(sp.vertices)} vertices. Its "
                            f"{len(get)} non-horizontal edges are sorted into the GET below (horizontal "
                            f"edges are skipped). Press Fill all to start.")
            d["get_title"] = f"preview, {len(get)} edges" if len(get) else ""
        d["get"] = [(f"y = {y:<4}  {len(b)} edge{'s' if len(b) != 1 else ''}   x "
                     + ", ".join(f"{e.x_start:.1f}" for e in b[:3]), False)
                    for y, b in get.rows()[:self.cfg.layout.get_rows]]
        return d

    # ================================================================ frame loop
    def _update(self, task):
        dt = min(self.clock.getDt(), 0.1)
        self.cam_ctl.update(dt)
        self.interaction.update()
        if self.playing and self.session is not None:
            self._row_budget += dt * self.rows_per_second
            n = int(self._row_budget)
            if n:
                self._row_budget -= n
                self._advance(n)
        if self._dirty_tex:
            self._upload()
        return task.cont
