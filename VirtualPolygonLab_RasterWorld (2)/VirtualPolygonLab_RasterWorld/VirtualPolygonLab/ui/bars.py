"""Top bar (title, camera views, status) and bottom playback bar (controls, progress, speed)."""
from __future__ import annotations

from .widgets import Badge, Button, ProgressBar, Slider, Theme, panel, text


class TopBar:
    def __init__(self, app, theme: Theme):
        self.app, self.t = app, theme
        L = theme.L
        h = L.top_height
        self.h = h
        self.bg = panel(app.a2dTopLeft, 0, 0, 1, h, theme["panel"], interactive=True)
        self.line = panel(app.a2dTopLeft, 0, -h, 1, 0.003, theme["divider"])
        pad = L.padding

        text(app.a2dTopLeft, "VIRTUAL POLYGON LABORATORY", pad, -h * 0.2, L.title_text * 0.78,
             theme["text"])
        text(app.a2dTopLeft, "Scan-line polygon filling  |  Global & Active Edge Tables",
             pad, -h * 0.2 - L.title_text * 0.95, L.small_text, theme["text_dim"])

        bw, bh = 0.2, h * 0.5
        gap = L.gap * 0.5
        views = (("Board", app.focus_board), ("Display", app.focus_screen), ("Overview", app.focus_overview))
        x0 = -(len(views) * bw + (len(views) - 1) * gap) / 2
        text(app.a2dTopCenter, "CAMERA", x0 - L.gap * 1.5, -h / 2 + L.header_text * 0.5,
             L.header_text, theme["text_dim"], "right")
        self.view_buttons = {}
        for i, (label, cmd) in enumerate(views):
            self.view_buttons[label] = Button(theme, app.a2dTopCenter, label, x0 + i * (bw + gap),
                                              -(h - bh) / 2, bw, bh, cmd, scale=L.small_text * 1.1)

        right = app.a2dTopRight
        hb = 0.07
        Button(theme, right, "?", -pad - hb, -(h - bh) / 2, hb, bh, app.toggle_help)
        self.state = Badge(theme, right, -pad - hb - L.gap - 0.2, -(h - bh) / 2, 0.2, bh)
        self.canvas = Badge(theme, right, -pad - hb - 2 * L.gap - 0.42, -(h - bh) / 2, 0.22, bh)
        self.mode = Badge(theme, right, -pad - hb - 3 * L.gap - 0.72, -(h - bh) / 2, 0.30, bh)

    def relayout(self, aspect: float) -> None:
        self.bg["frameSize"] = (0, 2 * aspect, -self.h, 0)
        self.line["frameSize"] = (0, 2 * aspect, -0.003, 0)

    def set_view(self, name: str | None) -> None:
        for k, b in self.view_buttons.items():
            b.set_active(k == name)

    def update(self, state: str, canvas: str, mode: str) -> None:
        t = self.t
        colors = {"IDLE": (t["button"], t["text_dim"]), "DRAWING": (t["info"], None),
                  "PLAYING": (t["success"], None), "PAUSED": (t["accent"], None),
                  "DONE": (t["button_hover"], t["text"])}
        bg, fg = colors.get(state, (t["button"], t["text"]))
        self.state.set(state, bg, fg)
        self.canvas.set(canvas, t["button"], t["text"])
        self.mode.set(mode, t["button"], t["text"])


class PlaybackBar:
    def __init__(self, app, theme: Theme):
        self.app, self.t = app, theme
        L = theme.L
        h = L.bottom_height
        self.h = h
        pad = L.padding
        self.bg = panel(app.a2dBottomLeft, 0, h, 1, h, theme["panel"], interactive=True)
        self.line = panel(app.a2dBottomLeft, 0, h, 1, 0.003, theme["divider"])

        # left: status message
        text(app.a2dBottomLeft, "STATUS", pad, h - pad, L.header_text, theme["text_dim"])
        self.status = text(app.a2dBottomLeft, "", pad, h - pad - L.header_text * 1.6, L.small_text * 1.05,
                           theme["text"], wrap_width=L.left_width - 2 * pad)

        # centre: transport + progress
        c = app.a2dBottomCenter
        bh = L.row_height
        specs = [("Fill selected", lambda: app.rasterize(True), 0.25, "default"),
                 ("Fill all", lambda: app.rasterize(False), 0.2, "accent"),
                 (None, None, 0.04, None),
                 ("Reset", app.reset_run, 0.16, "default"),
                 ("Play", app.toggle_play, 0.2, "default"),
                 ("Step", app.step_once, 0.16, "default"),
                 ("Finish", app.finish, 0.17, "default")]
        gap = L.gap * 0.5
        total = sum(w for _, _, w, _ in specs) + gap * (len(specs) - 1)
        x = -total / 2
        z = h - pad * 0.8
        self.buttons = {}
        for label, cmd, w, style in specs:
            if label:
                self.buttons[label] = Button(theme, c, label, x, z, w, bh, cmd, style)
            x += w + gap
        self.progress = ProgressBar(theme, c, -total / 2, z - bh - L.gap * 1.2, total, bh * 0.18)
        self.total_w = total

        # right: speed
        r = app.a2dBottomRight
        sw = L.right_width - 2 * pad
        text(r, "SPEED", -L.right_width + pad, h - pad, L.header_text, theme["text_dim"])
        an = app.cfg.animation
        self.speed = Slider(theme, r, "", -L.right_width + pad, h - pad - L.header_text * 1.5, sw, bh,
                            (an.min_rows_per_second, an.max_rows_per_second), app.rows_per_second,
                            app.set_speed, fmt="{:.0f} / s", label_width=0.0, value_width=0.13)
        self.speed_unit = text(r, "", -L.right_width + pad, h - pad - L.header_text * 1.5 - bh,
                               L.small_text * 0.95, theme["text_dim"])

    def relayout(self, aspect: float) -> None:
        self.bg["frameSize"] = (0, 2 * aspect, -self.h, 0)
        self.line["frameSize"] = (0, 2 * aspect, -0.003, 0)

    def set_status(self, msg: str, error: bool) -> None:
        self.status.setText(msg)
        self.status.setFg(self.t["danger"] if error else self.t["text"])

    def update(self, playing: bool, has_run: bool, can_step: bool, fraction: float, caption: str,
               unit: str) -> None:
        self.buttons["Play"].set_text("Pause" if playing else "Play")
        self.buttons["Play"].set_active(playing)
        self.buttons["Finish"].set_enabled(has_run)
        self.buttons["Reset"].set_enabled(has_run)
        self.buttons["Step"].set_enabled(can_step)
        self.progress.set(fraction, caption)
        self.speed_unit.setText(unit)
