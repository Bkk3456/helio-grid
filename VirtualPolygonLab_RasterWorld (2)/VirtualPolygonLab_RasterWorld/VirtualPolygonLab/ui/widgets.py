"""Small themed widget toolkit on top of DirectGUI.

Every colour and size comes from the "theme" and "layout" sections of
settings.json. Coordinates: (x, z) is the TOP-LEFT corner of a widget in its
parent's space; x grows right, z grows up (so rows go to more negative z).
"""
from __future__ import annotations

from direct.gui import DirectGuiGlobals as DGG
from direct.gui.DirectGui import DirectButton, DirectEntry, DirectFrame, DirectSlider
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import TextNode

ALIGN = {"left": TextNode.ALeft, "center": TextNode.ACenter, "right": TextNode.ARight}


class Theme:
    def __init__(self, cfg):
        self.c = {k: tuple(v) for k, v in cfg.theme.raw().items()}
        self.L = cfg.layout

    def __getitem__(self, key: str) -> tuple:
        return self.c[key]


# ------------------------------------------------------------------ primitives
def panel(parent, x, z, w, h, color, interactive: bool = False) -> DirectFrame:
    return DirectFrame(parent=parent, frameColor=color, frameSize=(0, w, -h, 0), pos=(x, 0, z),
                       state=DGG.NORMAL if interactive else DGG.DISABLED)


def text(parent, s: str, x: float, z: float, scale: float, fg, align: str = "left",
         wrap_width: float | None = None) -> OnscreenText:
    """z is the TOP of the text line (converted to a baseline internally)."""
    return OnscreenText(parent=parent, text=s, pos=(x, z - scale * 0.8), scale=scale, fg=fg,
                        align=ALIGN[align], mayChange=True,
                        wordwrap=(wrap_width / scale) if wrap_width else None)


def divider(parent, theme: Theme, x, z, w) -> DirectFrame:
    return panel(parent, x, z, w, 0.003, theme["divider"])


def section(parent, theme: Theme, label: str, x, z, w) -> float:
    """Section header with an accent tick and a hairline; returns the z below it."""
    L = theme.L
    panel(parent, x, z - 0.004, 0.006, L.header_text * 1.05, theme["accent"])
    text(parent, label.upper(), x + 0.018, z, L.header_text, theme["text_dim"])
    divider(parent, theme, x, z - L.header_text * 1.45, w)
    return z - L.header_text * 1.45 - L.gap * 1.2


# ------------------------------------------------------------------ button
class Button:
    STYLES = ("default", "accent", "ghost", "danger")

    def __init__(self, theme: Theme, parent, label: str, x, z, w, h, command=None,
                 style: str = "default", scale: float | None = None, align: str = "center"):
        self.t = theme
        self.style = style
        self.active = False
        self.enabled = True
        ts = scale or theme.L.text
        pad = theme.L.padding * 0.6
        tx = {"left": pad, "center": w / 2, "right": w - pad}[align]
        self.btn = DirectButton(parent=parent, text=label, text_scale=ts, text_align=ALIGN[align],
                                text_pos=(tx, -h / 2 - ts * 0.33), frameSize=(0, w, -h, 0),
                                pos=(x, 0, z), relief=DGG.FLAT, pressEffect=0,
                                command=command or (lambda: None), clickSound=None,
                                rolloverSound=None)
        self._apply()

    def _apply(self) -> None:
        t = self.t
        if self.style == "accent" or self.active:
            base, hover, press, fg = t["accent"], t["accent_hover"], t["accent_hover"], t["accent_text"]
        elif self.style == "ghost":
            base, hover, press, fg = (0, 0, 0, 0), t["button"], t["button_hover"], t["text_dim"]
        elif self.style == "danger":
            base, hover, press, fg = t["button"], t["danger"], t["danger"], t["text"]
        else:
            base, hover, press, fg = t["button"], t["button_hover"], t["button_press"], t["text"]
        if not self.enabled:
            base = hover = press = t["button_disabled"]
            fg = t["text_dim"]
        self.btn["frameColor"] = (base, press, hover, t["button_disabled"])
        self.btn["text_fg"] = fg

    def set_active(self, active: bool) -> None:
        if active != self.active:
            self.active = active
            self._apply()

    def set_enabled(self, enabled: bool) -> None:
        if enabled != self.enabled:
            self.enabled = enabled
            self.btn["state"] = DGG.NORMAL if enabled else DGG.DISABLED
            self._apply()

    def set_text(self, s: str) -> None:
        if self.btn["text"] != s:
            self.btn["text"] = s

    def show(self) -> None:
        self.btn.show()

    def hide(self) -> None:
        self.btn.hide()


class Segmented:
    """A row (or grid) of mutually exclusive buttons."""

    def __init__(self, theme: Theme, parent, options: list[str], x, z, w, h, on_select,
                 selected: str | None = None, columns: int | None = None, scale=None):
        self.on_select = on_select
        cols = columns or len(options)
        gap = theme.L.gap * 0.5
        bw = (w - gap * (cols - 1)) / cols
        self.buttons: dict[str, Button] = {}
        for i, opt in enumerate(options):
            r, c = divmod(i, cols)
            self.buttons[opt] = Button(theme, parent, opt, x + c * (bw + gap), z - r * (h + gap), bw, h,
                                       command=lambda o=opt: self.select(o, notify=True), scale=scale)
        self.rows = (len(options) + cols - 1) // cols
        self.height = self.rows * h + (self.rows - 1) * gap
        self.value = None
        if selected is not None:
            self.select(selected)

    def select(self, opt: str, notify: bool = False) -> None:
        self.value = opt
        for k, b in self.buttons.items():
            b.set_active(k == opt)
        if notify:
            self.on_select(opt)


# ------------------------------------------------------------------ entry
class Entry:
    def __init__(self, theme: Theme, parent, x, z, w, h, placeholder: str, on_enter=None,
                 on_focus=None, initial: str = ""):
        L = theme.L
        ts = L.text * 0.92
        pad = L.padding * 0.5
        base_z = z - h / 2 - ts * 0.33
        self.on_focus = on_focus
        self.entry = DirectEntry(
            parent=parent, scale=ts, width=(w - 2 * pad) / ts, pos=(x + pad, 0, base_z),
            initialText=initial, numLines=1, focus=0, text_fg=theme["text"],
            frameColor=theme["entry_bg"], relief=DGG.FLAT,
            frameSize=(-pad / ts, (w - pad) / ts, (-h / 2 + ts * 0.33) / ts, (h / 2 + ts * 0.33) / ts),
            command=self._enter if on_enter else None,
            focusInCommand=self._focus, focusInExtraArgs=[True],
            focusOutCommand=self._focus, focusOutExtraArgs=[False])
        self.on_enter = on_enter
        self.placeholder = OnscreenText(parent=parent, text=placeholder, pos=(x + pad, base_z),
                                        scale=ts, fg=theme["text_dim"], align=TextNode.ALeft,
                                        mayChange=True)
        self._update_placeholder(False)

    def _enter(self, value: str) -> None:
        self.on_enter(value)

    def _focus(self, focused: bool) -> None:
        self._update_placeholder(focused)
        if self.on_focus:
            self.on_focus(focused)

    def _update_placeholder(self, focused: bool) -> None:
        if focused or self.get():
            self.placeholder.hide()
        else:
            self.placeholder.show()

    def get(self) -> str:
        return self.entry.get()

    def set(self, value: str) -> None:
        self.entry.enterText(value)
        self._update_placeholder(bool(self.entry["focus"]))

    def unfocus(self) -> None:
        if self.entry["focus"]:
            self.entry["focus"] = 0
        self._update_placeholder(False)


# ------------------------------------------------------------------ slider
class Slider:
    def __init__(self, theme: Theme, parent, label: str, x, z, w, h, rng, value, on_change,
                 fmt: str = "{:.0f}", label_width: float = 0.10, value_width: float = 0.09):
        L = theme.L
        self.fmt = fmt
        self.on_change = on_change
        self._silent = False
        ts = L.small_text
        text(parent, label, x, z - h / 2 + ts * 0.55, ts, theme["text_dim"])
        sw = w - label_width - value_width
        th = h * 0.16
        self.slider = DirectSlider(parent=parent, range=rng, value=value,
                                   pageSize=(rng[1] - rng[0]) / 20,
                                   frameSize=(0, sw, -th, th), pos=(x + label_width, 0, z - h / 2),
                                   frameColor=theme["slider_track"], relief=DGG.FLAT,
                                   thumb_frameSize=(-h * 0.14, h * 0.14, -h * 0.32, h * 0.32),
                                   thumb_frameColor=theme["accent"], thumb_relief=DGG.FLAT,
                                   command=self._changed)
        self.value_text = text(parent, fmt.format(value), x + w, z - h / 2 + ts * 0.55, ts,
                               theme["text"], align="right")

    def _changed(self) -> None:
        v = self.slider["value"]
        self.value_text.setText(self.fmt.format(v))
        if not self._silent:
            self.on_change(v)

    def set(self, value: float) -> None:
        self._silent = True
        try:
            self.slider["value"] = value
            self.value_text.setText(self.fmt.format(value))
        finally:
            self._silent = False

    @property
    def value(self) -> float:
        return self.slider["value"]


# ------------------------------------------------------------------ progress
class ProgressBar:
    def __init__(self, theme: Theme, parent, x, z, w, h):
        self.w, self.h = w, h
        self.bg = panel(parent, x, z, w, h, theme["entry_bg"])
        self.fill = panel(parent, x, z, 0.0001, h, theme["accent"])
        self.label = text(parent, "", x + w / 2, z - h - theme.L.gap * 0.6,
                          theme.L.small_text, theme["text_dim"], align="center")

    def set(self, fraction: float, caption: str) -> None:
        f = max(0.0, min(1.0, fraction))
        self.fill["frameSize"] = (0, max(self.w * f, 0.0001), -self.h, 0)
        self.label.setText(caption)


class Badge:
    """Small rounded-looking status chip: coloured frame with centred text."""

    def __init__(self, theme: Theme, parent, x, z, w, h):
        self.t = theme
        self.frame = panel(parent, x, z, w, h, theme["button"])
        self.label = text(parent, "", x + w / 2, z - h / 2 + theme.L.small_text * 0.5,
                          theme.L.small_text, theme["text"], align="center")

    def set(self, label: str, color, fg=None) -> None:
        self.frame["frameColor"] = color
        self.label.setText(label)
        self.label.setFg(fg or self.t["accent_text"])
