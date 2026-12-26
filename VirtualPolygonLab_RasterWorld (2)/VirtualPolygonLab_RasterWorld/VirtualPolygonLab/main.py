"""Command-line driver.

  python main.py lab                        open the 3D Virtual Polygon Laboratory (Phase 2)
  python main.py lab --scene user_polygons/my_scene.json --polygon "10,10; 80,15; 40,60"
  python main.py demo                       render a multi-polygon scene -> output/scene.png
  python main.py trace --shape triangle     print GET + per-scan-line AET table + ASCII result
  python main.py steps --shape star         save one PNG frame per scan-line -> output/steps/
  python main.py bench                      time scan-line vs vectorized and check they match

Shape options (trace / steps / render):
  --shape triangle|rectangle|pentagon|hexagon|star|concave
  --vertices "x,y;x,y;x,y"   custom polygon (overrides --shape)
  --translate TX TY   --rotate DEG   --scale S   --color R G B
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from graphics_engine import (Framebuffer, GlobalEdgeTable, Polygon, build_edges, rasterize,
                             rasterize_vectorized, render_scene, scanline_steps)

OUT = Path("output")


# ---------------------------------------------------------------- shapes
def make_shape(name: str, w: int, h: int) -> Polygon:
    cx, cy, r = w / 2, h / 2, min(w, h) * 0.4
    if name == "triangle":
        return Polygon.triangle((cx, cy - r), (cx - r, cy + r * 0.8), (cx + r, cy + r * 0.8))
    if name == "rectangle":
        return Polygon.rectangle(cx - r, cy - r * 0.6, 2 * r, 1.2 * r)
    if name == "pentagon":
        return Polygon.regular(5, cx, cy, r)
    if name == "hexagon":
        return Polygon.regular(6, cx, cy, r, color=(180, 80, 255))
    if name == "star":
        return Polygon.star(cx, cy, r, r * 0.45)
    if name == "concave":  # U / horseshoe shape
        s = r
        pts = [(cx - s, cy - s), (cx - s / 3, cy - s), (cx - s / 3, cy + s / 3),
               (cx + s / 3, cy + s / 3), (cx + s / 3, cy - s), (cx + s, cy - s),
               (cx + s, cy + s), (cx - s, cy + s)]
        return Polygon(pts, (255, 100, 160), "concave")
    raise SystemExit(f"unknown shape {name!r}")


def parse_vertices(text: str) -> list[tuple[float, float]]:
    return [tuple(float(c) for c in p.split(",")) for p in text.split(";") if p.strip()]


def build_polygon(args, w: int, h: int) -> Polygon:
    poly = (Polygon(parse_vertices(args.vertices), name="custom") if args.vertices
            else make_shape(args.shape, w, h))
    if args.color:
        poly = poly.with_color(tuple(args.color))
    if args.scale != 1.0:
        poly = poly.scale(args.scale)
    if args.rotate:
        poly = poly.rotate(args.rotate)
    if args.translate:
        poly = poly.translate(*args.translate)
    return poly


# ---------------------------------------------------------------- commands
def cmd_demo(args) -> None:
    W, H = 800, 600
    fb = Framebuffer(W, H, background=(18, 18, 28))
    scene = [
        Polygon.triangle((200, 100), (100, 300), (300, 300), color=(255, 0, 0)),     # spec example
        Polygon.rectangle(380, 80, 220, 140, color=(0, 160, 255)).rotate(20),
        Polygon.regular(5, 680, 220, 90, color=(0, 200, 100)),
        Polygon.star(200, 450, 120, 50, color=(255, 200, 0)),
        Polygon.regular(6, 470, 430, 80, color=(180, 80, 255)).scale(1.4, 0.8),
        make_shape("concave", 160, 160).with_color((255, 100, 160)).translate(580, 360),
        Polygon.triangle((0, 560), (-100, 640), (120, 620), color=(255, 255, 255)),  # partly off-screen
    ]
    t = time.perf_counter()
    stats = render_scene(scene, fb, method=args.method)
    ms = (time.perf_counter() - t) * 1000
    path = fb.save_png(OUT / "scene.png")
    print(f"{'polygon':<10} {'edges':>5} {'rows':>5} {'spans':>6} {'pixels':>7}")
    for p, s in zip(scene, stats):
        print(f"{p.name:<10} {s.edges:>5} {s.scanlines:>5} {s.spans:>6} {s.pixels:>7}")
    print(f"\n{args.method} render: {ms:.1f} ms  ->  {path}")


def cmd_trace(args) -> None:
    W, H = args.width, args.height
    poly = build_polygon(args, W, H)
    print(poly, "\n")
    print("GLOBAL EDGE TABLE  (bucket = first scan-line)")
    print(f"{'y':>4} | {'x_start':>8} {'y_max':>6} {'1/m':>8}   edge")
    for y, bucket in GlobalEdgeTable(build_edges(poly.vertices)).rows():
        for e in bucket:
            print(f"{y:>4} | {e.x_start:>8.2f} {e.y_end:>6} {e.inv_slope:>8.3f}   "
                  f"({e.p0[0]:.1f},{e.p0[1]:.1f})->({e.p1[0]:.1f},{e.p1[1]:.1f})")

    print("\nSCAN-LINE TRACE")
    print(f"{'y':>4} | {'+':>2} {'-':>2} | {'AET (x, y_max)':<38} | spans")
    fb = Framebuffer(W, H)
    for st in scanline_steps(poly, W, H):
        aet = " ".join(f"({e['x']:.1f},{e['y_max']})" for e in st.active_edges)
        spans = " ".join(f"[{a},{b})" for a, b in st.spans)
        print(f"{st.y:>4} | {st.added:>2} {st.removed:>2} | {aet:<38} | {spans}")
        for a, b in st.spans:
            fb.fill_span(st.y, a, b, poly.color)
    print("\nRESULT")
    print(fb.to_ascii())


def cmd_steps(args) -> None:
    W, H = args.width, args.height
    poly = build_polygon(args, W, H)
    out = OUT / "steps"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        f.unlink()
    fb = Framebuffer(W, H, background=(18, 18, 28))
    n = 0
    for st in scanline_steps(poly, W, H):
        for a, b in st.spans:
            fb.fill_span(st.y, a, b, poly.color)
        frame = fb.copy()
        frame.pixels[st.y, :] = np.maximum(frame.pixels[st.y, :], (60, 60, 60))  # scan-line beam
        for x in st.intersections:                                               # intersections
            frame.set_pixel(int(np.floor(x)), st.y, (255, 255, 255))
        frame.save_png(out / f"step_{st.y:04d}.png", scale=args.pixel)
        n += 1
    fb.save_png(OUT / "steps_final.png", scale=args.pixel)
    print(f"saved {n} frames to {out}/ and final image to {OUT / 'steps_final.png'}")


def cmd_render(args) -> None:
    W, H = args.width, args.height
    poly = build_polygon(args, W, H)
    fb = Framebuffer(W, H, background=(18, 18, 28))
    fn = rasterize if args.method == "scanline" else rasterize_vectorized
    s = fn(poly, fb, clip=args.clip)
    path = fb.save_png(OUT / f"{poly.name}.png", scale=args.pixel)
    print(f"{poly.name}: edges={s.edges} rows={s.scanlines} spans={s.spans} pixels={s.pixels} -> {path}")


def cmd_bench(args) -> None:
    W, H = 800, 600
    shapes = {
        "triangle": Polygon.triangle((400, 20), (20, 580), (780, 580)),
        "star(20)": Polygon.star(400, 300, 290, 120, points=20),
        "64-gon": Polygon.regular(64, 400, 300, 290),
    }
    print(f"{'shape':<10} {'scanline ms':>12} {'vectorized ms':>14} {'speedup':>8}  identical")
    for name, poly in shapes.items():
        times = {}
        bufs = {}
        for label, fn in (("s", rasterize), ("v", rasterize_vectorized)):
            best = float("inf")
            for _ in range(args.repeat):
                fb = Framebuffer(W, H)
                t = time.perf_counter()
                fn(poly, fb)
                best = min(best, time.perf_counter() - t)
            times[label], bufs[label] = best * 1000, fb
        same = np.array_equal(bufs["s"].pixels, bufs["v"].pixels)
        print(f"{name:<10} {times['s']:>12.2f} {times['v']:>14.2f} "
              f"{times['s'] / times['v']:>7.1f}x  {same}")


def cmd_lab(args) -> None:
    from panda3d.core import loadPrcFileData

    from virtual_lab.config import load_settings

    cfg = load_settings(args.config)
    w, h = cfg.window.size
    prc = [f"window-title {cfg.window.title}", f"win-size {w} {h}", "sync-video 1",
           "audio-library-name null", "show-frame-rate-meter 0"]
    if args.screenshot:
        prc += ["window-type offscreen", "load-display p3tinydisplay"]
    elif cfg.window.get("renderer", "default") == "software":
        prc += ["load-display p3tinydisplay"]
    loadPrcFileData("", "\n".join(prc))

    from virtual_lab.app import LabApp

    app = LabApp(cfg, scene_file=args.scene, extra_polygons=args.polygon)
    if args.screenshot:
        if args.animate:
            app.rasterize(False)
        for _ in range(args.frames):
            app.taskMgr.step()
        app.win.saveScreenshot(args.screenshot)
        print(f"saved {args.screenshot}")
        return
    app.run()


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Virtual Polygon Lab - Phase 1 rasterization engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def shape_opts(p, w, h, pixel):
        p.add_argument("--shape", default="triangle",
                       choices=["triangle", "rectangle", "pentagon", "hexagon", "star", "concave"])
        p.add_argument("--vertices", help='custom polygon, e.g. "5,2;2,18;20,15"')
        p.add_argument("--translate", nargs=2, type=float, metavar=("TX", "TY"))
        p.add_argument("--rotate", type=float, default=0.0, metavar="DEG")
        p.add_argument("--scale", type=float, default=1.0)
        p.add_argument("--color", nargs=3, type=int, metavar=("R", "G", "B"))
        p.add_argument("--width", type=int, default=w)
        p.add_argument("--height", type=int, default=h)
        p.add_argument("--pixel", type=int, default=pixel, help="upscale factor for saved PNGs")

    p = sub.add_parser("demo"); p.set_defaults(fn=cmd_demo)
    p.add_argument("--method", choices=["scanline", "vectorized"], default="scanline")

    p = sub.add_parser("trace"); p.set_defaults(fn=cmd_trace); shape_opts(p, 40, 24, 1)
    p = sub.add_parser("steps"); p.set_defaults(fn=cmd_steps); shape_opts(p, 64, 48, 10)
    p = sub.add_parser("render"); p.set_defaults(fn=cmd_render); shape_opts(p, 800, 600, 1)
    p.add_argument("--method", choices=["scanline", "vectorized"], default="scanline")
    p.add_argument("--clip", action="store_true", help="Sutherland-Hodgman clip before filling")

    p = sub.add_parser("lab"); p.set_defaults(fn=cmd_lab)
    p.add_argument("--config", help="settings.json path (default: config/settings.json)")
    p.add_argument("--scene", help="load polygons from a JSON scene file")
    p.add_argument("--polygon", action="append", default=[],
                   help='add a polygon in canvas pixels, e.g. "10,10; 80,15; 40,60" (repeatable)')
    p.add_argument("--screenshot", help="render offscreen and save a PNG instead of opening a window")
    p.add_argument("--frames", type=int, default=5, help="frames to run before the screenshot")
    p.add_argument("--animate", action="store_true", help="start the animation before the screenshot")

    p = sub.add_parser("bench"); p.set_defaults(fn=cmd_bench)
    p.add_argument("--repeat", type=int, default=5)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
