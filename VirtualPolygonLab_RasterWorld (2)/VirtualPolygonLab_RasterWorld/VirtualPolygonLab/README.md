# Virtual Polygon Laboratory

A CPU scan-line polygon rasterizer (GET + AET) plus an interactive 3D lab, built in Panda3D,
that animates the algorithm on any polygon (built-in presets or your own) and on real 3D
objects. 3D meshes are culled, shaded and perspective-projected, and every visible face is
filled by the same scan-line algorithm with a Z-buffer depth test.

- **Phase 1** — `graphics_engine/`: the rasterization engine (pure Python + NumPy).
- **Phase 2** — `virtual_lab/`, `visualization/`, `ui/`, `config/`: the 3D lab.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest              # 131 tests, including a headless run of the 3D lab
python main.py lab            # open the lab
```
If the window fails to open (some WSL / VM setups without GPU OpenGL), set
`"renderer": "software"` under `"window"` in `config/settings.json`.

## Defining your own polygons (5 ways)
| How | Where |
|---|---|
| **Draw it** | `Draw` button, click points on the board, `Enter` (or click the first point) to close |
| **Type it** | Text box under SHAPES: `10,20; 60,15; 40,55` in canvas pixels, then `Add typed` / Enter |
| **JSON file** | `Load` a scene file (see `user_polygons/example_scene.json`, pixel or normalized units) |
| **Command line** | `python main.py lab --polygon "10,10; 80,15; 40,60" --scene my.json` |
| **New preset** | Add an entry to `config/presets.json` (types: regular, star, star_polygon, rectangle, vertices, pixels) |

Any polygon works: convex, concave, or self-intersecting (filled with the even-odd rule).
Input is validated: fewer than 3 distinct points, all-collinear points and malformed text are
rejected with a message. Duplicate and straight-through points are cleaned automatically.

## 3D objects
Each 3D object goes through this pipeline, all on the CPU (`graphics_engine/mesh3d.py`):

```
mesh (vertices + faces) -> scale + rotate (yaw, pitch, roll) -> camera space (z + D)
  -> back-face culling (keep faces whose outward normal points at the camera)
  -> flat shading  (ambient + diffuse * max(0, n . L))
  -> perspective projection to canvas pixels
  -> each visible face = a 2D polygon -> GET / AET scan-line fill
  -> per pixel: Z-buffer test with 1/z = a*px + b*py + c (exact for planar faces)
```

- **3D presets** (page 2 of the preset gallery):
  - Cube, Pyramid, Prism, Cylinder, Octahedron, Icosahedron, Sphere
  - Torus (it overlaps itself, so the Z-buffer matters)
  - Star (extruded, with concave faces)
  - House (a custom mesh)
- **Your own 3D objects**:
  - `type: mesh` entries (vertices + faces) in `config/presets.json`
  - `mesh3d` items in a scene JSON (`user_polygons/example_3d.json`)
  - Wavefront `.obj` files (`Load`, or `--scene user_polygons/diamond.obj`)
  - extrusions of any 2D outline (`type: extrude`)
- **Controls (no new panels)**:
  - drag moves the object; Shift-drag rotates it (left/right = yaw, up/down = pitch)
  - the Rotate buttons spin it; `,` and `.` tilt it
  - Scale, colour, duplicate, save/load, Fill selected / all work exactly as for 2D shapes
  - Edit shows yaw / pitch and the projected vertex positions; Bake folds the rotation into the mesh
- **On the board**: a wireframe, with hidden edges faint. When filling, each face is one
  polygon in the queue ("Polygon 7/92 Torus 3D face 41"), so all six phases work per face.
  In the Fill phase the inspector reports how many pixels passed the Z-buffer test.
- **Faces are filled front to back** (`render3d.face_order`), so the depth test visibly rejects
  hidden pixels. Any order gives the same image, and a test checks that.
- **Z-buffer view**: `Z` switches the output display to the depth buffer (near = bright).
- **3D object pedestal**: to the right of the board (Overview camera), the selected object
  appears as a real lit model, turned exactly like the one being rasterized.
- **Settings**: camera distance, light, ambient/diffuse, culling and face order are in
  `config/settings.json` under `render3d`.

## The interface
```
+------------------------------------ top bar -------------------------------------+
| title                     camera: Board | Display | Overview      mode  canvas  state ? |
+-----------+-------------------------------------------------+--------------------+
| SIDEBAR   |                                                 | ALGORITHM          |
| Shapes    |              3D lab viewport                    | 6 phases (current  |
| Edit      |   (workbench = framebuffer, output display,     |   one highlighted) |
| Canvas    |    optional 3D AET table)                       | explanation        |
|           |                                                 | Active Edge Table  |
|           |                                                 | Global Edge Table  |
|           |                                                 | legend             |
+-----------+-------------------------------------------------+--------------------+
| status    |  Fill selected  Fill all  Reset Play Step Finish |   speed            |
|           |  =============== progress ====================  |                    |
+----------------------------------------------------------------------------------+
```
- **Shapes tab**:
  - preset gallery (one click adds a shape)
  - Draw on the board, then Close / Undo / Cancel
  - type points in canvas pixels
  - scene list: click to select, hide/show, delete
- **Edit tab**: selected polygon:
  - position pad, rotate and scale steppers, reset / bake
  - RGB sliders with a palette
  - vertex list in pixels
- **Canvas tab**:
  - resolution (32x24 to 480x320) and rasterizer (GET/AET animated or vectorized instant)
  - animation step (Row or Phase)
  - toggles for live fill, pixel grid, snap to grid and the 3D AET table
  - save/load and the controls help
- The 3D view has its own display region between the panels, so panels never cover it.
  `U` hides the side panels and the view grows to full width.

## Watching the algorithm work
Set **Animation step** to **Phase** (Canvas tab, or press `P`). Each step then shows one stage of
the current scan-line, on the board and in the inspector:

| Phase | On the board | In the inspector |
|---|---|---|
| 1 GET -> AET | new edges glow green | "the GET bucket for y = 26 holds 2 edges..." |
| 2 Remove | finished edges flash red | edges marked `out` in the AET |
| 3 Sort | AET edges numbered left to right | AET listed in x order |
| 4 Intersect | diamonds and x values on the beam | crossing x values |
| 5 Fill | the spans light up and the pixels are written | even-odd pairs, spans, pixel count |
| 6 Advance | blue ghost markers on the next row (x += 1/m) | AET x values for the next row |

In **Row** mode each step is a whole scan-line, with everything shown at once. A caption under
the board names the row and phase, and the progress bar shows the polygon, row and percent done.

## Controls (all keys configurable in `config/settings.json`)
| Action | Default |
|---|---|
| Walk / up-down / faster | `W A S D`, `Q`/`E`, hold `Shift` |
| Look around | hold right mouse button |
| Camera: board / display / overview | `F` / `G` / `O` (or the top-bar buttons) |
| Select / move / reshape | click a polygon / drag it / drag a vertex handle |
| Move, rotate, scale selected | arrow keys, `[` `]`, `-` `=` |
| Fill all / play-pause / step / finish | `R` / `Space` / `N` / `M` |
| Row or phase stepping | `P` |
| Next polygon / delete / snap to grid | `Tab` / `Delete` / `X` |
| Rotate a 3D object / tilt it | Shift-drag on it / `,` `.` |
| Z-buffer on the output display | `Z` |
| Hide panels / help | `U` / `H` or `?` |

## Three I's of VR
- **Immersion**: a first-person 3D room with perspective, lighting and depth; you walk up to
  the board and the display.
- **Interaction**: mouse-ray picking on the board:
  - drawing, selecting, dragging and reshaping polygons
  - transform and colour controls
  - play / pause / step control of the algorithm
- **Imagination**: abstract algorithm state becomes spatial objects — the scan-line beam,
  intersection markers, glowing active edges, the floating AET table and lit pixel spans.

## Project structure
```
main.py                      CLI: lab | demo | trace | steps | render | bench
config/
  settings.json              every size, colour, key, speed, resolution; "theme" = UI colours,
                             "layout" = panel sizes and row heights
  presets.json               preset shapes (normalized, resolution independent)
graphics_engine/             Phase 1 engine
  polygon.py transformations.py edge_table.py scanline.py
  framebuffer.py clipping.py rasterizer.py
  polygon_io.py              parse typed input, validate, classify, build shapes from specs
  mesh3d.py                  3D meshes: builders, OBJ import, rotate / cull / shade / project, depth planes
  session.py                 RasterSession: step / finish / run over a queue of polygons
virtual_lab/
  config.py                  loads settings.json / presets.json
  scene_model.py             polygons in normalized coords + transform, select, hit-test, save/load
  app.py                     LabApp: wires everything, all user actions, frame loop
  environment.py             room, floor grid, walls, lights
  camera.py                  first-person navigation
  workbench.py               board = framebuffer texture, outlines, handles, draft, mouse-ray picking
  virtual_screen.py          output wall display (colour or Z-buffer)
  specimen.py                selected 3D object as a lit model on a pedestal (ear-clipping triangulation)
  interaction.py             mouse (select / drag / draw) and keyboard shortcuts
  geometry.py                procedural quads, boxes, lines, 3D text (no model files)
visualization/
  scanline_visualizer.py     beam, edges, intersections, spans, next-row ghosts (per phase)
  aet_visualizer.py          optional 3D Active Edge Table
  algorithm_panel.py         inspector: phases, explanation, AET, GET, legend
ui/
  widgets.py                 themed toolkit: Button, Segmented, Entry, Slider, ProgressBar, Badge
  sidebar.py                 Shapes / Edit / Canvas tabs
  bars.py                    top bar and playback bar
user_polygons/               your saved scenes (+ example_scene.json)
tests/                       engine, polygon_io, scene_model, session, headless lab
```

## Phase 1 commands (still available)
```bash
python main.py demo | trace --shape star | steps --shape concave | bench
python main.py trace --vertices "5,2;2,18;20,15;12,10" --width 24 --height 20
```

## VR world (`vr_world/`)
`world.html` is the first-person Raster World (click to enter); `index.html` is Photo World (any photo to a walkable 3D scene); `valley.html` is ScanLine Valley, described below.
Run `python -m http.server 8000 -d vr_world`, open http://localhost:8000 (needs internet for Three.js).
The scan-line method (GET, AET, even-odd) is rewritten in JavaScript here and drives three machines:
farm spray drone, flood search boat, 3D printer.

| I | Implemented as |
|---|---|
| Immersion | WebXR headset view, side-by-side stereo, 3D positional motor sound, haptics, shadows and fog |
| Interaction | draw zones by pointing, run machines, spray by hand, walk or fly; crops grow and people appear |
| Imagination | sweep line, active edges and crossing pillars in the world; giant view; slow or fast time |

VR controls: trigger = corner, squeeze = run, left stick = walk, right stick = turn,
X = algorithm vision, Y = clear, A = giant view, B (hold) = hand spray.
