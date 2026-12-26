# Virtual Polygon Laboratory

Virtual Polygon Laboratory is an interactive graphics application for learning how polygon rasterization works. It combines a Python scan-line rasterizer with a 3D virtual lab where you can draw, transform, and animate polygons—and explore how 3D meshes are rendered.

The rasterization engine builds a **Global Edge Table (GET)** and **Active Edge Table (AET)** to fill polygons using the even-odd rule. In the lab, you can step through the algorithm and see its edges, intersections, and filled spans as they are processed.

## Features

- Rasterize convex, concave, and self-intersecting polygons.
- Animate scan-line rasterization row by row or phase by phase.
- Draw polygons in the lab, enter their vertices, or load a scene.
- Explore preset 2D shapes and 3D objects.
- Transform, recolor, duplicate, save, and load shapes.
- Render 3D meshes on the CPU with back-face culling, flat shading, perspective projection, and Z-buffer depth testing.
- Compare the scan-line and vectorized rasterizers.
- Run the graphics engine tests with pytest.

## Requirements

- Python 3.10 or newer
- Packages listed in `requirements.txt`

## Installation

From the project directory, create and activate a virtual environment, then install the dependencies.

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the application

Launch the interactive 3D laboratory:

```bash
python main.py lab
```

If the application window does not open in your environment, set `"renderer": "software"` in the `"window"` section of `config/settings.json`, then try again.

Run the test suite:

```bash
python -m pytest
```

## Use the command-line tools

Render a demo scene:

```bash
python main.py demo
```

Print the GET and scan-line trace for a preset shape:

```bash
python main.py trace --shape star
```

Trace a polygon defined by vertices:

```bash
python main.py trace --vertices "5,2; 2,18; 20,15; 12,10" --width 24 --height 20
```

Save an image of a polygon:

```bash
python main.py render --shape concave
```

Create one image per scan line:

```bash
python main.py steps --shape triangle
```

Compare the scan-line and vectorized rasterizers:

```bash
python main.py bench
```

Generated images and frames are saved in the `output/` directory.

## Create and load polygons

In the lab, you can:

- Choose a shape from the preset gallery.
- Draw on the board by clicking points; press **Enter** to close the polygon.
- Type canvas-pixel coordinates, for example: `10,20; 60,15; 40,55`.
- Load a scene from a JSON file.
- Add polygons from the command line:

```bash
python main.py lab --polygon "10,10; 80,15; 40,60"
```

Load a scene and add a polygon:

```bash
python main.py lab --scene user_polygons/example_scene.json --polygon "10,10; 80,15; 40,60"
```

Polygons need at least three distinct, non-collinear points. Duplicate and straight-through points are cleaned automatically; invalid input is reported.

## Explore 3D objects

The lab includes 3D presets such as cubes, prisms, cylinders, spheres, a torus, and a house. You can also load a mesh from an OBJ file, define a mesh in a scene or preset, or extrude a 2D outline.

For each visible mesh face, the CPU renderer projects the face to the canvas and fills it using the same scan-line rasterizer. The Z-buffer resolves visibility where faces overlap. Press **Z** to switch the output display to the depth-buffer view.

## Controls

| Action | Control |
|---|---|
| Move around the lab | `W`, `A`, `S`, `D`; `Q` / `E` to move vertically |
| Look around | Hold the right mouse button |
| Focus the board / output display / overview | `F` / `G` / `O` |
| Play or pause / step / finish | `Space` / `N` / `M` |
| Fill all polygons | `R` |
| Switch row or phase stepping | `P` |
| Select or move a polygon | Click or drag it |
| Close a drawn polygon | `Enter` |
| Delete the selected polygon | `Delete` |
| Toggle grid snapping | `X` |
| Show or hide the interface panels | `U` |
| Show help | `H` or `?` |
| Show the Z-buffer | `Z` |

Controls and rendering settings can be adjusted in `config/settings.json`.

## Project structure

```text
main.py                 Command-line entry point
config/                 Application settings and shape presets
graphics_engine/        Polygon geometry, edge tables, rasterizers, and sessions
virtual_lab/            3D room, camera, scene, and interaction
visualization/          Scan-line, AET, and algorithm visualizations
ui/                     Application panels and controls
user_polygons/          Example scenes and user-saved polygons
tests/                  Automated tests
```

## License

Add the project’s license information here if the repository has a license.
