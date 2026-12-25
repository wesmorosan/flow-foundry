# Flow Foundry

**Author:** [Wes Morosan](https://github.com/WesMorosan) · **Built with:** C++17, CUDA, WebGL 2, Python

A fluid simulation and a sparse voxel renderer, both built on voxel grids.

- **Flow Foundry** (`flow/`) simulates heated smoke around voxel machinery with CUDA. The solid geometry and the fluid share one grid, so every solid voxel blocks, splits and redirects the flow. A CUDA ray tracer renders both together.
- **Volume Atlas** (`atlas/`) renders worlds that are solid all the way through, in WebGL 2. You can slice them open, excavate them and look inside.

![The Ember Loom: smoke from three injectors splits around a suspended wedge](docs/flow-foundry.jpg)

## Try it without building

Both exhibits are single files that work offline. Download one and open it in a desktop browser with WebGL 2.

| File | Contents |
|---|---|
| `Flow-Foundry.html` | Recordings of the four experiments, with temperature views and the baffle comparison |
| `Volume-Atlas.html` | The interactive gallery with four voxel scenes, section plane and excavation tool |

## Build

Requirements: CMake 3.24 and a C++17 compiler. The GPU backend also needs the CUDA toolkit 11.8 or newer. Without it, the CPU backend runs the same equations.

```powershell
cmake -S . -B build -DFLOW_ENABLE_CUDA=ON -DFLOW_BUILD_TESTS=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
.\build\bin\Release\flow_foundry.exe --live
```

On Linux the live window uses SDL2. Set `FLOW_ENABLE_CUDA=OFF` for a CPU-only build. Start the program from the repository root, because the Fault Kiln experiment reads `assets/models/kiln.vox`.

| Control | Effect |
|---|---|
| 1 / 2 / 3 / 4 | Ember Loom, Crosswind Flume, Counterflow Iris, Fault Kiln |
| Drag, wheel, H | Orbit, zoom, reset the camera |
| Space, period | Pause, advance one step |
| B / T / D / V | Lit view, temperature, traversal cost, speed |
| [ and ] | Less or more wind |
| − and + | Less or more heat |
| G | Restart the Ember Loom with or without the wedge |
| R | Restart the experiment |

`--vox model.vox` loads any single-model MagicaVoxel file as the obstacle.

## How the solver works

The grid has 128 × 80 × 96 cells, 983,040 in total, with velocities stored on the faces between cells.

1. **Advect.** Every cell traces backward through the velocity field and copies what it finds, with a bounded cubic reconstruction that falls back to linear next to walls.
2. **Add forces.** Buoyancy, cooling and vorticity confinement shape the plume.
3. **Project.** 18 Jacobi sweeps, started from the previous pressure, remove most of the divergence. Flow through solid faces is zero.
4. **Render.** Each ray walks the grid once. It accumulates smoke in open air, shades the first solid voxel and stops. Empty 8³ bricks are skipped.

A step takes about 1.1 ms on an RTX 4060 Laptop GPU.

### Validation

The solver exists twice, for the CPU and the GPU. `flow_foundry --backend cuda --verify` runs both and compares every cell:

| Quantity | Difference |
|---|---|
| Density field, RMS | 7.3 × 10⁻⁸ |
| Density field, maximum | 4.3 × 10⁻⁵ |

The regression test checks stability, impermeable walls, the pressure projection and the effect of the wedge.

### The baffle experiment

The Ember Loom runs twice from the same state. In the second run the wedge above the injectors, 2,824 voxels, is gone. Everything else is identical, so every difference is caused by the geometry. After 5.5 simulated seconds the density differs by up to 0.74 on a scale where fresh smoke is about 1. [Data and method](flow/study/README.md)

![Density with and without the wedge, and the difference](flow/exhibit/baffle-study.png)

## Volume Atlas

![Four voxel scenes](docs/volume-atlas.jpg)

Cells are grouped into bricks of 8³. A 16-bit page table says which bricks are empty, and identical bricks are stored once.

| Scene | Dimensions | Filled cells | Geometry |
|---|---|---:|---:|
| Heliostat Array | 240 × 240 × 240 | 232,925 | 0.82 MiB |
| The Drowned Archive | 232 × 188 × 154 | 1,772,713 | 2.22 MiB |
| Fault Kiln | 224 × 192 × 160 | 1,749,663 | 1.95 MiB |
| The Relay Belt | 1,536 × 896 × 768 | 850,544 | 6.10 MiB |

As a dense grid with one byte per cell, the Relay Belt would need 1,008 MiB. Skipping empty bricks makes its rays 23 times faster on the CPU. [Benchmark](atlas/TRAVERSAL.md) · [How the scenes are generated and stored](atlas/BUILDING_THE_ATLAS.md)

```sh
python -m pip install numpy
python atlas/tools/build_atlas.py     # packs the scenes and writes Volume-Atlas.html
```

## Repository layout

| Path | Contents |
|---|---|
| `flow/sim.hpp`, `sim_cpu.cpp` | The numerical methods, shared by both backends, and the CPU step |
| `flow/gpu.cu`, `gpu_driver.cpp` | CUDA kernels, and the host side through the driver API |
| `flow/render.hpp`, `render_cpu.cpp` | Volume and surface rendering |
| `flow/scene.cpp`, `vox_import.cpp` | The experiments and the MagicaVoxel importer |
| `flow/main.cpp`, `live.cpp` | Command line, capture and the live window |
| `atlas/generators` | Python scripts that build the voxel scenes |
| `atlas/viewer` | The WebGL 2 renderer and its interface |
| `atlas/tools` | Packing, light extraction, the C++ reference renderer and the benchmark |

## Limitations

- The solver grid is dense, so it cannot simulate a world the size of the Relay Belt.
- Temperature is a relative value for shading and buoyancy, not a physical one.
- The Linux build has not been tested since the project moved to this layout.

## References

1. J. Stam. *Stable Fluids*. SIGGRAPH 1999
2. R. Fedkiw, J. Stam, H. W. Jensen. *Visual Simulation of Smoke*. SIGGRAPH 2001
3. J. Amanatides, A. Woo. *A Fast Voxel Traversal Algorithm for Ray Tracing*. Eurographics 1987
4. R. K. Hoetzlein. [*GVDB: Raytracing Sparse Voxel Database Structures on the GPU*](https://diglib.eg.org/items/38f63830-8a80-4b96-9c16-65e7186feaa2). High Performance Graphics 2016
5. V. Kämpe, E. Sintorn, U. Assarsson. [*High Resolution Sparse Voxel DAGs*](https://research.chalmers.se/publication/182658). SIGGRAPH 2013
6. J. Talbot, D. Cline, P. Egbert. [*Importance Resampling for Global Illumination*](https://diglib.eg.org/items/7b8d7c38-ee96-4415-acdd-3dd164fa8fad). Eurographics Symposium on Rendering, 2005
