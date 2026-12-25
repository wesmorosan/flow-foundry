# Ember Loom baffle study

The plate compares the CPU solver at step 220, after **5.50 simulated seconds**. The first run has the suspended refractory keel installed. The second withdraws 2,824 solid cells. Both runs use the same three source masks, velocity vectors, density and heat, a positive X wind of 0.7 cells/s, a 0.025 s step and 18 pressure iterations per step.

The section passes through cell index Y = 43, whose physical center is Y = 43.5 voxels. Smoke density is the solver's scalar concentration. Arrows use the adjacent staggered faces to recover cell-centered X and Z velocities. Each plot samples the same five-cell coordinate lattice and draws vectors in visibly smoky moving fluid (density above 0.018 and projected speed above 1.5 cells/s). The arrow length uses the same scale in both panels. The vertical slice omits the out-of-plane Y component.

The difference panel computes the absolute cellwise change wherever both configurations contain fluid. Gray marks the union of their solid masks. Dashed outlines locate the removed keel. All three color scales run linearly from zero to 1.25 in simulation density units.

## Measured change

The 3D wake region spans cell indices X = 44–84, Y = 27–61 and Z = 43–70 inclusive. Of these, 31,249 cells are fluid in both configurations. The sum of absolute density changes is **2,291.23857**, and the sum of open-run densities over the same cells is **1,894.774282**. Their ratio is **1.20924**. Normalization by the open run measures redistribution at this instant. The result can exceed one when smoke moves from one part of the wake to another. The maximum absolute change in any common-fluid cell in the 3D wake is **0.74001**.

## Reproduce the plate

From the repository root, redraw the image from the supplied measured slice using Python, NumPy and Matplotlib.

```sh
python flow/study/plot_section.py flow/study/baffle-section.csv.gz flow/exhibit/baffle-study.png
```

To repeat both simulations, compile the sampler against the production CPU solver. The following commands use GCC and OpenMP on Linux.

```sh
c++ -std=c++17 -O3 -ffp-contract=off -fopenmp flow/study/sample_section.cpp flow/sim_cpu.cpp flow/scene.cpp -o sample_section
OMP_NUM_THREADS=4 ./sample_section baffle-section.csv
python flow/study/plot_section.py baffle-section.csv flow/exhibit/baffle-study.png
```

The CSV contains all 12,288 cells of the X–Z section and paired solid palette IDs, scalar densities and centered velocity components. Its first two comment lines store the time, plane and 3D wake totals. The uncompressed reference CSV has SHA-256 `48595bb8803ee97d53b8c182c5144b32fffe43102f8a35101fcbadd86c9591f8`. Floating-point differences may occur across compilers and CPUs.
