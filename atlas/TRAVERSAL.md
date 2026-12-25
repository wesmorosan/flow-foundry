# What does empty-space skipping buy us?

The Relay Belt is the case that motivated this benchmark. A camera ray can travel hundreds of cells between two pieces of the rail. The dense tracer reads one material ID at each step. The sparse tracer reads one 16-bit page ID for an 8 × 8 × 8 region and steps through individual cells only when the region contains a brick. Both stop at the first occupied cell.

## Measurements

Each row covers **30,592 rays** in one scene. Times are median wall-clock milliseconds for the whole batch on one CPU thread. Lookup counts are exact logical reads from the traversal kernels. Page reads are 16 bits and material reads are 8 bits.

| Scene | Hits | Dense material reads | Sparse page reads | Sparse material reads | Dense ms | Sparse ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heliostat Array | 4,513 | 3,809,675 | 484,307 | 120,178 | 32.042 | 9.116 |
| The Drowned Archive | 11,701 | 2,137,020 | 277,376 | 177,007 | 20.141 | 9.012 |
| Fault Kiln | 10,455 | 2,504,698 | 320,230 | 168,947 | 22.269 | 8.946 |
| The Relay Belt | 1,176 | 15,069,118 | 1,886,000 | 37,385 | 398.325 | 17.256 |

The long gaps between Relay Belt stations rewarded skipping. The sparse traversal took about **one twenty-third of the dense traversal time** in this run. The two terrain scenes reached rock sooner, leaving fewer empty cells to skip. The Drowned Archive recorded a **2.2× speedup**. Cache behavior, camera placement, scene density and processor choice all affect these timings.

## Reproduce

From the repository root, run the following in a shell with a C++17 compiler and Python with NumPy installed. The dense Relay Belt baseline requires about 1.06 GB for its material array. The executable loads one scene at a time.

```sh
python atlas/tools/build_atlas.py --pack-only --cache atlas/.cache
c++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic atlas/tools/benchmark.cpp -o benchmark
./benchmark atlas/.cache
```

Measured on an AMD EPYC 9V74 80-Core Processor in a shared Linux x86-64 environment, using GCC 14.2.0 and the flags above. Each kernel gets one warm-up pass followed by five timed passes. Their execution order alternates. The timed kernels omit counters and consume the hits in a printed checksum. File I/O, dense-array construction, correctness checking, ray generation, shading and post-processing take place outside the timed interval. The results describe CPU first-hit traversal, and cannot predict interactive GPU frame rate or secondary-ray cost.

## Rays and correctness

- **28,800 perspective rays** use a fixed oblique camera for each scene and a 36-degree vertical field of view. The camera positions are frozen in the benchmark so its workload remains reproducible as the interactive gallery framing changes. A 160 × 90 grid samples pixel centers twice. The second pass removes the low 43% of the Y extent, exposing a section through the scene.
- **1,536 axis-aligned rays** sample 16 × 16 positions on each of the six faces of the bounding box.
- **256 diagonal section rays** start on integer lattice points. They cover positive and negative directions, coincident grid-plane crossings and a 128-voxel distance limit.

The dense baseline expands the source volume to one contiguous byte per cell. Both CPU benchmark kernels use double-precision coordinates and the same clipping and grid-boundary conventions. Before timing, the program compares every ray's hit or miss, material, integer hit cell and entry distance. A mismatch or a distance error above 10⁻⁷ voxels exits with a failure. Across all **122,368 rays**, every material and hit cell agreed. The maximum absolute distance discrepancy was **7.92 × 10⁻¹¹ voxels**.
