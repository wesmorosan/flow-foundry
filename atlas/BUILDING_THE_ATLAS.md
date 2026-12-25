# Building the atlas

## Where the detail comes from

All three new single-model assets were generated specifically for this project. The scripts assign an actual material or empty space to each addressed cell. They use deterministic constructions, with seeded noise where the rock needs variation. The gallery and the C++ reference renderer read the same source models. No external model or image downloads are needed for the scenes.

| Model in `assets/models` | Generator in `atlas/generators` | Construction |
| --- | --- | --- |
| `heliostat.vox` | `heliostat.py` | Ring segments are evaluated in local instrument frames. The optical cavity, stops, detector, trusses, folded solar arrays and cabin are volumetric assemblies. |
| `abyss.vox` | `abyss.py` | A carved bedrock volume holds stepped water, mineral beds and cisterns. The archive consists of solid walls surrounding hollow, individually furnished galleries. |
| `kiln.vox` | `kiln.py` | A fault displaces stratified rock around a caldera. Buried magma sheets feed the lake beneath a cabled foundry ladle. |
| Relay Belt assembly | `../tools/build_atlas.py` | Builds two orbital rails directly in sparse pages. Rotated, reduced-resolution versions of the observatory are placed along them. Intersections merge cell by cell. |

The MagicaVoxel files use Z up and store XYZ plus one palette index per filled cell. The gallery keeps Z up. Palette entry zero means air. The writer emits material dictionary entries for emissive cells and selected metal surfaces. The WebGL gallery uses palette color and emission.

## Regenerate geometry

The checked-in gallery and scene files are ready to use. To change the generators, install Python 3 and NumPy, then run these commands from the project root.

```sh
python -m pip install numpy
python atlas/generators/heliostat.py
python atlas/generators/abyss.py
python atlas/generators/kiln.py
python atlas/tools/build_atlas.py
```

The builder writes uncompressed working volumes under `atlas/.cache/` and embeds their compressed data in the HTML. After changing only a viewer script, a caption, a camera or a thumbnail, run `python atlas/tools/build_atlas.py --reuse-cache`. Rebuild without this flag after changing geometry or emitter extraction.

## What is actually stored?

The two-level representation has a 16-bit page table and a pool of 512-byte material bricks. Empty table entries cost no brick storage. Every populated page points to one unique brick by content. The builder removes records superseded during overlapping station placement.

| Scene | Dimensions | Filled cells | Placed bricks | Unique bricks | Geometry bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Heliostat Array | 240 × 240 × 240 | 232,925 | 1,581 | 1,575 | 860,400 |
| The Drowned Archive | 232 × 188 × 154 | 1,772,713 | 4,988 | 4,489 | 2,326,208 |
| Fault Kiln | 224 × 192 × 160 | 1,749,663 | 4,556 | 3,942 | 2,045,184 |
| The Relay Belt | 1,536 × 896 × 768 | 850,544 | 9,962 | 4,435 | 6,399,488 |

For each row, geometry bytes equal twice the number of page-table entries plus 512 times the number of unique bricks. GPU texture padding, the palette, the three authored scenes' low-resolution probe fields and light lists, and temporal render targets add to runtime memory. The stress scene is sparse enough to favor the simpler page table. An empty table entry still costs two bytes, so this representation has a finite useful scale.

## Light sampling and editing

The light builder measures exposed emissive faces, partitions them by orientation and spatial proximity, and places one representative on a real emitting face per cluster. The shader samples a power-weighted proposal distribution. Candidates are reweighted for their contribution at the visible surface. Only the reservoir winner gets an emitter shadow ray. This approximates the clustered lights and a finite patch footprint. A small frozen probe field supplies diffuse fill. Cuts disable that precomputed fill and the clustered-emitter estimate so deleted material cannot keep illuminating a section. Visible emission, direct sun and contact shadows continue to follow the current geometry.

**Section** moves a reversible viewing plane. **Excavate** lets you preview a spherical opening at a picked surface. Click **Apply cut** to delete the material cells in that sphere, then place another cut. An applied cut affects the sphere throughout the volume, including beyond a viewing plane. The editor copies the touched brick placements, compacts and deduplicates the result, updates the actual cell and brick counts, and drops the stale baked lights. Other placements that shared a brick keep their material. Undo and restore are available. Moving the camera or switching scenes keeps the current edits for the browsing session.

Use **Save .vox** to keep a modified copy of any of the three single-model scenes. The file includes material IDs, palette colors and the original MagicaVoxel material properties. The larger Relay Belt exceeds the single-model format's 256-cell per-axis limit, so its edits remain session-local. To use the changed model in the generated gallery, replace the corresponding model in a working copy and repack it.

## Precision at cell boundaries

The C++ benchmark checks dense and sparse first hits in double precision. The live WebGL shader uses 32-bit floating-point arithmetic and a small origin offset to disambiguate grid boundaries. In a separate check of 31,590 rays through synthetic volumes, 31,587 GPU material IDs matched the CPU picker. Three grazing rays within 0.00055 cell of a boundary resolved to a neighboring cell. All tested axis-aligned and excavated views matched.

## Render another still or reel

A C++17 compiler builds the reference renderer. OpenMP is optional. The media script uses FFmpeg with H.264 and drawtext support for the reel.

```sh
python atlas/tools/build_atlas.py --pack-only
c++ -O3 -std=c++17 -fopenmp atlas/tools/reference.cpp -o reference
python atlas/tools/render_media.py --reference ./reference --only movie
python atlas/tools/render_media.py --reference ./reference --only stills --media my-renders
```

On Windows, the Developer Command Prompt equivalent is `cl /O2 /EHsc /std:c++17 /openmp atlas\tools\reference.cpp /Fe:reference.exe`. Use `--reference reference.exe` with the Python script. A build without OpenMP renders the same output on one thread. The reel is an offline render. Its playback frame rate describes the encoded video.

## Reading behind the techniques

- Hoetzlein describes hierarchical GPU traversal and sparse voxel memory pools. The gallery uses one direct page table and one brick pool. [GVDB, High Performance Graphics, 2016](https://diglib.eg.org/items/38f63830-8a80-4b96-9c16-65e7186feaa2)
- Kämpe, Sintorn and Assarsson show how repeated regions can share a representation. The gallery applies exact sharing at brick level. [High Resolution Sparse Voxel DAGs, SIGGRAPH 2013](https://research.chalmers.se/publication/182658)
- Talbot, Cline and Egbert describe the importance-resampling principle behind the gallery's local light reservoir. [Importance Resampling for Global Illumination, EGSR 2005](https://diglib.eg.org/items/7b8d7c38-ee96-4415-acdd-3dd164fa8fad)
