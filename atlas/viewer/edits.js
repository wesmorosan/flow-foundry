/* Material edits operate on a single brick placement at a time. An untouched
   placement can refer to the same source record as the one being carved. */
(() => {
  "use strict";

  function checkScene(scene) {
    if (!scene || !scene.dims || scene.dims.length !== 3 ||
        !Array.from(scene.dims).every(n => Number.isInteger(n) && n > 0) ||
        !(scene.atlas instanceof Uint8Array) || scene.atlas.length % 512 ||
        !(scene.indirection instanceof Uint16Array) || !(scene.palette instanceof Uint8Array) ||
        scene.palette.length !== 1024) {
      throw Error("The edit requires a valid material volume.");
    }
    const grid = Array.from(scene.dims, n => Math.ceil(n / 8));
    if (grid[0] * grid[1] * grid[2] !== scene.indirection.length)
      throw Error("The volume's brick table does not match its dimensions.");
    return grid;
  }

  function record(scene, id) {
    if (id < 1 || id * 512 > scene.atlas.length) throw Error("Missing material brick.");
    return scene.atlas.subarray((id - 1) * 512, id * 512);
  }

  function countMaterials(data) {
    let count = 0;
    for (let i = 0; i < data.length; ++i)
      if (data[i]) ++count;
    return count;
  }

  function subtract(scene, sphere) {
    const grid = checkScene(scene);
    if (!sphere || sphere.length !== 4 || !Array.from(sphere).every(Number.isFinite) || sphere[3] < 0)
      throw Error("A spherical cut needs a finite center and positive radius.");
    const unchanged = {scene, removed: 0, changedBricks: 0};
    const radius = sphere[3];
    if (radius === 0) return unchanged;
    const min = Array.from(scene.dims, (n, i) => Math.max(0, Math.ceil(sphere[i] - radius - .5)));
    const max = Array.from(scene.dims, (n, i) => Math.min(n - 1, Math.floor(sphere[i] + radius - .5)));
    if (min.some((n, i) => n > max[i])) return unchanged;

    // The preview shader makes the same inclusive test at voxel centers.
    const edits = new Map(), r2 = radius * radius;
    let removed = 0;
    for (let bz = min[2] >> 3; bz <= max[2] >> 3; ++bz) {
      for (let by = min[1] >> 3; by <= max[1] >> 3; ++by) {
        for (let bx = min[0] >> 3; bx <= max[0] >> 3; ++bx) {
          const slot = bx + grid[0] * (by + grid[1] * bz), id = scene.indirection[slot];
          if (!id) continue;
          const source = record(scene, id);
          let changed = null;
          for (let z = Math.max(8 * bz, min[2]); z <= Math.min(8 * bz + 7, max[2]); ++z) {
            const dz = z + .5 - sphere[2];
            for (let y = Math.max(8 * by, min[1]); y <= Math.min(8 * by + 7, max[1]); ++y) {
              const dy = y + .5 - sphere[1], yz = dz * dz + dy * dy;
              if (yz > r2) continue;
              for (let x = Math.max(8 * bx, min[0]); x <= Math.min(8 * bx + 7, max[0]); ++x) {
                const i = (x & 7) + 8 * (y & 7) + 64 * (z & 7), dx = x + .5 - sphere[0];
                if (!source[i] || dx * dx + yz > r2) continue;
                if (!changed) changed = source.slice();
                changed[i] = 0;
                ++removed;
              }
            }
          }
          if (changed) edits.set(slot, changed);
        }
      }
    }
    if (!removed) return unchanged;

    // Intern exact material bytes, including new fragments. Compact the result
    // so orphaned records do not consume GPU memory or inflate the inspector.
    const table = new Uint16Array(scene.indirection.length);
    const remap = new Int32Array(scene.atlas.length / 512 + 1).fill(-1);
    const byContent = new Map(), records = [], occupied = [0];
    const intern = data => {
      const key = String.fromCharCode(...data);
      if (byContent.has(key)) return byContent.get(key);
      const n = countMaterials(data);
      let id = 0;
      if (n) {
        id = records.length + 1;
        if (id > 65535) throw Error("This edit exceeds the 65,535 unique-brick limit.");
        records.push(data);
        occupied.push(n);
      }
      byContent.set(key, id);
      return id;
    };
    let filled = 0, bricks = 0;
    for (let slot = 0; slot < table.length; ++slot) {
      const old = scene.indirection[slot];
      if (!old) continue;
      const edit = edits.get(slot);
      let id;
      if (edit)
        id = intern(edit);
      else {
        if (old >= remap.length) throw Error("Missing material brick.");
        if (remap[old] < 0) remap[old] = intern(record(scene, old));
        id = remap[old];
      }
      if (id) {
        table[slot] = id;
        ++bricks;
        filled += occupied[id];
      }
    }
    const atlas = new Uint8Array(512 * records.length);
    records.forEach((data, i) => atlas.set(data, 512 * i));
    const stats =
        {filled, bricks, uniqueBricks: records.length, geometryBytes: atlas.byteLength + table.byteLength};
    const edited = {...scene, ...stats, indirection: table, atlas, probes: null, lights: null};
    return {scene: edited, removed, changedBricks: edits.size, ...stats};
  }

  function u32(...numbers) {
    const bytes = new Uint8Array(numbers.length * 4), view = new DataView(bytes.buffer);
    numbers.forEach((n, i) => view.setUint32(i * 4, n, true));
    return bytes;
  }

  const ascii = s => Uint8Array.from(s, c => c.charCodeAt(0));
  const chunkHeader = (name, body, children = 0) => [ascii(name), u32(body, children)];

  function emissiveChunks(palette) {
    const parts = [];
    for (let id = 1; id < 256; ++id) {
      const emission = palette[id * 4 + 3];
      if (!emission) continue;
      const body = [u32(id, 3)];
      for (const s of ["_type", "_emit", "_emit", String(Number((emission / 84).toFixed(7))), "_flux", "1"])
        body.push(u32(s.length), ascii(s));
      parts.push(...chunkHeader("MATL", body.reduce((n, a) => n + a.byteLength, 0)), ...body);
    }
    return parts;
  }

  function visitCells(scene, grid, visit) {
    for (let bz = 0; bz < grid[2]; ++bz)
      for (let by = 0; by < grid[1]; ++by)
        for (let bx = 0; bx < grid[0]; ++bx) {
          const id = scene.indirection[bx + grid[0] * (by + grid[1] * bz)];
          if (!id) continue;
          const data = record(scene, id);
          const xmax = Math.min(8, scene.dims[0] - 8 * bx), ymax = Math.min(8, scene.dims[1] - 8 * by),
                zmax = Math.min(8, scene.dims[2] - 8 * bz);
          for (let z = 0; z < zmax; ++z)
            for (let y = 0; y < ymax; ++y)
              for (let x = 0; x < xmax; ++x) {
                const mat = data[x + 8 * y + 64 * z];
                if (mat) visit(8 * bx + x, 8 * by + y, 8 * bz + z, mat);
              }
        }
  }

  function exportVox(scene) {
    const grid = checkScene(scene);
    if (scene.dims.some(n => n > 256))
      throw Error(
          "A single MagicaVoxel model supports up to 256 cells per axis. The transit array exceeds that limit.");
    let count = 0;
    visitCells(scene, grid, () => {
      ++count;
    });
    const xyzi = new Uint8Array(count * 4);
    let offset = 0;
    visitCells(scene, grid, (x, y, z, mat) => {
      xyzi[offset++] = x;
      xyzi[offset++] = y;
      xyzi[offset++] = z;
      xyzi[offset++] = mat;
    });
    const rgba = new Uint8Array(1024);
    for (let id = 1; id < 256; ++id) {
      const i = 4 * (id - 1);
      rgba.set(scene.palette.subarray(id * 4, id * 4 + 3), i);
      rgba[i + 3] = 255;
    }
    const chunks = [
      ...chunkHeader("SIZE", 12), u32(...scene.dims), ...chunkHeader("XYZI", 4 + xyzi.length), u32(count),
      xyzi, ...chunkHeader("RGBA", rgba.length), rgba
    ];
    if (scene.matlChunks instanceof Uint8Array && scene.matlChunks.length)
      chunks.push(scene.matlChunks);
    else
      chunks.push(...emissiveChunks(scene.palette));
    const length = chunks.reduce((n, a) => n + a.byteLength, 0);
    return new Blob(
        [ascii("VOX "), u32(150), ...chunkHeader("MAIN", 0, length), ...chunks],
        {type: "application/octet-stream"});
  }

  globalThis.AtlasEdits = {subtract, exportVox};
})();
