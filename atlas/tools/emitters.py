"""Cluster exposed emissive VOX faces into a compact, oriented area-light proxy.

Each record references an actual open face. Clusters only merge cells with the
same palette ID and outward normal. Their areas and emitted power are summed.
All coordinates are in the original x,y,z cell space.
"""
import heapq
import itertools

import numpy as np


def _srgb_to_linear(c):
    """Convert sRGB values from 0 to 1 to linear light."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _alias_table(pmf):
    """Walker's alias method, with exactly one uniform variate per draw."""
    remaining = pmf * len(pmf)
    cutoff = np.ones(len(pmf))
    alternate = np.arange(len(pmf))
    small = list(np.flatnonzero(remaining < 1))
    large = list(np.flatnonzero(remaining >= 1))
    while small and large:
        i, j = small.pop(), large.pop()
        cutoff[i] = remaining[i]
        alternate[i] = j
        remaining[j] -= 1 - remaining[i]
        (small if remaining[j] < 1 else large).append(j)
    return cutoff, alternate


def emitter_data(grid, palette, limit=384):
    """Return JSON-friendly RGBA32F texels. A zero-face scene is valid."""
    if not 1 <= limit <= 512:
        raise ValueError("Emitter patch limit must be within 1..512")
    if grid.ndim != 3 or grid.dtype != np.uint8 or palette.shape != (256, 4):
        raise ValueError("Expected a ZYX uint8 volume and a 256-entry RGBA palette")
    # Match the renderer's displayed emission scale, 3.7 * normalized alpha.
    emission = _srgb_to_linear(palette[:, :3] / 255.) * (3.7 * palette[:, 3:4] / 255.)
    luminance = emission @ np.array([.2126, .7152, .0722])
    zyx = np.argwhere(luminance[grid] > 0)
    if not len(zyx):
        return {"count": 0, "faces": 0, "records": []}
    material = grid[tuple(zyx.T)]
    padded = np.pad(grid, 1)
    groups = []
    serial = itertools.count()
    total_faces = 0

    def enqueue(points, axis_id, mat):
        extent = np.ptp(points, axis=0)
        # Subdivide large, widely-spread, strongly emitting groups first.
        priority = float(extent.max()) * len(points) * float(luminance[mat])
        heapq.heappush(groups, (-priority, next(serial), points, axis_id, mat))

    for axis in range(3):
        for positive in (0, 1):
            step = 2 * positive - 1
            neighbors = zyx + 1
            neighbors[:, 2 - axis] += step
            opened = padded[tuple(neighbors.T)] == 0
            points = zyx[opened, ::-1].copy().astype(np.float32) + .5
            points[:, axis] += step * .5
            ids = material[opened]
            total_faces += len(points)
            for mat in np.unique(ids):
                enqueue(points[ids == mat], 2 * axis + positive, int(mat))

    if len(groups) > limit:
        raise ValueError("Patch budget cannot preserve all material/normal groups")
    while len(groups) < limit and groups and groups[0][0] < 0:
        _, _, points, axis_id, mat = heapq.heappop(groups)
        axis = int(np.argmax(np.ptp(points, axis=0)))
        ordered = points[np.argsort(points[:, axis], kind="stable")]
        middle = len(ordered) // 2
        enqueue(ordered[:middle], axis_id, mat)
        enqueue(ordered[middle:], axis_id, mat)
    if not groups:
        return {"count": 0, "faces": 0, "records": []}

    records = np.zeros((len(groups), 12))
    powers = []
    for row, (_, _, points, axis_id, mat) in zip(records, sorted(groups, key=lambda g: g[1])):
        center = points.mean(axis=0)
        row[:3] = points[np.argmin(np.sum((points - center) ** 2, axis=1))]
        row[3:5] = [len(points), axis_id]
        row[8:11] = emission[mat]
        row[11] = mat
        powers.append(len(points) * luminance[mat])
    pmf = np.array(powers) / sum(powers)
    cutoff, alternate = _alias_table(pmf)
    records[:, 5] = pmf
    records[:, 6] = cutoff
    records[:, 7] = alternate
    return {"count": len(groups), "faces": int(total_faces),
            "records": records.ravel().tolist()}
