"""Write a single-model MagicaVoxel 150 asset with an explicit material palette."""
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMISSION = {
    "abyss": {29: 2.4, 30: 1.1, 31: 1.45, 32: 0.65},
    "heliostat": {22: 2.0, 23: 2.3, 24: 1.1},
    "kiln": {31: 0.6, 32: 1.35, 33: 2.2, 34: 3.2, 35: 1.6, 36: 1.5},
}
METALS = {"heliostat": {3, 4, 8, 9, 10, 11}}


def chunk(name, body, children=b""):
    """Encode one RIFF-style chunk of a VOX file."""
    return name.encode("ascii") + struct.pack("<II", len(body), len(children)) + body + children


def vox_string(value):
    """Encode a length-prefixed ASCII string."""
    data = value.encode("ascii")
    return struct.pack("<I", len(data)) + data


def write_scene(name, grid, palette):
    """Write a grid of palette indices as a VOX file. Every index has to be in the palette."""
    grid = np.asarray(grid)
    if grid.dtype != np.uint8 or grid.ndim != 3 or not all(0 < n <= 256 for n in grid.shape):
        raise ValueError("Expected uint8 volume [z,y,x] with axes up to 256")
    used = set(np.unique(grid)) - {0}
    if used - set(palette):
        raise ValueError(f"Missing palette IDs {used - set(palette)}")
    z, y, x = np.nonzero(grid)
    xyzi = np.stack((x, y, z, grid[z, y, x]), axis=-1).astype(np.uint8)
    rgba = np.zeros((256, 4), dtype=np.uint8)
    for idx, rgb in palette.items():
        rgba[idx-1] = (*rgb, 255)
    parts = [chunk("SIZE", struct.pack("<3I", *grid.shape[::-1])),
             chunk("XYZI", struct.pack("<I", len(x)) + xyzi.tobytes()),
             chunk("RGBA", rgba.tobytes())]
    for idx in sorted(used):
        strength = EMISSION.get(name, {}).get(idx, 0)
        if strength:
            props = {"_type": "_emit", "_emit": str(strength), "_flux": "1"}
        elif idx in METALS.get(name, set()):
            props = {"_type": "_metal", "_metal": "0.66", "_rough": "0.36"}
        else:
            continue
        dictionary = b"".join(vox_string(k) + vox_string(v) for k, v in props.items())
        parts.append(chunk("MATL", struct.pack("<II", int(idx), len(props)) + dictionary))
    path = ROOT / "assets" / "models" / (name + ".vox")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"VOX " + struct.pack("<I", 150) + chunk("MAIN", b"", b"".join(parts)))
    return path
