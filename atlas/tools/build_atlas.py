"""Pack the three authored .vox files and assemble a billion-cell orbital stress scene.

Run from anywhere. Generated BVX working files support the portable reference renderer.
The gallery embeds its geometry, shaders and preview images in one offline HTML file.
"""
from pathlib import Path
import argparse
import base64
import gzip
import json
import math
import struct
import numpy as np
from emitters import emitter_data

SHOW = Path(__file__).resolve().parents[1]
ROOT = SHOW.parent
MODELS = ROOT / "assets" / "models"
SPECS = {
    "heliostat": dict(title="Heliostat Array", subtitle="Orbital observatory",
                      description="A suspended optical bench inside a set of canted collector rings. Follow the trusses out to the segmented mirrors, then orbit edge-on to see how little of the surrounding volume is occupied.",
                      target=[120,118,114], direction=[.54,-.78,.32], distance=320, fov=36,
                      sky=[.055,.084,.132], sun=[-.70,-.35,.72], exposure=.95),
    "abyss": dict(title="The Drowned Archive", subtitle="Subterranean architecture",
                  description="A watercourse runs beneath a cliffside archive. Stone vaults, lit chambers and galleries are built into the rock. Peel back the volume to follow the passages behind the facade.",
                  target=[123,89,46], direction=[.44,-.90,.43], distance=385, fov=36,
                  sky=[.066,.118,.15], sun=[-.70,-.36,.74], exposure=.86),
    "kiln": dict(title="Fault Kiln", subtitle="Industrial geology",
                 description="A foundry straddles the fault in a block of volcanic crust. Section the hillside to trace the buried magma veins through layers of basalt.",
                 target=[114,92,50.5], direction=[.72,-1,.65], distance=435, fov=36,
                 sky=[.139,.094,.084], sun=[-.71,.20,.75], exposure=.88),
    "transit": dict(title="The Relay Belt", subtitle="Sparse volume stress study",
                    description="Two sweeps of orbital instruments share one address space. Repeated stations reuse the same material bricks. Follow a rail outward, then switch to Traversal to see what the rays cross between instruments.",
                    target=[837,449,313], direction=[.31,-.92,.49], distance=1510, fov=36,
                    sky=[.052,.065,.114], sun=[-.55,-.56,.9], exposure=1.05),
}

# Each study opens onto a second, authored view of the same volume.
INSPECTIONS = {
    "heliostat": ("Look inside the telescope", [115,122,115], [148,62,230], .50, "z"),
    "abyss": ("Open the reading rooms", [57,110,83], [73,-21,112], .43, "-y"),
    "kiln": ("Expose the magma seam", [115,100,47], [187,-130,109], .53, "-y"),
    "transit": ("Approach a relay", [844,174,205], [945,-12,292], 1., "z"),
}



def read_vox(path):
    """Read a VOX file and return its grid and its palette with emission."""
    data = path.read_bytes()
    if data[:4] != b"VOX " or data[8:12] != b"MAIN":
        raise ValueError(f"{path} is not a VOX model")
    offset = 20
    palette = np.zeros((256,4), np.uint8)
    emission = {}
    while offset < len(data):
        tag = data[offset:offset+4]
        length, children = struct.unpack_from("<II", data, offset+4)
        start = offset + 12
        if tag == b"SIZE":
            dims = struct.unpack_from("<III", data, start)
        elif tag == b"XYZI":
            count, = struct.unpack_from("<I", data, start)
            xyzi = np.frombuffer(data, np.uint8, count*4, start+4).reshape(-1,4)
        elif tag == b"RGBA":
            palette[1:,:3] = np.frombuffer(data, np.uint8, 1024, start).reshape(-1,4)[:255,:3]
        elif tag == b"MATL":
            idx,n = struct.unpack_from("<II", data,start)
            values = []
            cur = start+8
            for _ in range(2*n):
                size, = struct.unpack_from("<I", data, cur)
                values.append(data[cur+4:cur+4+size].decode())
                cur += 4+size
            props = dict(zip(values[::2],values[1::2]))
            if props.get("_type") == "_emit":
                emission[idx] = float(props.get("_emit","1"))
        offset = start + length + children
    for idx, power in emission.items():
        palette[idx,3] = min(255,round(power*84))
    grid = np.zeros(dims[::-1],np.uint8)
    x,y,z,m = xyzi.T
    grid[z,y,x] = m
    if np.count_nonzero(grid) != count:
        raise ValueError("Duplicate or empty source cells")
    return grid,palette


def material_chunks(path):
    """Preserve native VOX materials during editable gallery round trips."""
    data = path.read_bytes()
    pieces = []
    offset = 20  # Single MAIN container in these authored models.
    while offset < len(data):
        length, children = struct.unpack_from("<II", data, offset+4)
        end = offset+12+length+children
        if data[offset:offset+4] == b"MATL":
            pieces.append(data[offset:end])
        offset = end
    return base64.b64encode(b"".join(pieces)).decode()


class BrickPool:
    """Stores every distinct brick once. Index 0 stands for an empty brick."""
    def __init__(self):
        self.by_content = {}
        self.bricks = []

    def store(self, brick):
        if not brick.any():
            return 0
        data = brick.tobytes()
        idx = self.by_content.get(data)
        if idx is None:
            idx = len(self.bricks)+1
            if idx > 65535:
                raise ValueError("16-bit brick table exhausted")
            self.by_content[data] = idx
            self.bricks.append(data)
        return idx


def blocked(grid):
    """Pad a grid to whole bricks and split it into blocks of 8 x 8 x 8."""
    shape = np.array(grid.shape)
    pad = (-shape)%8
    padded = np.pad(grid, [(0,n) for n in pad])
    nz,ny,nx = padded.shape
    return padded.reshape(nz//8,8,ny//8,8,nx//8,8).transpose(0,2,4,1,3,5)


def index_volume(grid, pool):
    """Store the bricks of a grid and return the page table."""
    blocks = blocked(grid)
    result = np.zeros(blocks.shape[:3], dtype="<u2")
    for pos in zip(*np.nonzero(blocks.any(axis=(3,4,5)))):
        result[pos] = pool.store(blocks[pos])
    return result


def irradiance(grid,palette):
    """Eight-cell diffuse emission field. Count exposed emissive faces, then diffuse
    their flux on the coarse lattice, attenuating propagation through filled bricks."""
    blocks = blocked(grid)
    occ = (blocks!=0).mean(axis=(3,4,5),dtype=np.float32)
    light = np.zeros((*occ.shape,3), np.float32)
    bright = palette[:,3][grid] > 0
    exposed = np.zeros(grid.shape,np.uint8)
    padded = np.pad(grid!=0,1,constant_values=False)
    for dz,dy,dx in [(0,0,1),(0,0,-1),(0,1,0),(0,-1,0),(1,0,0),(-1,0,0)]:
        starts = np.array([dz,dy,dx])+1
        neighbor = padded[tuple(slice(s,s+n) for s,n in zip(starts,grid.shape))]
        exposed += bright & ~neighbor
    rgb = (palette[:,:3].astype(np.float32)/255)**2.2 * (palette[:,3,None]/84)
    for c in range(3):
        light[...,c] = blocked(rgb[:,c][grid]*exposed).sum(axis=(3,4,5))/78
    transport = (1-.87*occ)[...,None]
    field = light.copy()
    for _ in range(12):
        p = np.pad(field*transport,((1,1),(1,1),(1,1),(0,0)))
        field = light + .158 * (p[2:,1:-1,1:-1] + p[:-2,1:-1,1:-1] +
                                 p[1:-1,2:,1:-1] + p[1:-1,:-2,1:-1] +
                                 p[1:-1,1:-1,2:] + p[1:-1,1:-1,:-2])
    return np.rint(255*(1-np.exp(-2.7*field))).astype(np.uint8)


def orbit_scene(grid):
    """Assemble the Relay Belt from copies of a smaller model."""
    # Work in brick coordinates throughout: the full billion-cell grid is never allocated.
    # Rails are written into independent mutable bricks, and merged only where touched.
    dims = (1536,896,768)
    pool = BrickPool()
    ix = np.zeros((96,112,192),dtype="<u2")
    rail = {}
    def place(x,y,z,mat):
        if 0<=x<dims[0] and 0<=y<dims[1] and 0<=z<dims[2]:
            pos = (z//8,y//8,x//8)
            brick = rail.get(pos)
            if brick is None:
                brick = np.zeros((8,8,8),np.uint8)
                rail[pos] = brick
            brick[z%8,y%8,x%8] = mat
    def track(t, band):
        return np.array([768+650*math.cos(t), 451+(280-60*band)*math.sin(t),
                         365+ (162 if band==0 else -161)*math.sin(t)+ (-55 if band==0 else 76)*math.cos(t)])
    for band in range(2):
        for i in range(8200):
            t = i*math.tau/8200
            x,y,z = np.rint(track(t,band)).astype(int)
            for s in (-5,5):
                for h in range(3):
                    place(x,y,z+s+h,23 if (i%137)<4 else (6 if h==2 else 4))
            if i%94<4:
                for h in range(-4,6): place(x,y,z+h,7)
    for pos,b in rail.items(): ix[pos]=pool.store(b)
    # Downsample by nearest occupied material to keep one-cell spars in the small satellites.
    # Prefer the nearest occupied sample to the block center for each reduced voxel.
    variants = []
    for stride in (2,3):
        s = grid.shape
        pad = [(-n)%stride for n in s]
        g = np.pad(grid,[(0,p) for p in pad])
        n = g.shape
        samples = g.reshape(n[0]//stride,stride,n[1]//stride,stride,n[2]//stride,stride)
        offsets = sorted(np.ndindex((stride,)*3),key=lambda p: sum((v-(stride-1)/2)**2 for v in p))
        model = np.zeros(tuple(v//stride for v in n),np.uint8)
        for z,y,x in offsets:
            value = samples[:,z,:,y,:,x]
            np.copyto(model,value,where=(model==0)&(value!=0))
        variants.append([index_volume(np.rot90(model,k,axes=(1,2)).copy(),pool) for k in range(4)])
    stations = 0
    for band,count in [(0,16),(1,12)]:
        for i in range(count):
            t = (i+.30+band*.35)*math.tau/count
            center = track(t,band) + [0,0,9 if band==0 else -13]
            variant = variants[band][round(t/(math.pi/2))%4]
            base = np.rint(center[::-1]/8 - np.array(variant.shape)/2).astype(int)
            slices = tuple(slice(a,a+b) for a,b in zip(base,variant.shape))
            dest=ix[slices]
            if dest.shape!=variant.shape: raise ValueError("station outside world")
            present=variant!=0
            overlap=(dest!=0)&present
            for pos in zip(*np.nonzero(overlap)):
                a=np.frombuffer(pool.bricks[dest[pos]-1],np.uint8)
                b=np.frombuffer(pool.bricks[variant[pos]-1],np.uint8)
                dest[pos]=pool.store(np.where(b,b,a))
            np.copyto(dest,variant,where=present&~overlap)
            stations += 1
    # Discard prototype pages superseded when stations and rails overlap.
    used = np.unique(ix)
    remap = np.zeros(len(pool.bricks)+1,dtype="<u2")
    compact = BrickPool()
    for old in used[used!=0]:
        compact.bricks.append(pool.bricks[old-1])
        remap[old] = len(compact.bricks)
    return dims,compact,remap[ix],stations


def measure(dims,pool,index):
    """Count filled cells and bytes for the statistics."""
    usage = np.bincount(index.ravel(),minlength=len(pool.bricks)+1)
    occupied = np.array([0]+[np.count_nonzero(np.frombuffer(b,dtype=np.uint8)) for b in pool.bricks])
    return dict(dims=list(dims), filled=int(usage@occupied), bricks=int(np.count_nonzero(index)),
                uniqueBricks=len(pool.bricks), addressable=math.prod(dims),
                geometryBytes=index.nbytes+512*len(pool.bricks))


def serialize(dims,pool,index,palette,probes=None):
    """Encode a scene in the BVX1 format that the viewer reads."""
    return (struct.pack("<4s5I",b"BVX1",*dims,len(pool.bricks),int(probes is not None))+
            palette.tobytes()+index.tobytes()+b"".join(pool.bricks)+
            (b"" if probes is None else probes.tobytes()))


def pack(out):
    """Pack all scenes and write their statistics."""
    out.mkdir(parents=True,exist_ok=True)
    stats=[]
    for name in SPECS:
        if name=="transit":
            grid,palette=read_vox(MODELS/"heliostat.vox")
            dims,pool,ix,stations=orbit_scene(grid)
            probes=None
        else:
            grid,palette=read_vox(MODELS/(name+".vox"))
            dims=grid.shape[::-1]
            pool=BrickPool()
            ix=index_volume(grid,pool)
            probes=irradiance(grid,palette)
            (out/(name+".lights.json")).write_text(json.dumps(emitter_data(grid,palette),separators=(",",":")))
        meta=measure(dims,pool,ix)
        if name!="transit" and meta["filled"]!=np.count_nonzero(grid):
            raise ValueError("Round-trip cell count mismatch")
        if name=="transit": meta["stations"]=stations
        raw=serialize(dims,pool,ix,palette,probes)
        (out/(name+".bvx")).write_bytes(raw)
        stats.append(dict(id=name,**meta))
        print(name,meta,flush=True)
    (out/"stats.json").write_text(json.dumps(stats,indent=2)+"\n")


def embed(out,dest):
    """Write the viewer with all scenes embedded into one HTML file."""
    stats=json.loads((out/"stats.json").read_text())
    entries=[]
    for record in stats:
        key=record["id"]
        spec=dict(SPECS[key])
        target=np.array(spec.pop("target"))
        direction=np.array(spec.pop("direction"))
        eye=target+direction/np.linalg.norm(direction)*spec.pop("distance")
        cam=dict(eye=eye.round(4).tolist(),target=target.tolist(),fov=spec.pop("fov"))
        preview=SHOW/"media"/(key+".jpg")
        image=("data:image/jpeg;base64,"+base64.b64encode(preview.read_bytes()).decode()) if preview.exists() else ""
        volume=base64.b64encode(gzip.compress((out/(key+".bvx")).read_bytes(),compresslevel=7,mtime=0)).decode()
        lights = None if key=="transit" else json.loads((out/(key+".lights.json")).read_text())
        label,focus,inspect_eye,kept,axis=INSPECTIONS[key]
        inspect=dict(label=label,camera=dict(eye=inspect_eye,target=focus,fov=36),clip=kept,clipAxis=axis)
        materials = "" if key=="transit" else material_chunks(MODELS/(key+".vox"))
        entries.append(dict(**record,**spec,camera=cam,inspect=inspect,preview=image,volume=volume,
                            lights=lights,materials=materials))
    loader=(SHOW/"viewer"/"loader.js").read_text()
    substitutions={"CSS":(SHOW/"viewer"/"style.css").read_text(),"DATA":"window.ATLAS_CATALOG="+json.dumps(entries,separators=(",",":"))+";\n"+loader,
                   "ENGINE":(SHOW/"viewer"/"lighting.js").read_text()+"\n"+(SHOW/"viewer"/"renderer.js").read_text(),"UI":(SHOW/"viewer"/"edits.js").read_text()+"\n"+(SHOW/"viewer"/"ui.js").read_text()}
    page=(SHOW/"viewer"/"viewer.html").read_text()
    for name,data in substitutions.items():
        marker="/*__ATLAS_"+name+"__*/"
        if page.count(marker)!=1: raise ValueError("Missing or repeated "+marker)
        page=page.replace(marker,data)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(page)
    print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=SHOW/".cache")
    p.add_argument("--html",type=Path,default=ROOT/"Volume-Atlas.html")
    p.add_argument("--pack-only",action="store_true")
    p.add_argument("--reuse-cache",action="store_true")
    opts=p.parse_args()
    if not opts.reuse_cache: pack(opts.cache)
    if not opts.pack_only: embed(opts.cache,opts.html)
