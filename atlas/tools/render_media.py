"""Render stills and the reel from packed BVX scenes, using the C++ reference renderer."""
from pathlib import Path
import argparse
import math
import os
import subprocess
import tempfile
import numpy as np
from build_atlas import SHOW, ROOT, SPECS


def ease(v):
    """Smooth start and stop for camera moves."""
    v=np.clip(v,0,1)
    return v*v*(3-2*v)


def camera(scene, t=None):
    """Camera for a still, or for time t of the reel."""
    spec=SPECS[scene]
    target=np.array(spec["target"],dtype=float)
    direction=np.array(spec["direction"],dtype=float)
    az=math.atan2(direction[1],direction[0])
    el=math.atan2(direction[2],np.linalg.norm(direction[:2]))
    distance=spec["distance"]
    clip,axis=1.,2
    if t is not None:
        u=ease(t)
        if scene=="heliostat":
            az+=math.radians(-18+37*u)
            el+=math.radians(-4+11*u)
            distance*=1.08-.1*u
        if scene=="abyss":
            # Section toward +Y; the two furnished rooms lie behind the front facade.
            v=ease((t-.18)/.77)
            target=(1-v)*target+v*np.array([59,109,83])
            az+=math.radians(3-24*v)
            el-=math.radians(13*v)
            distance*=math.exp(-.99*v)
            clip=1-.569*ease((t-.35)/.48)
            axis=4
        if scene=="kiln":
            az+=math.radians(17-29*u)
            el+=math.radians(6*(1-u))
            distance*=1.03-.25*u
            target+=u*np.array([3,-2,1])
            clip=1-.455*ease((t-.27)/.64)
            axis=4
        if scene=="transit":
            # Pull out from a foreground relay to the whole orbital rail assembly.
            u=ease(t/.92)
            target=(1-u)*np.array([844,174,205])+u*target
            az+=math.radians(16*(1-u))
            el+=math.radians(3*(1-u))
            distance=240*math.exp(math.log(distance/240)*u)
    dr=np.array([math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)])
    eye=target+distance*dr
    return " ".join(f"{n:.7g}" for n in [*eye,*target,spec["fov"],*spec["sun"],*spec["sky"],spec["exposure"],clip,axis])+"\n"


def stills(cfg):
    """Render one image per scene."""
    cfg.media.mkdir(parents=True,exist_ok=True)
    for name in SPECS:
        ref=subprocess.run([cfg.reference,cfg.cache/(name+".bvx"),"1520","900",str(cfg.still_spp)],
                           input=camera(name).encode(),stdout=subprocess.PIPE,check=True)
        subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1520x900",
                        "-i","-","-frames:v","1","-q:v","2",cfg.media/(name+".jpg")],input=ref.stdout,check=True)
        print("Rendered",name,flush=True)


def video(cfg):
    """Render the reel."""
    labels={
        "heliostat":("Hollow optical assembly","232,925 occupied cells",4),
        "abyss":("Cross-section through the reading rooms","Two furnished floors behind the facade",6),
        "kiln":("Excavating the caldera","Displaced strata and buried magma",6),
        "transit":("28 instruments on two orbital rails","1,056,964,608 addressable cells",6),
    }
    # Print labels on a separate strip so that no geometry is obscured.
    with tempfile.TemporaryDirectory() as working:
        wd=Path(working); segments=[]
        for i,(name,spec) in enumerate(SPECS.items()):
            detail,note,seconds=labels[name]
            fps=24; count=seconds*fps
            frames="".join(camera(name,k/(count-1)) for k in range(count))
            label=[("VOLUME ATLAS","32","h-80","16","0xdea77c"),
                   (spec["title"],"32","h-54","33","0xf4f3ef"),
                   (detail,"w-tw-36","h-69","21","0xedede8"),
                   (note,"w-tw-36","h-37","16","0xb9c0be")]
            filters=["scale=1280:626:flags=lanczos","pad=1280:720:0:0:color=0x171b1f",
                     "drawbox=x=0:y=626:w=iw:h=1:color=0x46525b:t=fill"]
            for j,(value,x,y,size,color) in enumerate(label):
                (wd/f"label{j}.txt").write_text(value)
                filters.append(f"drawtext=font=sans-serif:textfile=label{j}.txt:fontcolor={color}:fontsize={size}:x={x}:y={y}")
            seg=wd/f"scene{i}.mp4"; segments.append(seg.name)
            with subprocess.Popen([cfg.reference,cfg.cache/(name+".bvx"),str(cfg.width),str(round(cfg.width*626/1280)),str(cfg.movie_spp)],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE) as ref:
                with subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                    "-s",f"{cfg.width}x{round(cfg.width*626/1280)}","-r",str(fps),"-i","-","-vf",",".join(filters),
                    "-c:v","libx264","-crf","17","-preset","veryfast","-pix_fmt","yuv420p","-threads","2",seg],cwd=wd,stdin=ref.stdout) as enc:
                    ref.stdout.close()
                    # communicate() would try to read stdout after closing above.
                    # FFmpeg drains the frame pipe while the reference process consumes camera lines.
                    ref.stdin.write(frames.encode())
                    ref.stdin.close()
                    if ref.wait() or enc.wait(): raise RuntimeError(f"Could not render {name}")
            print("Encoded",name,flush=True)
        (wd/"shots.txt").write_text("".join(f"file '{s}'\n" for s in segments))
        cfg.movie.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i","shots.txt","-c","copy",
                        "-movflags","+faststart",cfg.movie],cwd=wd,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=SHOW/".cache")
    p.add_argument("--media",type=Path,default=SHOW/"media")
    p.add_argument("--movie",type=Path,default=ROOT/"Volume-Atlas.mp4")
    p.add_argument("--only",choices=["stills","movie","both"],default="both")
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--movie-spp",type=int,default=2)
    p.add_argument("--still-spp",type=int,default=12)
    cfg=p.parse_args()
    for arg in ("reference","cache","media","movie"):
        setattr(cfg,arg,getattr(cfg,arg).resolve())
    if cfg.only!="movie": stills(cfg)
    if cfg.only!="stills": video(cfg)
