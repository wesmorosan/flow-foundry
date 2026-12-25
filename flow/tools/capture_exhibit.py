"""Generate synchronized study clips and a reel from the executable."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SHOTS = [
    ("ember-loom", ["--preset","ember"], 55, 10),
    ("ember-loom-open", ["--preset","ember","--baffle","open"], 55, 10),
    ("crossdraft", ["--preset","crossdraft"], 100, -14),
    ("counterflow", ["--preset","counterflow"], 100, 19),
    ("fault-kiln", ["--vox",str(ROOT/"assets/models/kiln.vox")], 135, 14),
]
LABELS = {
    "ember-loom": ("The Ember Loom", "Three buoyant jets strike a suspended keel"),
    "crossdraft": ("Crosswind Flume", "Lateral injection through staggered vanes"),
    "counterflow": ("Counterflow Iris", "Opposing jets   /   temperature sweep"),
    "fault-kiln": ("Fault Kiln / Reheated", "An imported voxel model becomes the collision field"),
    "comparison": ("Withdrawing the deflector", "Installed at left   /   withdrawn at right"),
}


def ffmpeg(*args, cwd=None):
    """Run ffmpeg and stop on errors."""
    subprocess.run(["ffmpeg","-v","error","-y",*map(str,args)],cwd=cwd,check=True)


def capture(opt):
    """Render every study clip."""
    opt.output.mkdir(parents=True,exist_ok=True)
    for name,args,warmup,orbit in SHOTS:
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            subprocess.run([opt.exe,"--backend",opt.backend,"--capture",directory,
                            "--width",str(opt.width),"--height",str(opt.height),"--warmup",str(warmup),
                            "--frames",str(opt.frames),"--stride","3","--orbit",str(orbit),
                            "--threads",str(opt.threads),"--mode","beauty" if name.endswith("-open") else "pair",
                            *args],check=True)
            data=list(csv.DictReader((directory/"capture.csv").open()))
            assert len(data)==opt.frames
            shutil.copyfile(directory/"capture.csv",opt.output/(name+".csv"))
            for channel in (["beauty"] if name.endswith("-open") else ["beauty","thermal"]):
                out=(name if name.endswith("-open") else name+"-"+channel)+".mp4"
                ffmpeg("-framerate",opt.fps,"-i",directory/(channel+"-%05d.ppm"),"-c:v","libx264",
                       "-preset","veryfast","-crf","17","-g",opt.fps,"-pix_fmt","yuv420p","-threads","3",
                       "-movflags","+faststart",opt.output/out)
            if not name.endswith("-open"):
                ffmpeg("-i",directory/f"beauty-{opt.frames//2:05d}.ppm","-q:v",2,opt.output/(name+".jpg"))
        print("Saved",name,flush=True)
    (opt.output/"capture-source.json").write_text(json.dumps({"backend": opt.backend}))


def reel(opt):
    """Join the clips into the reel."""
    source = opt.output / "capture-source.json"
    backend = json.loads(source.read_text())["backend"] if source.exists() else opt.backend
    credit = ("CUDA capture   /   native solver and ray tracer" if backend == "cuda"
              else "CPU reference capture   /   shared CUDA kernels")
    with tempfile.TemporaryDirectory() as temp:
        wd=Path(temp); ordered=["ember-loom","comparison","crossdraft","counterflow","fault-kiln"]
        for idx,key in enumerate(ordered):
            paired=key=="comparison"
            files=["ember-loom-beauty.mp4","ember-loom-open.mp4"] if paired else [key+"-beauty.mp4"]
            if key == "counterflow":
                files.append(key+"-thermal.mp4")
            args=[]
            for src in files:args+=["-i",opt.output/src]
            # Full frames retain aspect, including both cameras in the controlled comparison.
            fit = "scale=1280:626:force_original_aspect_ratio=decrease,pad=1280:626:(1280-iw)/2:(626-ih)/2:color=0x101923"
            if paired:
                layout = "[0:v]scale=640:-2[a];[1:v]scale=640:-2[b];[a][b]hstack=2,pad=1280:626:0:(626-ih)/2:color=0x101923"
            elif key == "counterflow":
                duration = float(subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "csv=p=0", str(opt.output/files[0])]))
                edge = f"W*(0.5-0.5*cos(2*PI*T/{duration:.6f}))"
                layout = f"[0:v][1:v]blend=all_expr='if(lt(X,{edge}),B,A)',"+fit
            else:
                layout = "[0:v]"+fit
            layout+=",pad=1280:720:0:0:color=0x11191e,drawbox=x=0:y=626:w=iw:h=1:color=0x536568:t=fill"
            text=[("FLOW FOUNDRY","36",640,15,"0xf5b778"),
                  (LABELS[key][0],"36",665,32,"0xf1f0eb"),
                  (LABELS[key][1],"w-tw-36",652,19,"0xd7dfdb"),
                  (credit,"w-tw-36",683,15,"0x98b0aa")]
            for i,(label,x,y,size,color) in enumerate(text):
                (wd/f"label{i}.txt").write_text(label)
                layout+=f",drawtext=font=sans-serif:textfile=label{i}.txt:x={x}:y={y}:fontsize={size}:fontcolor={color}"
            ffmpeg(*args,"-filter_complex_threads","2","-filter_complex",layout,"-an","-c:v","libx264","-crf","17",
                   "-preset","veryfast","-pix_fmt","yuv420p","-threads","3",f"s{idx}.mp4",cwd=wd)
        (wd/"shots.txt").write_text("".join(f"file 's{i}.mp4'\n" for i in range(len(ordered))))
        ffmpeg("-f","concat","-safe","0","-i","shots.txt","-c","copy","-movflags","+faststart",opt.output/"Flow-Foundry.mp4",cwd=wd)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--backend",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--width",type=int,default=864);p.add_argument("--height",type=int,default=504)
    p.add_argument("--frames",type=int,default=100);p.add_argument("--fps",type=int,default=20)
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--reel-only",action="store_true")
    opt=p.parse_args();opt.output=opt.output.resolve();opt.exe=opt.exe.resolve()
    if not opt.reel_only:capture(opt)
    reel(opt)
