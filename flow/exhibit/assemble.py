"""Build the portable Flow Foundry exhibit from a pair of aligned captures per scene.

python assemble.py --media capture_directory --output Flow-Foundry.html
Optional --metrics metrics.json takes {experiment-id: {label: measured-value, ...}}.
Default filenames: ID-beauty.mp4, ID-thermal.mp4, ID.jpg. Override with a
manifest experiment's beautyFile, diagnosticFile and posterFile properties.
"""
from pathlib import Path
import argparse
import base64
import csv
from fractions import Fraction
import json
import math
import subprocess

HERE = Path(__file__).resolve().parent


def probe(path):
    """Read size, frame rate and frame times of a video with ffprobe."""
    if not path.is_file():
        raise ValueError(f"Missing media: {path}")
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "stream=codec_name,width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time",
               "-of", "json", str(path)]
    data = json.loads(subprocess.check_output(command))
    stream = data["streams"][0]
    if stream["codec_name"] != "h264":
        raise ValueError(f"Expected H.264 in {path.name}")
    fps = Fraction(stream["avg_frame_rate"])
    times = [float(f["best_effort_timestamp_time"]) for f in data["frames"]]
    if fps <= 0 or len(times) < 2:
        raise ValueError(f"Invalid frame rate or empty capture: {path}")
    for i, t in enumerate(times):
        if not math.isclose(t, i / float(fps), rel_tol=0, abs_tol=.001):
            raise ValueError(f"Frame {i} does not match the constant timeline: {path}")
    return dict(width=stream["width"], height=stream["height"],
                fpsNumerator=fps.numerator, fpsDenominator=fps.denominator, frames=len(times))


def uri(path, mime):
    """Return a file as a data URI."""
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def telemetry(path, capture):
    """Read the measurements of a capture and check that they match its frames."""
    if not path.is_file():
        return None
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != capture["frames"] or any(int(r["frame"]) != i for i,r in enumerate(rows)):
        raise ValueError(f"{path.name}: telemetry frame indices must match the capture")
    fields = {"step": [int(r["step"]) for r in rows], "time": [float(r["sim_seconds"]) for r in rows],
              "smoke": [int(r["active_smoke_cells"]) for r in rows]}
    if any(n < 0 or not math.isfinite(n) for values in fields.values() for n in values):
        raise ValueError(f"{path.name}: telemetry contains invalid values")
    return fields


def build(media, manifest, output, metrics=None):
    """Check all captures and write the exhibit as one HTML file."""
    config = json.loads(manifest.read_text())
    measured = json.loads(metrics.read_text()) if metrics else {}
    ids = [row["id"] for row in config["experiments"]]
    if not ids or len(ids) != len(set(ids)) or (set(measured) - set(ids)):
        raise ValueError("Invalid experiment IDs or unknown metrics IDs")
    entries = []
    for row in config["experiments"]:
        key = row["id"]
        beauty = media / row.get("beautyFile", key+"-beauty.mp4")
        diagnostic = media / row.get("diagnosticFile", key+"-thermal.mp4")
        poster = media / row.get("posterFile", key+".jpg")
        if row.get("optional") and not any(p.exists() for p in (beauty,diagnostic,poster)):
            continue
        capture = probe(beauty)
        if probe(diagnostic) != capture:
            raise ValueError(f"{key}: channels must share frame count, frame rate and dimensions")
        src = dict(row)
        src["metrics"] = dict(row.get("metrics", {}), **measured.get(key, {}))
        measure = telemetry(media/(key+".csv"),capture)
        if measure:
            src["telemetry"] = measure
        comparison = src.pop("comparison",None)
        if comparison and (media/comparison["file"]).is_file():
            path = media/comparison["file"]
            if probe(path) != capture:
                raise ValueError(f"{key}: baffle test must match the installed capture's frame timeline")
            alt = telemetry(media/(path.stem+".csv"),capture)
            if alt and measure and (alt["step"] != measure["step"] or alt["time"] != measure["time"]):
                raise ValueError(f"{key}: baffle captures have different solver timelines")
            src["comparison"] = dict(**comparison, src=uri(path,"video/mp4"), telemetry=alt)
        entries.append(dict(**src, capture=capture, beautySrc=uri(beauty,"video/mp4"),
                            diagnosticSrc=uri(diagnostic,"video/mp4"), posterSrc=uri(poster,"image/jpeg")))
    if not entries:
        raise ValueError("The exhibit needs at least one captured experiment")
    note = config["solverNote"]
    source = media/"capture-source.json"
    if source.is_file() and json.loads(source.read_text())["backend"] == "cuda":
        note = ("The solver transports heat and smoke and projects velocity against solid voxel "
                "boundaries. These captures were simulated and rendered by the native CUDA backend.")
    data = {"experiments": entries, "solverNote": note}
    plate = HERE/"baffle-study.png"
    if plate.is_file():
        data["plate"] = uri(plate,"image/png")
    payload = json.dumps(data, ensure_ascii=True, separators=(",",":")).replace("<","\\u003c")
    html = (HERE / "index.template.html").read_text()
    for marker, body in {"STYLE":(HERE/"exhibit.css").read_text(), "DATA":"window.FLOW_EXHIBIT="+payload+";",
                         "JS":(HERE/"exhibit.js").read_text()}.items():
        token = "/*__EXHIBIT_"+marker+"__*/"
        if html.count(token) != 1:
            raise ValueError("Missing or repeated template marker " + token)
        html = html.replace(token,body)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"{output}: {len(entries)} synchronized experiments, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=HERE/"experiments.json")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.media,args.manifest,args.output,args.metrics)
