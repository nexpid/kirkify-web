"""Audit two phone exports with matching CSVs. No dependency on Android or adb."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import subprocess

from measure_stills import cv2, quality


def profile(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No samples in {path}")
    for key in rows[0]:
        if key.endswith("_ms"):
            times = sorted(float(row[key]) for row in rows)
            print(key, f"mean {mean(times):.3f}, p95 {times[math.ceil(.95*len(times))-1]:.3f}")
    print("backend", sorted(set((r["backend"], r["swap_nodes"]) for r in rows)))
    return sorted((int(r["pts_us"]), int(r["faces"])) for r in rows)


def packets(path, stream):
    cmd = ["ffprobe", "-v", "error", "-select_streams", stream, "-show_packets",
           "-show_entries", "packet=pts_time,data_hash" if stream == "a:0" else "packet=pts_time",
           "-of", "json"]
    if stream == "a:0":
        cmd.extend(["-show_data_hash", "sha256"])
    return json.loads(subprocess.check_output([*cmd, str(path)])).get("packets", [])


def compare(a, b, samples):
    if len(samples) < 3:
        raise ValueError("Need at least three frames")
    if packets(a, "a:0") != packets(b, "a:0"):
        raise ValueError("Audio differs")
    for path in (a, b):
        pts = sorted(round(float(p["pts_time"])*1e6) for p in packets(path, "v:0"))
        # MP4 muxers may offset the whole track or round to a different timebase.
        if len(pts) != len(samples) or any(abs((t-pts[0])-(s-samples[0][0])) > 100
                                           for t, (s, _) in zip(pts, samples)):
            raise ValueError(f"MP4 timing differs from CSV in {path}")
    usable = [i for i, (_, faces) in enumerate(samples) if faces > 0]
    if len(usable) < 3:
        raise ValueError("Need at least three frames with a swapped face")
    selected = {usable[0], usable[len(usable)//2], usable[-1]}
    left, right = cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))
    passed = True
    try:
        for i in range(len(samples)):
            ok, x = left.read()
            ok2, y = right.read()
            if not ok or not ok2 or x.shape != y.shape:
                raise ValueError(f"Frame size or decoding mismatch at {i}")
            if i in selected:
                ssim, psnr = quality(x, y)
                passed &= ssim >= .96
                print(f"Frame {i}, full frame SSIM {ssim}, PSNR {psnr} dB")
    finally:
        left.release()
        right.release()
    if not passed:
        raise ValueError("SSIM below threshold")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference_csv", type=Path)
    cli.add_argument("candidate_csv", type=Path)
    cli.add_argument("--videos", nargs=2, type=Path, metavar=("REFERENCE", "CANDIDATE"))
    args = cli.parse_args()
    first, second = profile(args.reference_csv), profile(args.candidate_csv)
    if first != second:
        raise ValueError("Different PTS or swapped face counts")
    if args.videos:
        compare(*args.videos, first)
