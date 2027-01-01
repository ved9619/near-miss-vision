"""Run the real DeepStream pipeline and check its output on an NVIDIA host."""

import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2 as cv


def verify(folder, expected):
    metrics = json.loads((folder / "metrics.json").read_text())
    if metrics["source"] != "DEEPSTREAM" or metrics["frames"] != expected:
        raise ValueError("Wrong source or incomplete replay")
    with (folder / "tracks.csv").open() as stream:
        counts = Counter(row["id"] for row in csv.DictReader(stream))
    if max(counts.values(), default=0) < 3:
        raise ValueError("No road-user ID lasted at least three frames")
    video = cv.VideoCapture(str(folder / "review.mp4"))
    try:
        frames = 0
        while video.read()[0]:
            frames += 1
    finally:
        video.release()
    if frames != expected or not (folder / "index.html").is_file():
        raise ValueError("Incomplete dashboard or video")
    return dict(
        frames=frames, identities=len(counts), longest_track=max(counts.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not shutil.which("deepstream-app"):
        parser.error("Requires deepstream-app on an NVIDIA Linux or Jetson host")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "deepstream.log").open("w") as log:
        subprocess.run(
            ["deepstream-app", "--version-all"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        subprocess.run(
            ["sh", "deepstream.sh", "docs/a40-input.mp4", str(args.out)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    summary = verify(args.out, 150)
    (args.out / "verification.json").write_text(json.dumps(summary, indent=2))
    print(summary)
