"""Single stationary KITTI tracking excerpt. No source frames or labels are bundled."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from engines import Yolo
from evaluate import match
from vision import analyze, detector, overlap

START, STOP, FPS = 50, 150, 10


def calibrate(projection, xyz, size):
    """Fit Y=aX+bZ+c and project the four road corners using KITTI P2."""
    x, y, z = np.asarray(xyz).T
    design = np.column_stack((x, z, np.ones_like(x)))
    plane, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < 3:
        raise ValueError("Insufficient plane coverage")
    pixels = np.float64(
        [[25, 210], [size[0] - 26, 210], [size[0] - 26, 345], [25, 345]]
    )
    transform = projection @ np.array([[1, 0, 0], plane, [0, 1, 0], [0, 0, 1]])
    world = cv.perspectiveTransform(pixels[None], np.linalg.inv(transform))[0]
    config = dict(size=size, pixels=pixels.tolist(), metres=world.tolist(), radii_m={})
    return config, plane


def benchmark(root, out, engine):
    motion = np.loadtxt(root / "oxts/0006.txt")[:STOP]
    max_speed = float(np.linalg.norm(motion[:, 6:8], axis=1).max())
    if len(motion) != STOP or max_speed > 0.15 or np.ptp(motion[:, 5]) > 0.01:
        raise ValueError("Expected near-stationary sequence 0006")
    p2 = next(
        l
        for l in (root / "calib/0006.txt").read_text().splitlines()
        if l.startswith("P2:")
    )
    projection = np.array(p2.split()[1:], float).reshape(3, 4)
    frames = root / "image_02/0006"

    def read(n):
        frame = cv.imread(str(frames / f"{n:06d}.png"))
        if frame is None:
            raise ValueError(f"Missing frame {n}")
        return frame

    size = read(0).shape[1::-1]
    truth = {n: [] for n in range(START, STOP)}
    locations = {}
    heights = {}
    fit = []
    for line in (root / "label_02/0006.txt").read_text().splitlines():
        row = line.split()
        n, key = int(row[0]), row[1]
        if row[2] != "Car" or n >= STOP:
            continue
        xyz = np.array(row[13:16], float)
        if n < START:
            if 6 < xyz[2] < 45:
                fit.append(xyz)
            continue
        heights[n, key] = xyz[1]
        locations[n, key] = xyz[[0, 2]]
        box = np.array(row[6:10], float)
        if box[3] - box[1] >= 25:
            truth[n].append((key, "car", box))
    config, plane = calibrate(projection, fit, size)
    out.mkdir(parents=True, exist_ok=True)
    calibration = out / "calibration.json"
    calibration.write_text(json.dumps(config, indent=2))
    byte = None if engine == "tensorflow" else 0.30
    model = detector(0.66) if byte is None else Yolo(byte, engine == "coreml", True)
    analyze(
        (read(n) for n in range(STOP)),
        FPS,
        model,
        out,
        0.8,
        18,
        False,
        byte=byte,
        calibration=calibration,
    )
    pred = {n: [] for n in truth}
    estimates = {}
    with (out / "tracks.csv").open() as f:
        for r in csv.DictReader(f):
            n, key = int(r["frame"]), r["id"]
            box = np.array([r[k] for k in ("left", "top", "right", "bottom")], float)
            if n in truth and r["label"] == "car" and box[3] - box[1] >= 25:
                pred[n].append((key, "car", box))
                if r["speed_kmh"]:
                    estimates[n, key] = (
                        np.array([r["x_m"], r["y_m"]], float),
                        float(r["speed_kmh"]),
                    )
    results = match(truth, pred)
    results.update(
        engine=engine, calibration_points=len(fit), max_platform_mps=max_speed
    )
    position_errors, speed_errors = [], []
    ground_errors = []
    for n, targets in truth.items():
        guesses = pred[n]
        for key, _, _ in targets:
            x, z = locations[n, key]
            if 7 <= z <= 32:
                y = float(heights[n, key])
                ground_errors.append(abs(y - plane @ [x, z, 1]))
        if not guesses or not targets:
            continue
        scores = np.array(
            [[overlap(a, b) for _, _, b in guesses] for _, _, a in targets]
        )
        for i, j in zip(
            *linear_sum_assignment(
                np.where(scores >= 0.5, scores + min(scores.shape) + 1, 0),
                maximize=True,
            )
        ):
            key = targets[i][0]
            value = estimates.get((n, guesses[j][0]))
            if scores[i, j] < 0.5 or value is None:
                continue
            pos, speed = value
            position_errors.append(float(np.linalg.norm(pos - locations[n, key])))
            if (n - 6, key) in locations:
                reference = (
                    np.linalg.norm(locations[n, key] - locations[n - 6, key])
                    * FPS
                    / 6
                    * 3.6
                )
                speed_errors.append(abs(float(reference) - speed))
    for name, values in [
        ("plane_height_m", ground_errors),
        ("position_m", position_errors),
        ("speed_kmh", speed_errors),
    ]:
        results[name] = dict(
            count=len(values),
            mae=float(np.mean(values)) if values else None,
            median=float(np.median(values)) if values else None,
        )
    (out / "validation.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("training", type=Path)
    parser.add_argument(
        "--engine", choices=["tensorflow", "yolo", "coreml"], default="yolo"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.training, args.out, args.engine), indent=2))
