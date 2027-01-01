"""Evaluate labelled frames using one-to-one same-class IoU matching."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def load(path):
    frames = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            frame = frames[int(row["frame"])]
            if row["label"]:
                box = np.array(
                    [float(row[k]) for k in ("left", "top", "right", "bottom")]
                )
                if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                    raise ValueError("Invalid box")
                frame.append((row["id"], row["label"], box))
    return frames


def match(truth, predicted, threshold=0.5):
    from vision import overlap

    hits = misses = extras = switches = 0
    last = {}
    for n, objects in sorted(truth.items()):
        guesses = predicted.get(n, [])
        cost = np.zeros((len(objects), len(guesses)))
        for i, (_, a, box) in enumerate(objects):
            for j, (_, b, other) in enumerate(guesses):
                score = overlap(box, other)
                if a == b and score >= threshold:
                    cost[i, j] = 1 + min(cost.shape) + score
        rows, cols = linear_sum_assignment(cost, maximize=True)
        count = 0
        for i, j in zip(rows, cols):
            if cost[i, j]:
                count += 1
                key = objects[i][0]
                identity = guesses[j][0]
                if key in last and identity != last[key]:
                    switches += 1
                last[key] = identity
        hits += count
        misses += len(objects) - count
        extras += len(guesses) - count
    return dict(
        labelled_frames=len(truth),
        tp=hits,
        fp=extras,
        fn=misses,
        id_switches=switches,
        precision=hits / (hits + extras) if hits + extras else None,
        recall=hits / (hits + misses) if hits + misses else None,
        mota=1 - (extras + misses + switches) / (hits + misses)
        if hits + misses
        else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("truth")
    parser.add_argument("tracks")
    args = parser.parse_args()
    print(json.dumps(match(load(args.truth), load(args.tracks)), indent=2))
