"""Optional road-plane analytics, independent of image-plane candidate scoring."""

import csv
import json
from itertools import combinations
from math import sqrt

import cv2 as cv
import numpy as np


def ttc(delta, velocity, radius):
    """First contact of two constant-velocity disks, in seconds."""
    c = delta @ delta - radius**2
    if c <= 0:
        return 0.0
    a, b = velocity @ velocity, delta @ velocity
    disc = b * b - a * c
    if a <= 1e-9 or b >= 0 or disc < 0:
        return None
    return float((-b - sqrt(disc)) / a)


class Road:
    def __init__(self, config):
        self.size = tuple(config["size"])
        self.area = np.asarray(config["pixels"], np.float32)
        world = np.asarray(config["metres"], np.float32)
        for points in (self.area, world):
            if (
                points.shape != (4, 2)
                or not np.isfinite(points).all()
                or not cv.isContourConvex(points)
                or cv.contourArea(points) < 1e-6
            ):
                raise ValueError(
                    "Use four corresponding convex corners in perimeter order"
                )
        self.matrix = cv.getPerspectiveTransform(self.area, world)
        self.radii = config["radii_m"]
        if any(not np.isfinite(x) or x <= 0 for x in self.radii.values()):
            raise ValueError("Radii must be finite and positive")
        self.zones = {
            k: np.asarray(v, np.float32) for k, v in config.get("zones_m", {}).items()
        }
        self.active, self.departed = {}, {}

    def motion(self, track):
        if not track.ready:
            return None
        times, points = zip(*track.history)
        if any(cv.pointPolygonTest(self.area, tuple(p), False) < 0 for p in points):
            return None
        pos = cv.perspectiveTransform(np.asarray(points, float)[None], self.matrix)[0]
        dt = np.array(times) - np.mean(times)
        return pos[-1], dt @ pos / (dt @ dt)

    def visits(self, t, positions):
        for name, zone in self.zones.items():
            inside = {
                i
                for i, p in positions.items()
                if cv.pointPolygonTest(zone, tuple(p), False) >= 0
            }
            previous = self.active.get(name, set())
            # A missing track cannot establish a zone exit.
            if previous - positions.keys():
                self.departed.pop(name, None)
            for i in sorted((previous - inside) & positions.keys()):
                self.departed[name] = (i, t)
            if not (inside & previous) and name in self.departed:
                last, exit_time = self.departed[name]
                for i in sorted(inside - previous):
                    if last != i:
                        yield (name, last, i, exit_time, t, t - exit_time)
                if inside:
                    del self.departed[name]
            self.active[name] = inside


class Diagnostics:
    def __init__(self, out, config=None, flow=False, lanes=False):
        self.road = Road(json.loads(config.read_text())) if config else None
        self.flow, self.lanes = flow, lanes
        self.gray = None
        self.files = []
        self.rows = self.table(
            out,
            "tracks",
            "frame time_s id label left top right bottom vx_px_s vy_px_s flow_px_s x_m y_m speed_kmh",
        )
        self.contacts = self.table(out, "contacts", "time_s first second ttc_s")
        self.pet = self.table(out, "zones", "zone first second exit_s entry_s pet_s")
        self.lines = self.table(out, "lines", "frame x1 y1 x2 y2") if lanes else None

    def table(self, out, name, header):
        f = (out / (name + ".csv")).open("w", newline="")
        self.files.append(f)
        writer = csv.writer(f)
        writer.writerow(header.split())
        return writer

    def close(self):
        for f in self.files:
            f.close()

    def step(self, frame, n, fps, tracks, horizon):
        t = n / fps
        velocities = {}
        if self.flow or self.lanes:
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if self.flow and self.gray is not None and tracks:
                points = np.float32([a.p for a in tracks.values()])
                old, valid, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, points, None)
                for i, offset, ok in zip(tracks, points - old, valid.ravel()):
                    if ok:
                        velocities[i] = round(float(np.linalg.norm(offset) * fps), 2)
            self.gray = gray
            if self.lanes:
                h, w = gray.shape
                mask = cv.inRange(frame, (160, 160, 160), (255, 255, 255))
                mask[: h // 2] = 0
                lines = cv.HoughLinesP(
                    cv.Canny(mask, 50, 150),
                    1,
                    np.pi / 180,
                    30,
                    minLineLength=w * 0.06,
                    maxLineGap=w * 0.02,
                )
                if lines is not None:
                    for x, y, r, b in lines[:, 0]:
                        if abs(y - b) > 0.25 * abs(x - r):
                            self.lines.writerow((n, x, y, r, b))
                            cv.line(frame, (x, y), (r, b), (238, 166, 85), 1)
        if self.road and self.road.size != frame.shape[1::-1]:
            raise ValueError("Calibration resolution does not match this video")
        world = {}
        for i, a in tracks.items():
            motion = self.road.motion(a) if self.road else None
            fields = ("", "", "")
            if motion is not None:
                world[i] = motion
                p, v = motion
                fields = (*p, np.linalg.norm(v) * 3.6)
            self.rows.writerow(
                (n, t, i, a.label, *a.box, *a.v, velocities.get(i, ""), *fields)
            )
        if self.road:
            self.pet.writerows(
                self.road.visits(t, {i: p for i, (p, v) in world.items()})
            )
            for i, j in combinations(world, 2):
                p, u = world[i]
                q, v = world[j]
                radii = [self.road.radii.get(tracks[k].label) for k in (i, j)]
                if None not in radii:
                    seconds = ttc(q - p, v - u, sum(radii))
                    if seconds is not None and seconds <= horizon:
                        self.contacts.writerow((t, i, j, seconds))
