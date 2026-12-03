import copy
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extrinsics import corrupt_v2c
from .levels import SENSOR
from .lidar import beam_reduction_mask, gaussian_noise
from .seeding import rng_for

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib import Calib


@dataclass(frozen=True)
class CorruptionSpec:
    lidar: tuple = None
    camera: tuple = None
    calib: tuple = None

    @classmethod
    def parse(cls, text):
        if not text or text == "clean":
            return cls()
        groups = {}
        for part in text.split("+"):
            name, _, sev = part.partition("@")
            groups[SENSOR[name]] = (name, int(sev or 1))
        return cls(**groups)

    @property
    def active(self):
        return any((self.lidar, self.camera, self.calib))

    @property
    def tag(self):
        parts = [f"{g[0]}@{g[1]}" for g in (self.lidar, self.camera, self.calib) if g]
        return "+".join(parts) if parts else "clean"

    @property
    def sensors(self):
        names = [g for g, v in (("lidar", self.lidar), ("camera", self.camera), ("calib", self.calib)) if v]
        return "+".join(names) or "none"

    @property
    def segmap_tag(self):
        return f"{self.camera[0]}_{self.camera[1]}" if self.camera else "clean"


class SegMapCache:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, tag, frame_id):
        return self.root / tag / f"{frame_id}.npz"

    def load(self, tag, frame_id):
        with np.load(self.path(tag, frame_id)) as z:
            return z["s_car"]

    def load_boxes(self, tag, frame_id):
        with np.load(self.path(tag, frame_id)) as z:
            return z["boxes"], z["scores"]

    def complete(self, tag, frame_id):
        p = self.path(tag, frame_id)
        if not p.exists():
            return False
        with np.load(p) as z:
            return "boxes" in z.files

    def save(self, tag, frame_id, s_car, boxes, scores):
        p = self.path(tag, frame_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, s_car=s_car.astype(np.float16), boxes=boxes.astype(np.float32),
                            scores=scores.astype(np.float32))


def paint_points(xyz, s_car_map, calib):
    h, w = s_car_map.shape
    uv, _, front = calib.project_velo_to_image(xyz)
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    keep = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    s_car = np.zeros(len(xyz), dtype=np.float32)
    s_car[keep] = s_car_map[v[keep], u[keep]]
    return s_car


def corrupt_points(points, frame_id, spec, calib_path, segcache):
    if not spec.active:
        return points
    pts = points.copy()
    moved = False
    if spec.lidar:
        name, sev = spec.lidar
        if name == "gaussian_noise":
            pts[:, :3] = gaussian_noise(pts[:, :3], sev, rng_for(name, sev, frame_id))
            moved = True
        else:
            pts = pts[beam_reduction_mask(pts[:, :3], sev)]

    if spec.camera and spec.camera[0] == "camera_dead":
        pts[:, 4], pts[:, 5] = 1.0, 0.0
        return pts

    if moved or spec.camera or spec.calib:
        calib = Calib(str(calib_path))
        if spec.calib:
            name, sev = spec.calib
            calib = copy.copy(calib)
            calib.V2C = corrupt_v2c(name, calib.V2C, sev, rng_for(name, sev, frame_id))
        s_car = paint_points(pts[:, :3], segcache.load(spec.segmap_tag, frame_id), calib)
        pts[:, 4] = 1.0 - s_car
        pts[:, 5] = s_car
    return pts


def subset_ids(ids, n):
    ids = list(ids)
    if n <= 0 or n >= len(ids):
        return ids
    pick = np.unique(np.round(np.linspace(0, len(ids) - 1, n)).astype(int))
    return [ids[i] for i in pick]
