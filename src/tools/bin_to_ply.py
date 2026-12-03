import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib import Calib

PLY_HEADER = ("ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")


def render_overlay(image_bgr, calib, xyz, s_car, thresh=0.3):
    h, w = image_bgr.shape[:2]
    uv, depth, front = calib.project_velo_to_image(xyz)
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    keep = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ov = image_bgr.copy()
    idx = np.where(keep)[0]
    for i in idx[np.argsort(s_car[idx])]:
        if s_car[i] > thresh:
            cv2.circle(ov, (u[i], v[i]), 2, (0, 0, int(min(120 + 135 * s_car[i], 255))), -1)
        else:
            cv2.circle(ov, (u[i], v[i]), 1, (70, 70, 70), -1)
    return ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--calib_dir", required=True)
    args = ap.parse_args()

    a = np.fromfile(args.inp, np.float32).reshape(-1, 6)
    xyz, s_car = a[:, :3], a[:, 5]
    t = np.clip(s_car, 0.0, 1.0)[:, None]
    rgb = (np.array([80, 80, 80]) * (1 - t) + np.array([255, 0, 0]) * t).astype(np.uint8)

    verts = np.empty(len(a), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("r", "u1"), ("g", "u1"), ("b", "u1")])
    verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    verts["r"], verts["g"], verts["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(args.out, "wb") as f:
        f.write(PLY_HEADER.format(n=len(a)).encode("ascii"))
        f.write(verts.tobytes())

    frame = os.path.splitext(os.path.basename(args.inp))[0]
    img = cv2.imread(os.path.join(args.image_dir, frame + ".png"))
    calib = Calib(os.path.join(args.calib_dir, frame + ".txt"))
    cv2.imwrite(os.path.splitext(args.out)[0] + ".png", render_overlay(img, calib, xyz, s_car))
    print(len(a), "points,", int((s_car > 0.5).sum()), "car points")


if __name__ == "__main__":
    main()
