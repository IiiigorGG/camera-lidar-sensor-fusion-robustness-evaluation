import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calib import Calib

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]


def box_corners(b):
    x, y, z, dx, dy, dz, yaw = b
    xc = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dx / 2
    yc = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * dy / 2
    zc = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz / 2
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.stack([xc, yc, zc], axis=1) @ R.T + np.array([x, y, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="detections/detections.json")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--calib_dir", required=True)
    ap.add_argument("--out", default="annotated")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for entry in json.load(open(args.det)):
        frame = entry["frame"]
        img = cv2.imread(os.path.join(args.image_dir, frame + ".png"))
        calib = Calib(os.path.join(args.calib_dir, frame + ".txt"))
        for obj in entry["objects"]:
            uv, depth, _ = calib.project_velo_to_image(box_corners(obj["box_lidar"]))
            uv = uv.astype(int)
            for a, b in EDGES:
                if depth[a] > 0 and depth[b] > 0:
                    cv2.line(img, tuple(uv[a]), tuple(uv[b]), (0, 255, 0), 1)
            if depth[4] > 0:
                cv2.putText(img, f"{obj['score']:.2f}", tuple(uv[4]), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, frame + ".png"), img)


if __name__ == "__main__":
    main()
