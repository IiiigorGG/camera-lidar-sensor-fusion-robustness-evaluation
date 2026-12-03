import argparse
import os

import cv2
import numpy as np
import torch

from calib import Calib
from seg import make_segmenter


def paint_frame(frame, image_dir, velodyne_dir, calib_dir, out, segmenter, car_idx, width=4):
    image = cv2.imread(f"{image_dir}/{frame}.png")
    h, w = image.shape[:2]
    calib = Calib(f"{calib_dir}/{frame}.txt")
    velo = np.fromfile(f"{velodyne_dir}/{frame}.bin", dtype=np.float32).reshape(-1, width)[:, :4]
    velo = np.ascontiguousarray(velo)
    probs = segmenter(image)
    n = velo.shape[0]

    uv, depth, front = calib.project_velo_to_image(velo[:, :3])
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    keep = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    s_car = np.zeros(n, dtype=np.float32)
    s_car[keep] = probs[car_idx, v[keep], u[keep]]

    painted = np.empty((n, 6), dtype=np.float32)
    painted[:, :4] = velo
    painted[:, 4] = 1.0 - s_car
    painted[:, 5] = s_car
    painted.tofile(f"{out}/{frame}.bin")
    return n, int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kitti/training")
    ap.add_argument("--image_dir", default="")
    ap.add_argument("--velodyne_dir", default="")
    ap.add_argument("--calib_dir", default="")
    ap.add_argument("--velodyne_width", type=int, default=4)
    ap.add_argument("--out", default="data/kitti_painted/training/velodyne")
    ap.add_argument("--split", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seg", default="maskrcnn")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    segmenter = make_segmenter(args.seg, device)
    car_idx = segmenter.names.index("car")

    image_dir = args.image_dir or f"{args.data}/image_2"
    velodyne_dir = args.velodyne_dir or f"{args.data}/velodyne"
    calib_dir = args.calib_dir or f"{args.data}/calib"

    if args.split:
        frames = [l.strip() for l in open(args.split) if l.strip()]
    else:
        frames = sorted(f[:-4] for f in os.listdir(image_dir) if f.endswith(".png"))
    if args.limit:
        frames = frames[:args.limit]

    print(f"painting {len(frames)} frames with {args.seg} on {device}")
    for i, fr in enumerate(frames):
        n, k = paint_frame(fr, image_dir, velodyne_dir, calib_dir, args.out, segmenter, car_idx,
                           args.velodyne_width)
        if i % 50 == 0:
            print(i, fr, n, k)
    print("done")


if __name__ == "__main__":
    main()
