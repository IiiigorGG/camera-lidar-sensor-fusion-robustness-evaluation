import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from calib import Calib
from perturb.camera import darken, rescale
from perturb.pipeline import paint_points, subset_ids
from seg import make_segmenter

GAINS = [0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05, 0.03]
SCALES = [0.67, 0.5, 0.33, 0.25, 0.17, 0.125, 0.09, 0.0625]
TARGETS = [0.75, 0.50, 0.15]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/OpenPCDet/data/kitti_painted")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--gains", type=float, nargs="*", default=GAINS)
    ap.add_argument("--scales", type=float, nargs="*", default=SCALES)
    ap.add_argument("--out", default=str(REPO / "results" / "camera_level_tuning.json"))
    args = ap.parse_args()

    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu

    root = Path(args.root)
    infos = {i["point_cloud"]["lidar_idx"]: i for i in pickle.load(open(root / "kitti_infos_train.pkl", "rb"))}
    ids = subset_ids(sorted(infos), args.frames)
    seg = make_segmenter("maskrcnn", "cuda")
    settings = [("brightness", g, lambda im, g=g: darken(im, g)) for g in args.gains] + \
               [("resolution", s, lambda im, s=s: rescale(im, s)) for s in args.scales]
    clean_sum, sums, n_cars = 0.0, np.zeros(len(settings)), 0
    for k, fid in enumerate(ids):
        a = infos[fid]["annos"]
        boxes = a["gt_boxes_lidar"][a["name"][:len(a["gt_boxes_lidar"])] == "Car"]
        if len(boxes) == 0:
            continue
        pts = np.fromfile(root / "training" / "velodyne" / f"{fid}.bin", dtype=np.float32).reshape(-1, 6)
        calib = Calib(str(root / "training" / "calib" / f"{fid}.txt"))
        img = cv2.imread(str(root / "training" / "image_2" / f"{fid}.png"))
        inside = points_in_boxes_cpu(torch.from_numpy(pts[:, :3]), torch.from_numpy(boxes)).numpy() > 0
        with torch.no_grad():
            clean = paint_points(pts[:, :3], seg(img)[1], calib)
            corrupt = [paint_points(pts[:, :3], seg(f(img))[1], calib) for _, _, f in settings]
        for m in inside:
            if (clean[m] > 0).sum() < 5:
                continue
            n_cars += 1
            clean_sum += clean[m].mean()
            sums += [c[m].mean() for c in corrupt]
        if (k + 1) % 20 == 0:
            print(k + 1, "frames", n_cars, "cars")

    retained = sums / clean_sum
    result = {"frames": len(ids), "cars": n_cars, "table": {}, "chosen": {}}
    for kind in ("brightness", "resolution"):
        rows = [(v, r) for (k_, v, _), r in zip(settings, retained) if k_ == kind]
        print(kind, " ".join(f"{v:g}->{r:.2f}" for v, r in rows))
        result["table"][kind] = {f"{v:g}": float(r) for v, r in rows}
        result["chosen"][kind] = [min(rows, key=lambda vr: abs(vr[1] - t))[0] for t in TARGETS]
        print("  chosen:", result["chosen"][kind])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
