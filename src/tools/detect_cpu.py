import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pcdet_cpu
import cpu_nms
_pcdet_cpu.patch_cpu_nms(cpu_nms.class_agnostic_nms)

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.utils import box_utils, calibration_kitti


class Dummy:
    pass


def build_model(cfg_path, num_point_features=4):
    cfg_abs = os.path.abspath(cfg_path)
    old = os.getcwd()
    os.chdir(os.path.join(os.path.dirname(cfg_abs), "..", ".."))
    cfg_from_yaml_file(cfg_abs, cfg)
    os.chdir(old)
    pc_range = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float32)
    for p in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if p.NAME == "transform_points_to_voxels":
            vs = np.array(p.VOXEL_SIZE, dtype=np.float32)
            max_pts = p.MAX_POINTS_PER_VOXEL
            max_vox = p.MAX_NUMBER_OF_VOXELS["test"]
    grid = np.round((pc_range[3:] - pc_range[:3]) / vs).astype(np.int64)
    if num_point_features is None:
        num_point_features = len(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)

    d = Dummy()
    d.class_names = cfg.CLASS_NAMES
    d.point_cloud_range = pc_range
    d.voxel_size = vs
    d.grid_size = grid
    d.depth_downsample_factor = None
    d.point_feature_encoder = Dummy()
    d.point_feature_encoder.num_point_features = num_point_features
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=d)
    return model, (pc_range, vs, grid, max_pts, max_vox), num_point_features


def voxelize(points, pc_range, voxel_size, grid, max_points, max_voxels):
    m = np.all((points[:, :3] >= pc_range[:3]) & (points[:, :3] < pc_range[3:]), axis=1)
    pts = points[m]
    idx = np.floor((pts[:, :3] - pc_range[:3]) / voxel_size).astype(np.int32)
    idx = np.clip(idx, 0, grid - 1)
    key = idx[:, 0] * (grid[1] * grid[2]) + idx[:, 1] * grid[2] + idx[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    M = min(int(inv.max()) + 1, max_voxels)
    voxels = np.zeros((M, max_points, points.shape[1]), np.float32)
    num = np.zeros(M, np.int32)
    coords = np.zeros((M, 3), np.int32)
    for pi in range(len(pts)):
        vi = inv[pi]
        if vi >= M:
            continue
        coords[vi] = idx[pi][[2, 1, 0]]
        if num[vi] < max_points:
            voxels[vi, num[vi]] = pts[pi]
            num[vi] += 1
    coords4 = np.concatenate([np.zeros((M, 1), np.int32), coords], axis=1)
    return voxels, coords4, num


def to_kitti(pred_boxes, pred_scores, pred_labels, calib_path, image_shape):
    calib = calibration_kitti.Calibration(calib_path)
    boxes_cam = box_utils.boxes3d_lidar_to_kitti_camera(pred_boxes, calib)
    boxes_img = box_utils.boxes3d_kitti_camera_to_imageboxes(boxes_cam, calib, image_shape)
    names = np.array(cfg.CLASS_NAMES)[pred_labels - 1]
    alpha = -np.arctan2(-pred_boxes[:, 1], pred_boxes[:, 0]) + boxes_cam[:, 6]
    lines = []
    for i in range(len(pred_boxes)):
        b, d, l = boxes_img[i], boxes_cam[i, 3:6], boxes_cam[i, 0:3]
        lines.append("%s -1 -1 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f" % (
            names[i], alpha[i], b[0], b[1], b[2], b[3],
            d[1], d[2], d[0], l[0], l[1], l[2], boxes_cam[i, 6], pred_scores[i]))
    return lines


def run(model, vox_args, num_feat, args):
    os.makedirs(args.out, exist_ok=True)
    model.cpu().eval()
    bins = [args.bin] if args.bin else sorted(glob.glob(os.path.join(args.bin_dir, "*.bin")))[:args.n]
    all_dets = []
    for bp in bins:
        frame = os.path.splitext(os.path.basename(bp))[0]
        pts = np.fromfile(bp, np.float32).reshape(-1, 6)[:, :num_feat]
        voxels, coords, num = voxelize(pts, *vox_args)
        batch = {"voxels": torch.from_numpy(voxels), "voxel_coords": torch.from_numpy(coords),
                 "voxel_num_points": torch.from_numpy(num), "batch_size": 1}
        with torch.no_grad():
            pred_dicts, _ = model(batch)
        boxes = pred_dicts[0]["pred_boxes"].numpy()
        scores = pred_dicts[0]["pred_scores"].numpy()
        labels = pred_dicts[0]["pred_labels"].numpy()
        keep = (scores >= args.score) & (np.array(cfg.CLASS_NAMES)[labels - 1] == "Car")
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

        img_shape = cv2.imread(os.path.join(args.image_dir, frame + ".png")).shape[:2]
        lines = to_kitti(boxes, scores, labels, os.path.join(args.calib_dir, frame + ".txt"), np.array(img_shape))
        with open(os.path.join(args.out, frame + ".txt"), "w") as f:
            f.write("\n".join(lines))

        objs = [{"class": "Car", "score": float(scores[i]), "box_lidar": boxes[i, :7].tolist()}
                for i in range(len(boxes))]
        all_dets.append({"frame": frame, "objects": objs})
        print(frame, len(objs), "cars")

    with open(os.path.join(args.out, "detections.json"), "w") as f:
        json.dump(all_dets, f, indent=1)


def parse_args(default_out):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="third_party/OpenPCDet/tools/cfgs/kitti_models/pointpillar.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bin", default="")
    ap.add_argument("--bin_dir", default="")
    ap.add_argument("--calib_dir", required=True)
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--out", default=default_out)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args("detections")
    model, vox_args, num_feat = build_model(args.cfg)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state.get("model_state", state), strict=False)
    run(model, vox_args, num_feat, args)
