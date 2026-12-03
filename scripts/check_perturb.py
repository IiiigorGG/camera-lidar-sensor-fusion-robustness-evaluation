import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from calib import Calib
from perturb.extrinsics import corrupt_v2c
from perturb.levels import param
from perturb.lidar import beam_reduction_mask, estimate_rings
from perturb.pipeline import CorruptionSpec, SegMapCache, corrupt_points, paint_points, subset_ids
from perturb.seeding import rng_for

ROOT = Path("/root/OpenPCDet/data/kitti_painted")
cache = SegMapCache(ROOT / "segcache")


def frame_ids(split, n):
    ids = [s.strip() for s in open(ROOT / "ImageSets" / f"{split}.txt") if s.strip()]
    return subset_ids(ids, n)


def load(fid):
    return np.fromfile(ROOT / "training" / "velodyne" / f"{fid}.bin", dtype=np.float32).reshape(-1, 6)


def calib_path(fid):
    return ROOT / "training" / "calib" / f"{fid}.txt"


def corrupt(p, fid, tag):
    return corrupt_points(p, fid, CorruptionSpec.parse(tag), calib_path(fid), cache)


def check_rings(args):
    ids = frame_ids(args.split, args.frames)
    counts, bad = [], 0
    for fid in ids:
        p = load(fid)
        ring = estimate_rings(p[:, :3])
        n = int(ring.max()) + 1
        counts.append(n)
        el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
        med = np.array([np.median(el[ring == r]) for r in range(n)])
        if np.any(np.diff(med) > 0.3):
            bad += 1
    counts = np.array(counts)
    print("frames with 64 rings:", (counts == 64).sum(), "of", len(ids), "non monotone:", bad)
    return (counts == 64).mean() > 0.99 and bad <= 0.01 * len(ids)


def check_isolation(args):
    ids = subset_ids([f for f in frame_ids("val", 0) if cache.path("clean", f).exists()], args.frames)
    ok = True
    for fid in ids:
        p = load(fid)
        before = p.copy()
        for tag in ["gaussian_noise@3", "beam_reduction@3"]:
            ok &= corrupt(p, fid, tag).tobytes() == corrupt(p, fid, tag).tobytes()
        ok &= p.tobytes() == before.tobytes()
        m = beam_reduction_mask(p[:, :3], 2)
        ok &= corrupt(p, fid, "beam_reduction@2").tobytes() == p[m].tobytes()
        out = corrupt(p, fid, "camera_dead@1")
        ok &= out[:, :4].tobytes() == p[:, :4].tobytes() and np.all(out[:, 5] == 0) and np.all(out[:, 4] == 1)
        for tag in ["calib_misalign@3", "calib_translate@3", "brightness@3", "resolution@3"]:
            ok &= corrupt(p, fid, tag)[:, :4].tobytes() == p[:, :4].tobytes()
        a = corrupt(p, fid, "gaussian_noise@2")
        b = corrupt(p, fid, "gaussian_noise@2+brightness@2")
        ok &= a[:, :3].tobytes() == b[:, :3].tobytes()
    v = Calib(str(calib_path(ids[0]))).V2C
    for sev in (1, 2, 3):
        t = corrupt_v2c("calib_translate", v, sev, rng_for("calib_translate", sev, ids[0]))
        ok &= np.allclose(t[:3, :3], v[:3, :3]) and np.allclose(t[3], v[3])
        ok &= abs(np.linalg.norm(t[:3, 3] - v[:3, 3]) - param("calib_translate", "trans_norm_m", sev)) < 1e-9
    p = load(ids[0])
    a = corrupt(p, ids[0], "gaussian_noise@1")
    b = corrupt(p, ids[0], "gaussian_noise@2")
    ratio = (b[:, :3] - p[:, :3]).std() / (a[:, :3] - p[:, :3]).std()
    print("noise std ratio", ratio)
    return ok and abs(ratio - 3.0) < 0.05


def check_cache(args):
    n_bad, n_pts = 0, 0
    for fid in frame_ids("val", args.frames):
        p = load(fid)
        s = paint_points(p[:, :3], cache.load("clean", fid), Calib(str(calib_path(fid))))
        n_bad += int((np.abs(s - p[:, 5]) > 1e-2).sum())
        n_pts += len(p)
    print(n_bad, "of", n_pts, "points differ")
    return n_bad <= 1e-4 * n_pts


def load_dataset_cfg():
    os.chdir("/root/OpenPCDet/tools")
    sys.path.insert(0, os.getcwd())
    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar_painted_car.yaml", cfg)
    return cfg


def check_guard(args):
    cfg = load_dataset_cfg()
    from perturb.dataset import CorruptedKittiDataset
    cfg.DATA_CONFIG.CORRUPTION = "gaussian_noise@1"
    try:
        CorruptedKittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=True)
    except RuntimeError:
        return True
    return False


def check_fusion(args):
    import torch
    cfg = load_dataset_cfg()
    from pcdet.datasets.kitti import kitti_utils
    from perturb.camera import IMAGE_CORRUPTIONS
    from perturb.dataset import CorruptedKittiDataset
    dc = cfg.DATA_CONFIG
    dc.GET_ITEM_LIST = ["points", "images", "calib_matricies"]
    dc.FRAME_SUBSET = args.frames or 500
    dc.CORRUPTION = "clean"
    clean = CorruptedKittiDataset(dc, cfg.CLASS_NAMES, training=False)
    ok = True
    for tag in ["calib_misalign@3+brightness@2", "resolution@3", "camera_dead@1",
                "gaussian_noise@2+calib_misalign@1", "calib_translate@3", "brightness@1+calib_translate@1"]:
        dc.CORRUPTION = tag
        ds = CorruptedKittiDataset(dc, cfg.CLASS_NAMES, training=False)
        spec = ds.spec
        for i in range(0, len(ds), max(1, len(ds) // 5)):
            d0, d1 = clean[i], ds[i]
            fid = d0["frame_id"]
            ok &= np.array_equal(d0["gt_boxes"], d1["gt_boxes"])
            img0 = clean.get_image(fid)
            if spec.camera and spec.camera[0] == "camera_dead":
                ok &= not d1["images"].any()
            elif spec.camera:
                bgr = np.ascontiguousarray(np.round(img0[..., ::-1] * 255).astype(np.uint8))
                want = IMAGE_CORRUPTIONS[spec.camera[0]](bgr, spec.camera[1])[..., ::-1] / 255.0
                ok &= np.abs(d1["images"] - want).max() < 1e-6
            else:
                ok &= np.array_equal(d1["images"], img0)
            if spec.calib:
                name, sev = spec.calib
                want = corrupt_v2c(name, Calib(str(calib_path(fid))).V2C, sev, rng_for(name, sev, fid))[:3]
                ok &= np.abs(d1["calib"].V2C - want).max() < 1e-5
                ok &= np.allclose(d1["trans_lidar_to_cam"], kitti_utils.calib_to_matricies(d1["calib"])[0])
            else:
                ok &= np.array_equal(d1["calib"].V2C, d0["calib"].V2C)
            boxes = torch.from_numpy(d0["gt_boxes"][:, :7]).float()
            pred = [{"pred_boxes": boxes, "pred_scores": torch.ones(len(boxes)),
                     "pred_labels": torch.ones(len(boxes), dtype=torch.long)}]
            outs = []
            for ds_, d in ((clean, d0), (ds, d1)):
                batch = {"frame_id": np.array([fid]), "calib": [d["calib"]],
                         "image_shape": torch.from_numpy(np.array([d["image_shape"]]))}
                outs.append(ds_.generate_prediction_dicts(batch, pred, cfg.CLASS_NAMES)[0])
            ok &= np.allclose(outs[0]["location"], outs[1]["location"])
            ok &= np.allclose(outs[0]["bbox"], outs[1]["bbox"])
        print(tag, ok)
    dc.GET_ITEM_LIST = ["points"]
    dc.CORRUPTION = "calib_misalign@3"
    ds = CorruptedKittiDataset(dc, cfg.CLASS_NAMES, training=False)
    ok &= not ds.misalign_model_calib
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["rings", "isolation", "cache", "guard", "fusion"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--frames", type=int, default=0)
    args = ap.parse_args()
    ok = globals()["check_" + args.check](args)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
