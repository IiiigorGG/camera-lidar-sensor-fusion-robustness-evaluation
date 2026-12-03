import copy
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

ZOO_CFG = "cfgs/kitti_models/pointpillar_lidar_only_eval.yaml"
ZOO_CKPT = "../checkpoints/pointpillar_7728.pth"
CLOCS_DIR = Path("/root/OpenPCDet/data/kitti_painted/clocs")


def setup_pcdet():
    sys.path.insert(0, os.getcwd())
    import kitti_eval_cpu
    kitti_eval_cpu.load_kitti_eval()
    from perturb.dataset import register
    register()


def load_cfg():
    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file(ZOO_CFG, cfg)
    cfg.DATA_CONFIG.DATASET = "CorruptedKittiDataset"
    return cfg


def make_dataset(cfg, split, corruption="clean", frames=0, logger=None, batch_size=1, workers=0):
    from pcdet.datasets import build_dataloader
    dcfg = copy.deepcopy(cfg.DATA_CONFIG)
    dcfg.DATA_SPLIT["test"] = split
    dcfg.INFO_PATH["test"] = [f"kitti_infos_{split}.pkl"]
    dcfg.CORRUPTION = corruption
    dcfg.FRAME_SUBSET = frames
    ds, loader, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=batch_size,
                                     dist=False, workers=workers, logger=logger, training=False)
    return ds, loader


def cands_path(split, lidar_tag):
    return CLOCS_DIR / "cands" / f"{split}_{lidar_tag}.npz"


def lidar_tag(spec):
    return "%s@%d" % spec.lidar if spec.lidar else "clean"


def load_cands(path):
    z = np.load(path)
    boxes, scores = z["boxes"], z["scores"]
    out, o = {}, 0
    for fid, n in zip(z["frame_ids"], z["counts"]):
        out[str(fid)] = (boxes[o:o + n], scores[o:o + n])
        o += n
    return out


def gt_boxes(info):
    gt = info["annos"]["gt_boxes_lidar"]
    names = info["annos"]["name"][:len(gt)]
    return gt[names == "Car"], gt[names == "Van"]


def detections_2d(ds, spec, fid):
    if spec.camera and spec.camera[0] == "camera_dead":
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return ds.segcache.load_boxes(spec.segmap_tag, fid)


def calibs(ds, spec, fid):
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    clean = KittiDataset.get_calib(ds, fid)
    return (ds.misaligned_calib(clean, fid) if spec.calib else clean), clean
