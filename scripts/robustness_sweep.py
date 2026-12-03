import argparse
import csv
import datetime
import fcntl
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import kitti_eval_cpu
from perturb.pipeline import CorruptionSpec

SEV = (1, 2, 3)
LIDAR = [f"{n}@{s}" for n in ("gaussian_noise", "beam_reduction") for s in SEV]
CAMERA = [f"{n}@{s}" for n in ("brightness", "resolution") for s in SEV]
CALIB = [f"{n}@{s}" for n in ("calib_misalign", "calib_translate") for s in SEV]
COMBOS = [f"gaussian_noise@{s}+brightness@{s}" for s in SEV] + \
         [f"beam_reduction@{s}+resolution@{s}" for s in SEV]
PRESETS = {
    "painted": ["clean"] + LIDAR + CAMERA + CALIB + ["camera_dead@1"] + COMBOS,
    "lidar": ["clean"] + LIDAR,
}

AP_KEYS = {f"{m}_{d}": f"Car_{m}/{dl}_R40" for m in ("3d", "bev", "image")
           for d, dl in (("easy", "easy"), ("mod", "moderate"), ("hard", "hard"))}
RR_OF = ("3d_easy", "3d_mod", "3d_hard", "bev_mod")
FIELDS = (["timestamp", "model", "config", "sensors", "lidar", "camera", "calib", "frames"]
          + list(AP_KEYS) + [f"RR_{k}" for k in RR_OF]
          + ["recall_0.7", "pred_per_frame", "eval_s", "ckpt", "result_dir"])


def existing(path, model, tag, n):
    if not path.exists():
        return []
    rows = csv.DictReader(open(path, newline=""))
    return [r for r in rows if r["model"] == model and r["config"] == tag and int(r["frames"]) == n]


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open("/tmp/robustness_csv.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def make_row(model, spec, n, ap, clean, recall, pred_per_frame, eval_s, ckpt, result_dir):
    row = {"timestamp": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": model,
           "config": spec.tag, "sensors": spec.sensors,
           "lidar": "%s@%d" % spec.lidar if spec.lidar else "",
           "camera": "%s@%d" % spec.camera if spec.camera else "",
           "calib": "%s@%d" % spec.calib if spec.calib else "", "frames": n,
           "recall_0.7": recall if isinstance(recall, str) else f"{recall:.4f}",
           "pred_per_frame": f"{pred_per_frame:.3f}", "eval_s": f"{eval_s:.0f}",
           "ckpt": ckpt, "result_dir": str(result_dir)}
    for k, key in AP_KEYS.items():
        row[k] = f"{float(ap[key]):.4f}"
    if spec.tag == "clean":
        clean = row
    for k in RR_OF:
        row[f"RR_{k}"] = f"{float(row[k]) / float(clean[k]):.4f}" if clean and float(clean[k]) else ""
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cfg_file", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--preset")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--csv", default=str(REPO / "results" / "robustness.csv"))
    ap.add_argument("--out_dir", default="/root/OpenPCDet/output/robustness")
    ap.add_argument("--score_thresh", type=float, default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    kitti_eval_cpu.load_kitti_eval()
    from perturb.dataset import register
    register()
    from eval_utils import eval_utils
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    configs = PRESETS[args.preset] if args.preset else args.configs
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.DATA_CONFIG.DATASET = "CorruptedKittiDataset"
    cfg.DATA_CONFIG.FRAME_SUBSET = args.frames
    if args.score_thresh is not None:
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH = args.score_thresh
    out_dir = Path(args.out_dir) / args.model / (f"frames{args.frames}" if args.frames else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(out_dir / f"log_{datetime.datetime.now():%Y%m%d-%H%M%S}.txt", rank=0)
    csv_path = Path(args.csv)

    model, clean = None, None
    for c in configs:
        spec = CorruptionSpec.parse(c)
        cfg.DATA_CONFIG.CORRUPTION = spec.tag
        test_set, loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=args.batch_size,
            dist=False, workers=args.workers, logger=logger, training=False)
        n = len(test_set)
        if clean is None and spec.tag != "clean":
            prev = existing(csv_path, args.model, "clean", n)
            clean = prev[-1] if prev else None
        done = existing(csv_path, args.model, spec.tag, n)
        if done:
            print("skip", spec.tag)
            if spec.tag == "clean":
                clean = done[-1]
            continue
        if model is None:
            model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
            model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
            model.cuda()
        result_dir = out_dir / spec.tag
        t0 = time.time()
        ret = eval_utils.eval_one_epoch(cfg, SimpleNamespace(save_to_file=False, infer_time=False),
                                        model, loader, spec.tag, logger, dist_test=False,
                                        result_dir=result_dir)
        dets = pickle.load(open(result_dir / "result.pkl", "rb"))
        row = make_row(args.model, spec, n, ret, clean, recall=ret.get("recall/rcnn_0.7", float("nan")),
                       pred_per_frame=sum(len(d["name"]) for d in dets) / len(dets),
                       eval_s=time.time() - t0, ckpt=args.ckpt, result_dir=result_dir)
        if spec.tag == "clean":
            clean = row
        append_row(csv_path, row)
        print(args.model, spec.tag, row["3d_mod"], row["RR_3d_mod"])


if __name__ == "__main__":
    main()
