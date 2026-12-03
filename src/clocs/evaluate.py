import argparse
import pickle
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from fusion import ClocsHead, frame_inputs, pair_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--passthrough", action="store_true")
    ap.add_argument("--head", default=str(common.CLOCS_DIR / "clocs_head.pth"))
    ap.add_argument("--preset")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--score_thresh", type=float, default=None)
    ap.add_argument("--csv", default=str(common.REPO / "results" / "robustness.csv"))
    ap.add_argument("--out_dir", default="/root/OpenPCDet/output/robustness")
    args = ap.parse_args()

    common.setup_pcdet()
    import robustness_sweep as rs
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models.model_utils.model_nms_utils import class_agnostic_nms
    from perturb.pipeline import CorruptionSpec

    configs = rs.PRESETS[args.preset] if args.preset else args.configs
    cfg = common.load_cfg()
    nms_cfg = cfg.MODEL.POST_PROCESSING.NMS_CONFIG
    thresh = args.score_thresh
    if thresh is None:
        thresh = cfg.MODEL.POST_PROCESSING.SCORE_THRESH if args.passthrough else 0.01
    out_dir = Path(args.out_dir) / args.model / (f"frames{args.frames}" if args.frames else "full")
    csv_path = Path(args.csv)

    head = None
    if not args.passthrough:
        head = ClocsHead().cuda().eval()
        head.load_state_dict(torch.load(args.head, map_location="cuda")["state_dict"])

    cands, cands_tag, clean = None, None, None
    for c in configs:
        spec = CorruptionSpec.parse(c)
        ds, _ = common.make_dataset(cfg, "val", spec.tag, args.frames)
        n = len(ds.kitti_infos)
        done = rs.existing(csv_path, args.model, spec.tag, n)
        if done:
            print("skip", spec.tag)
            if spec.tag == "clean":
                clean = done[-1]
            continue
        if common.lidar_tag(spec) != cands_tag:
            cands_tag = common.lidar_tag(spec)
            cands = common.load_cands(common.cands_path("val", cands_tag))

        t0, det_annos, n_pred = time.time(), [], 0
        with torch.no_grad():
            for info in ds.kitti_infos:
                fid = info["point_cloud"]["lidar_idx"]
                boxes, s3d = cands[fid]
                calib_proj, calib_clean = common.calibs(ds, spec, fid)
                shape = info["image"]["image_shape"]
                if head is None or len(boxes) == 0:
                    score = torch.as_tensor(s3d).cuda()
                else:
                    det_b, det_s = common.detections_2d(ds, spec, fid)
                    feats, mask = pair_tensor(frame_inputs(boxes, s3d, calib_proj, shape, det_b, det_s), "cuda")
                    score = torch.sigmoid(head(feats, mask))
                bt = torch.as_tensor(boxes).cuda()
                sel, sc = class_agnostic_nms(score, bt, nms_cfg, score_thresh=thresh)
                pred = {"pred_boxes": bt[sel], "pred_scores": sc,
                        "pred_labels": torch.ones(len(sc), dtype=torch.long)}
                batch = {"frame_id": [fid], "calib": [calib_clean], "image_shape": [torch.as_tensor(shape)]}
                det_annos += KittiDataset.generate_prediction_dicts(batch, [pred], ["Car"])
                n_pred += len(sc)
        _, ap_dict = ds.evaluation(det_annos, ["Car"])

        result_dir = out_dir / spec.tag
        result_dir.mkdir(parents=True, exist_ok=True)
        with open(result_dir / "result.pkl", "wb") as f:
            pickle.dump(det_annos, f)
        if clean is None and spec.tag != "clean":
            prev = rs.existing(csv_path, args.model, "clean", n)
            clean = prev[-1] if prev else None
        row = rs.make_row(args.model, spec, n, ap_dict, clean, recall="nan", pred_per_frame=n_pred / n,
                          eval_s=time.time() - t0, ckpt=common.ZOO_CKPT if head is None else args.head,
                          result_dir=result_dir)
        if spec.tag == "clean":
            clean = row
        rs.append_row(csv_path, row)
        print(args.model, spec.tag, row["3d_mod"], row["RR_3d_mod"])


if __name__ == "__main__":
    main()
