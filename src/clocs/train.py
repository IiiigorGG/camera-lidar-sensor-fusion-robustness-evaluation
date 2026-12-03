import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from fusion import ClocsHead, focal_loss, frame_inputs, pair_tensor


def label_candidates(boxes, car, van, iou3d, pos_iou=0.7, neg_iou=0.5):
    lab = np.full(len(boxes), -1, np.int64)
    if len(boxes) == 0:
        return lab
    b = torch.from_numpy(boxes).float().cuda()

    def max_iou(gt):
        if len(gt) == 0:
            return np.zeros(len(boxes), np.float32)
        return iou3d(b, torch.from_numpy(gt).float().cuda()).max(1).values.cpu().numpy()

    ic, iv = max_iou(car), max_iou(van)
    lab[ic >= pos_iou] = 1
    lab[(ic < neg_iou) & (iv < neg_iou)] = 0
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch_frames", type=int, default=8)
    ap.add_argument("--out", default=str(common.CLOCS_DIR / "clocs_head.pth"))
    args = ap.parse_args()

    common.setup_pcdet()
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    from perturb.pipeline import CorruptionSpec

    cfg = common.load_cfg()
    ds, _ = common.make_dataset(cfg, "train", "clean", 0)
    cands = common.load_cands(common.cands_path("train", "clean"))
    spec = CorruptionSpec.parse("clean")

    records = []
    for info in ds.kitti_infos:
        fid = info["point_cloud"]["lidar_idx"]
        boxes, s3d = cands[fid]
        calib, _ = common.calibs(ds, spec, fid)
        det_b, det_s = common.detections_2d(ds, spec, fid)
        inp = frame_inputs(boxes, s3d, calib, info["image"]["image_shape"], det_b, det_s)
        car, van = common.gt_boxes(info)
        labels = label_candidates(boxes, car, van, boxes_iou3d_gpu)
        if len(labels):
            rec = {k: torch.as_tensor(v).cuda() for k, v in inp.items()}
            rec["labels"] = torch.as_tensor(labels).cuda()
            records.append(rec)
    print(len(records), "frames with candidates")

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    head = ClocsHead().cuda()
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.75 * args.epochs)], gamma=0.1)
    for ep in range(args.epochs):
        head.train()
        order, total = rng.permutation(len(records)), 0.0
        for s in range(0, len(order), args.batch_frames):
            logits, labels = [], []
            for i in order[s:s + args.batch_frames]:
                r = records[i]
                feats, mask = pair_tensor({k: v for k, v in r.items() if k != "labels"}, "cuda")
                logits.append(head(feats, mask))
                labels.append(r["labels"])
            loss = focal_loss(torch.cat(logits), torch.cat(labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        print(f"epoch {ep + 1} loss {total:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict()}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
