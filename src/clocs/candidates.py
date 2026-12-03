import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--lidar", nargs="+", default=["clean"])
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--min_score", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    common.setup_pcdet()
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from perturb.pipeline import CorruptionSpec

    cfg = common.load_cfg()
    car = cfg.CLASS_NAMES.index("Car")
    logger = common_utils.create_logger(rank=0)
    model = None
    for text in args.lidar:
        spec = CorruptionSpec.parse(text)
        out = common.cands_path(args.split, common.lidar_tag(spec))
        if out.exists():
            print("skip", out)
            continue
        ds, loader = common.make_dataset(cfg, args.split, spec.tag, 0, logger, args.batch_size, args.workers)
        if model is None:
            model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
            model.load_params_from_file(filename=common.ZOO_CKPT, logger=logger, to_cpu=False)
            model.cuda().eval()
        fids, counts, boxes, scores = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                load_data_to_gpu(batch)
                for module in model.module_list:
                    batch = module(batch)
                cls, box = batch["batch_cls_preds"], batch["batch_box_preds"]
                for b in range(cls.shape[0]):
                    p = torch.sigmoid(cls[b, :, car])
                    idx = ((cls[b].argmax(-1) == car) & (p >= args.min_score)).nonzero().view(-1)
                    if len(idx) > args.topk:
                        idx = idx[p[idx].topk(args.topk).indices]
                    fids.append(str(batch["frame_id"][b]))
                    counts.append(len(idx))
                    boxes.append(box[b, idx].float().cpu().numpy())
                    scores.append(p[idx].float().cpu().numpy())
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, frame_ids=np.array(fids), counts=np.array(counts, np.int64),
                 boxes=np.concatenate(boxes).astype(np.float32), scores=np.concatenate(scores).astype(np.float32))
        print(args.split, spec.tag, len(fids), "frames", sum(counts), "candidates")


if __name__ == "__main__":
    main()
