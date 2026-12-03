import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perturb.camera import IMAGE_CORRUPTIONS
from perturb.pipeline import CorruptionSpec, SegMapCache, subset_ids
from seg import make_segmenter

ALL_TAGS = ["clean"] + [f"{n}@{s}" for n in IMAGE_CORRUPTIONS for s in (1, 2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/OpenPCDet/data/kitti_painted")
    ap.add_argument("--split", default="val")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--tags", nargs="+", default=ALL_TAGS)
    args = ap.parse_args()

    root = Path(args.root)
    ids = [s.strip() for s in open(root / "ImageSets" / f"{args.split}.txt") if s.strip()]
    ids = subset_ids(ids, args.frames)
    cache = SegMapCache(root / "segcache")
    seg = make_segmenter("maskrcnn", "cuda")
    pool = ThreadPoolExecutor(4)

    for tag in args.tags:
        spec = CorruptionSpec.parse(tag)
        todo = [f for f in ids if not cache.complete(spec.segmap_tag, f)]
        print(spec.segmap_tag, len(todo), "frames to do")

        def load(fid, spec=spec):
            img = cv2.imread(str(root / "training" / "image_2" / f"{fid}.png"))
            if spec.camera:
                img = IMAGE_CORRUPTIONS[spec.camera[0]](img, spec.camera[1])
            return img

        pending = [pool.submit(load, f) for f in todo[:8]]
        saves = []
        for i, fid in enumerate(todo):
            img = pending.pop(0).result()
            if i + 8 < len(todo):
                pending.append(pool.submit(load, todo[i + 8]))
            s_car, boxes, scores = seg.car_map_and_boxes(img)
            saves.append(pool.submit(cache.save, spec.segmap_tag, fid, s_car, boxes, scores))
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
        for s in saves:
            s.result()
    pool.shutdown()


if __name__ == "__main__":
    main()
