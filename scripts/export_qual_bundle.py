import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
D = Path("/root/OpenPCDet/data/kitti_painted")
TR = D / "training"
R = Path("/root/OpenPCDet/output/robustness")
SCORE = 0.3
PRED = {
    ("painted", "clean"), ("painted", "camera_dead@1"), ("painted", "calib_translate@3"),
    ("clocs", "clean"), ("clocs", "camera_dead@1"), ("clocs", "calib_translate@3"),
    ("focals_conv_f", "clean"), ("focals_conv_f", "camera_dead@1"), ("focals_conv_f", "calib_translate@3"),
    ("lidar_only", "clean"),
}


def calib(fid):
    c = {}
    for line in open(TR / "calib" / f"{fid}.txt"):
        if ":" in line:
            k, v = line.split(":", 1)
            c[k] = np.array([float(x) for x in v.split()])
    r0 = np.eye(4); r0[:3, :3] = c["R0_rect"].reshape(3, 3)
    v2c = np.eye(4); v2c[:3, :4] = c["Tr_velo_to_cam"].reshape(3, 4)
    return r0, v2c


def gt_lidar(fid):
    r0, v2c = calib(fid)
    inv = np.linalg.inv(r0 @ v2c)
    out = []
    for line in open(TR / "label_2" / f"{fid}.txt"):
        p = line.split()
        if p[0] != "Car":
            continue
        h, w, l = map(float, p[8:11]); x, y, z = map(float, p[11:14]); ry = float(p[14])
        c = inv @ np.array([x, y, z, 1.0])
        out.append([c[0], c[1], c[2] + h / 2, l, w, h, -ry - np.pi / 2, int(p[2])])
    return np.array(out).reshape(-1, 8)


def matched(gt, pb):
    if len(gt) == 0 or len(pb) == 0:
        return 0, len(pb)
    d = np.linalg.norm(gt[:, None, :2] - pb[None, :, :2], axis=2)
    hit_gt = (d < 1.0).any(1).sum()
    fp = (~(d < 1.0).any(0)).sum()
    return int(hit_gt), int(fp)


preds = {}
for m, c in PRED:
    annos = pickle.load(open(R / m / "full" / c / "result.pkl", "rb"))
    preds[(m, c)] = {a["frame_id"]: (a["boxes_lidar"], a["score"]) for a in annos}

ids = [l.strip() for l in open(D / "ImageSets" / "val.txt")]
cands = []
for fid in ids:
    gt = gt_lidar(fid)
    gt = gt[(gt[:, 0] > 0) & (gt[:, 0] < 45) & (np.abs(gt[:, 1]) < 20) & (gt[:, 7] <= 1)]
    if not 4 <= len(gt) <= 9:
        continue
    def mt(m, c):
        b, s = preds[(m, c)][fid]
        return matched(gt, b[s >= SCORE])
    pc, _ = mt("painted", "clean"); pd, _ = mt("painted", "camera_dead@1")
    cd, _ = mt("clocs", "camera_dead@1"); _, tfp = mt("painted", "calib_translate@3")
    if pc < len(gt) - 1 or cd < pc - 1:
        continue
    cands.append(((pc - pd) + 0.5 * min(tfp, 3), fid, len(gt), pc, pd, cd, tfp))
cands.sort(reverse=True)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "candidates.txt", "w") as f:
    f.write("score fid n_gt painted_clean painted_dead clocs_dead painted_translate_fp\n")
    for c in cands[:25]:
        f.write(" ".join(str(x) for x in c) + "\n")
print(open(OUT / "candidates.txt").read())

pick = [c[1] for c in cands[:6]]
for fid in pick:
    o = OUT / fid
    o.mkdir(exist_ok=True)
    shutil.copy(TR / "velodyne" / f"{fid}.bin", o)
    shutil.copy(TR / "image_2" / f"{fid}.png", o)
    shutil.copy(TR / "calib" / f"{fid}.txt", o / "calib.txt")
    shutil.copy(TR / "label_2" / f"{fid}.txt", o / "label.txt")
    for tag in ["clean"] + [f"{n}_{s}" for n in ("brightness", "resolution") for s in (1, 2, 3)]:
        (o / "segcache" / tag).mkdir(parents=True, exist_ok=True)
        shutil.copy(D / "segcache" / tag / f"{fid}.npz", o / "segcache" / tag)
    np.save(o / "gt_lidar.npy", gt_lidar(fid))
    pickle.dump({f"{m}|{c}": preds[(m, c)][fid] for m, c in PRED}, open(o / "preds.pkl", "wb"))
print("bundled", pick)
