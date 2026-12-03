import argparse
import glob
import os
import sys

import numpy as np


def check_bin(path):
    a = np.fromfile(path, dtype=np.float32)
    if a.size == 0 or a.size % 6:
        return "wrong size"
    a = a.reshape(-1, 6)
    if not np.isfinite(a).all():
        return "nan/inf"
    if a[:, 5].min() < 0 or a[:, 5].max() > 1 or np.abs(a[:, 4] + a[:, 5] - 1).max() > 1e-4:
        return "bad paint"
    return None


def verify_velodyne(vdir, expected):
    files = sorted(glob.glob(os.path.join(vdir, "*.bin")))
    bad = 0
    for f in files:
        err = check_bin(f)
        if err:
            bad += 1
            print("BAD", f, err)
    print(len(files), "files,", bad, "bad")
    return bad == 0 and (expected is None or len(files) == expected)


def verify_gt_database(db_dir):
    means = []
    for f in sorted(glob.glob(os.path.join(db_dir, "*_Car_*.bin"))):
        if os.path.getsize(f) == 0:
            continue
        if check_bin(f):
            print("BAD", f)
            return False
        means.append(np.fromfile(f, dtype=np.float32).reshape(-1, 6)[:, 5].mean())
    means = np.array(means)
    print(f"{len(means)} car crops, mean s_car {means.mean():.3f}, painted {100 * (means > 0.5).mean():.1f}%")
    return means.mean() > 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("velodyne_dir", nargs="?")
    ap.add_argument("--expected", type=int, default=None)
    ap.add_argument("--gt-database", default=None)
    args = ap.parse_args()
    if args.gt_database:
        ok = verify_gt_database(args.gt_database)
    else:
        ok = verify_velodyne(args.velodyne_dir, args.expected)
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
