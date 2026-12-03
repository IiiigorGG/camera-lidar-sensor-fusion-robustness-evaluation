import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_eval_cpu

kitti_eval_cpu.load_kitti_eval()

from pcdet.datasets.kitti.kitti_dataset import KittiDataset

stock_get_lidar = KittiDataset.get_lidar


def get_lidar_paint_zero(self, idx):
    points = stock_get_lidar(self, idx).copy()
    points[:, 4] = 1.0
    points[:, 5] = 0.0
    return points


KittiDataset.get_lidar = get_lidar_paint_zero
sys.path.insert(0, os.getcwd())
sys.argv = ["test.py"] + sys.argv[1:]
runpy.run_path("test.py", run_name="__main__")
