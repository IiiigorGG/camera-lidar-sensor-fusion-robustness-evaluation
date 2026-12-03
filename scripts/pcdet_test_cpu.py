import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_eval_cpu

kitti_eval_cpu.load_kitti_eval()
sys.path.insert(0, os.getcwd())
sys.argv = ["test.py"] + sys.argv[1:]
runpy.run_path("test.py", run_name="__main__")
