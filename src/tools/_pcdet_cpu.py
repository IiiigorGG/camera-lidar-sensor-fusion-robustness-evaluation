import os
import sys
import types

import torch
import torch.nn as nn

torch.Tensor.cuda = lambda self, *a, **k: self
nn.Module.cuda = lambda self, *a, **k: self

OPCDET = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "third_party", "OpenPCDet")
if OPCDET not in sys.path:
    sys.path.insert(0, OPCDET)


class _MagicModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return type(name, (), {"__init__": lambda self, *a, **k: None})


def _magic(name):
    m = _MagicModule(name)
    sys.modules[name] = m
    return m


class _StubLoader:
    def create_module(self, spec):
        return _MagicModule(spec.name)

    def exec_module(self, module):
        module.__path__ = []


class _StubFinder:
    PREFIXES = ("av2", "nuscenes", "waymo_open_dataset", "kornia")
    EXACT = ("pcdet.datasets.argo2",)

    def find_spec(self, name, path=None, target=None):
        import importlib.util
        hit = name.split(".")[0] in self.PREFIXES or \
            any(name == p or name.startswith(p + ".") for p in self.EXACT)
        if hit:
            return importlib.util.spec_from_loader(name, _StubLoader())
        return None


sys.meta_path.insert(0, _StubFinder())


for _n in ["SharedArray",
           "pcdet.ops.iou3d_nms.iou3d_nms_cuda",
           "pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda",
           "pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda",
           "pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda",
           "pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda",
           "pcdet.ops.ingroup_inds.ingroup_inds_cuda",
           "pcdet.ops.bev_pool.bev_pool_ext"]:
    sys.modules.setdefault(_n, types.ModuleType(_n))

for _n in ["spconv", "spconv.pytorch", "spconv.pytorch.functional", "spconv.core"]:
    _magic(_n)
sys.modules["spconv"].__version__ = "2.3.6"
sys.modules["spconv"].pytorch = sys.modules["spconv.pytorch"]
sys.modules["spconv.pytorch"].SparseModule = nn.Module
sys.modules["spconv.pytorch"].SparseSequential = type(
    "SparseSequential", (nn.Sequential,), {})


def patch_cpu_nms(class_agnostic_nms_fn):
    from pcdet.models.model_utils import model_nms_utils
    model_nms_utils.class_agnostic_nms = class_agnostic_nms_fn
