import copy
from pathlib import Path

import numpy as np
from pcdet.datasets.kitti import kitti_utils
from pcdet.datasets.kitti.kitti_dataset import KittiDataset

from .camera import IMAGE_CORRUPTIONS
from .extrinsics import corrupt_v2c
from .pipeline import CorruptionSpec, SegMapCache, corrupt_points, subset_ids
from .seeding import rng_for


class CorruptedKittiDataset(KittiDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training,
                         root_path=root_path, logger=logger)
        self.spec = CorruptionSpec.parse(dataset_cfg.get("CORRUPTION", "clean"))
        if self.training and self.spec.active:
            raise RuntimeError("corruptions are only for evaluation")
        n = int(dataset_cfg.get("FRAME_SUBSET", 0) or 0)
        if n:
            keep = set(subset_ids([i["point_cloud"]["lidar_idx"] for i in self.kitti_infos], n))
            self.kitti_infos = [i for i in self.kitti_infos if i["point_cloud"]["lidar_idx"] in keep]
        cache = dataset_cfg.get("SEGCACHE_PATH", None) or Path(self.root_path) / "segcache"
        self.segcache = SegMapCache(Path(cache).resolve())
        items = dataset_cfg.get("GET_ITEM_LIST", ["points"])
        self.misalign_model_calib = bool(self.spec.calib) and "images" in items

    def get_lidar(self, idx):
        points = super().get_lidar(idx)
        calib_path = self.root_split_path / "calib" / f"{idx}.txt"
        return corrupt_points(points, idx, self.spec, calib_path, self.segcache)

    def get_image(self, idx):
        image = super().get_image(idx)
        if not self.spec.camera:
            return image
        name, sev = self.spec.camera
        if name == "camera_dead":
            return np.zeros_like(image)
        bgr = np.ascontiguousarray(np.round(image[..., ::-1] * 255.0).astype(np.uint8))
        out = IMAGE_CORRUPTIONS[name](bgr, sev, rng_for(name, sev, idx))
        return np.ascontiguousarray(out[..., ::-1]).astype(np.float32) / 255.0

    def misaligned_calib(self, calib, frame_id):
        name, sev = self.spec.calib
        out = copy.copy(calib)
        v2c = np.vstack([calib.V2C, [0.0, 0.0, 0.0, 1.0]])
        out.V2C = corrupt_v2c(name, v2c, sev, rng_for(name, sev, frame_id))[:3].astype(calib.V2C.dtype)
        return out

    def __getitem__(self, index):
        data_dict = super().__getitem__(index)
        if self.misalign_model_calib:
            calib = self.misaligned_calib(data_dict["calib"], data_dict["frame_id"])
            data_dict["calib"] = calib
            if "trans_lidar_to_cam" in data_dict:
                data_dict["trans_lidar_to_cam"], data_dict["trans_cam_to_img"] = \
                    kitti_utils.calib_to_matricies(calib)
        return data_dict

    def generate_prediction_dicts(self, batch_dict, pred_dicts, class_names, output_path=None):
        if self.misalign_model_calib:
            batch_dict = dict(batch_dict)
            batch_dict["calib"] = [KittiDataset.get_calib(self, f) for f in batch_dict["frame_id"]]
        return super().generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path)


def register():
    import pcdet.datasets as datasets
    datasets.__all__["CorruptedKittiDataset"] = CorruptedKittiDataset
