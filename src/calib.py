import numpy as np


def read_calib(path):
    data = {}
    for line in open(path):
        if ":" in line:
            key, vals = line.split(":", 1)
            data[key] = np.array([float(v) for v in vals.split()])
    return data


class Calib:
    def __init__(self, path):
        c = read_calib(path)
        self.P2 = c["P2"].reshape(3, 4)
        self.R0 = np.eye(4)
        self.R0[:3, :3] = c["R0_rect"].reshape(3, 3)
        self.V2C = np.eye(4)
        self.V2C[:3, :4] = c["Tr_velo_to_cam"].reshape(3, 4)

    def project_velo_to_image(self, pts):
        homo = np.hstack([pts, np.ones((pts.shape[0], 1))])
        cam = self.R0 @ self.V2C @ homo.T
        img = self.P2 @ cam
        depth = img[2, :]
        uv = (img[:2, :] / np.clip(depth, 1e-6, None)).T
        return uv, depth, depth > 0
