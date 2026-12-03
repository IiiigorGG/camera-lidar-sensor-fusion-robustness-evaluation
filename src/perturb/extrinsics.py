import numpy as np

from .levels import param


def rotation_from_vector(r):
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)


def misalign_v2c(v2c, severity, rng):
    s_r = param("calib_misalign", "rot_sigma_rad", severity)
    s_t = param("calib_misalign", "trans_sigma_m", severity)
    e = np.eye(4)
    e[:3, :3] = rotation_from_vector(rng.normal(0.0, s_r, 3))
    e[:3, 3] = rng.normal(0.0, s_t, 3)
    return e @ v2c


def translate_v2c(v2c, severity, rng):
    d = rng.normal(0.0, 1.0, 3)
    e = np.eye(4)
    e[:3, 3] = d / np.linalg.norm(d) * param("calib_translate", "trans_norm_m", severity)
    return e @ v2c


CALIB_CORRUPTIONS = {"calib_misalign": misalign_v2c, "calib_translate": translate_v2c}


def corrupt_v2c(name, v2c, severity, rng):
    return CALIB_CORRUPTIONS[name](v2c, severity, rng)
