SEVERITIES = (1, 2, 3)

LEVELS = {
    "gaussian_noise": {"sigma_m": (0.02, 0.06, 0.10)},
    "beam_reduction": {"beams": (48, 32, 16), "point_stride": 2},
    "brightness": {"gain": (0.012, 0.005, 0.0018)},
    "resolution": {"scale": (0.125, 0.09, 0.0625)},
    "camera_dead": {},
    "calib_misalign": {"rot_sigma_rad": (0.004, 0.012, 0.020), "trans_sigma_m": (0.04, 0.12, 0.20)},
    "calib_translate": {"trans_norm_m": (0.25, 0.5, 1.0)},
}

SENSOR = {"gaussian_noise": "lidar", "beam_reduction": "lidar", "brightness": "camera",
          "resolution": "camera", "camera_dead": "camera", "calib_misalign": "calib",
          "calib_translate": "calib"}


def param(name, key, severity):
    return LEVELS[name][key][severity - 1]
