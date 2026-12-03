import cv2
import numpy as np

from .levels import param


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def darken(img_bgr, gain):
    x = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.round(_linear_to_srgb(_srgb_to_linear(x) * gain) * 255.0), 0, 255)
    return cv2.LUT(img_bgr, lut.astype(np.uint8))


def rescale(img_bgr, scale):
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def brightness(img_bgr, severity, rng=None):
    return darken(img_bgr, param("brightness", "gain", severity))


def resolution(img_bgr, severity, rng=None):
    return rescale(img_bgr, param("resolution", "scale", severity))


IMAGE_CORRUPTIONS = {"brightness": brightness, "resolution": resolution}
