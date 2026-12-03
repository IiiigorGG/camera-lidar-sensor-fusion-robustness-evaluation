import numpy as np

from .levels import LEVELS, param


def estimate_rings(xyz):
    az = np.arctan2(xyz[:, 1].astype(np.float64), xyz[:, 0].astype(np.float64))
    wraps = np.nonzero(np.diff(az) < -np.pi)[0] + 1
    ups = np.nonzero((az[:-1] < 0) & (az[1:] >= 0))[0] + 1
    j = np.searchsorted(ups, wraps)
    starts = np.unique(ups[j[j < len(ups)]])
    step = np.zeros(len(xyz), dtype=np.int64)
    step[starts] = 1
    return np.cumsum(step)


def gaussian_noise(xyz, severity, rng):
    sigma = param("gaussian_noise", "sigma_m", severity)
    return (xyz.astype(np.float64) + rng.normal(0.0, sigma, size=xyz.shape)).astype(np.float32)


def beam_reduction_mask(xyz, severity, rings=None):
    beams = param("beam_reduction", "beams", severity)
    stride = LEVELS["beam_reduction"]["point_stride"]
    ring = estimate_rings(xyz) if rings is None else rings
    n_rings = int(ring.max()) + 1
    total = max(64, n_rings)
    kept = np.floor(np.arange(beams) * total / beams).astype(np.int64)
    first = np.searchsorted(ring, np.arange(n_rings))
    pos_in_ring = np.arange(len(ring)) - first[ring]
    return np.isin(ring, kept) & (pos_in_ring % stride == 0)
