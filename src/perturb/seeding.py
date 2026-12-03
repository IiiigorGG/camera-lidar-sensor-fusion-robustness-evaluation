import zlib

import numpy as np


def rng_for(corruption, severity, frame_id):
    return np.random.default_rng([zlib.crc32(corruption.encode()), int(severity), int(frame_id)])
