import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def corners_3d(boxes):
    signs = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                      [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]], dtype=np.float64) / 2.0
    local = boxes[:, None, 3:6] * signs[None]
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    x = local[..., 0] * c[:, None] - local[..., 1] * s[:, None]
    y = local[..., 0] * s[:, None] + local[..., 1] * c[:, None]
    return np.stack([x, y, local[..., 2]], -1) + boxes[:, None, 0:3]


def project_boxes(boxes, calib, img_shape):
    k = len(boxes)
    if k == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, bool)
    uv, depth = calib.lidar_to_img(corners_3d(boxes.astype(np.float64)).reshape(-1, 3))
    uv, depth = uv.reshape(k, 8, 2), depth.reshape(k, 8)
    h, w = int(img_shape[0]), int(img_shape[1])
    x1 = np.clip(uv[..., 0].min(1), 0, w - 1)
    x2 = np.clip(uv[..., 0].max(1), 0, w - 1)
    y1 = np.clip(uv[..., 1].min(1), 0, h - 1)
    y2 = np.clip(uv[..., 1].max(1), 0, h - 1)
    valid = (depth.min(1) > 0.1) & (x2 - x1 > 1.0) & (y2 - y1 > 1.0)
    return np.stack([x1, y1, x2, y2], 1).astype(np.float32), valid


def frame_inputs(boxes, s3d, calib, img_shape, det_boxes, det_scores):
    proj, valid = project_boxes(boxes, calib, img_shape)
    return {
        "proj": proj, "valid": valid,
        "s3d": s3d.astype(np.float32),
        "dist": (np.linalg.norm(boxes[:, :2], axis=1) / 70.4).astype(np.float32),
        "det_boxes": det_boxes.reshape(-1, 4).astype(np.float32),
        "det_scores": det_scores.reshape(-1).astype(np.float32),
    }


def iou2d(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter).clamp(min=1e-6)


def pair_tensor(inp, device):
    t = {k: torch.as_tensor(v, device=device) for k, v in inp.items()}
    k, n = t["proj"].shape[0], t["det_boxes"].shape[0]
    iou = iou2d(t["proj"], t["det_boxes"]) * t["valid"][:, None].float()
    pair = iou > 0
    feats = torch.empty((k, n + 1, 4), device=device)
    feats[:, :n, 0] = iou
    feats[:, :n, 1] = t["det_scores"][None, :]
    feats[:, n, 0] = -1.0
    feats[:, n, 1] = -1.0
    feats[:, :, 2] = t["s3d"][:, None]
    feats[:, :, 3] = t["dist"][:, None]
    mask = torch.cat([pair, ~pair.any(1, keepdim=True)], 1)
    return feats, mask


class ClocsHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 18), nn.ReLU(), nn.Linear(18, 36), nn.ReLU(),
                                 nn.Linear(36, 36), nn.ReLU(), nn.Linear(36, 1))

    def forward(self, feats, mask):
        out = self.net(feats).squeeze(-1).masked_fill(~mask, float("-inf"))
        return out.max(1).values


def focal_loss(logits, labels, alpha=0.25, gamma=2.0):
    keep = labels >= 0
    x, t = logits[keep], labels[keep].float()
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, t, reduction="none")
    pt = p * t + (1 - p) * (1 - t)
    w = (alpha * t + (1 - alpha) * (1 - t)) * (1 - pt) ** gamma
    return (w * ce).sum() / t.sum().clamp(min=1.0)
