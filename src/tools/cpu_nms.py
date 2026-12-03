import numpy as np
import torch
from shapely.geometry import Polygon


def _bev_polygon(box):
    x, y, dx, dy, yaw = box[0], box[1], box[3], box[4], box[6]
    c, s = np.cos(yaw), np.sin(yaw)
    hx, hy = dx / 2.0, dy / 2.0
    corners = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]])
    rot = np.array([[c, -s], [s, c]])
    world = corners @ rot.T + np.array([x, y])
    return Polygon(world)


def rotated_nms_cpu(boxes, scores, iou_thresh):
    order = np.argsort(-scores)
    polys = [_bev_polygon(b) for b in boxes]
    areas = np.array([p.area for p in polys])
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        for j in order:
            if j == i or suppressed[j]:
                continue
            if not polys[i].intersects(polys[j]):
                continue
            inter = polys[i].intersection(polys[j]).area
            iou = inter / (areas[i] + areas[j] - inter + 1e-6)
            if iou > iou_thresh:
                suppressed[j] = True
    return keep


def class_agnostic_nms(box_scores, box_preds, nms_config, score_thresh=None):
    src_box_scores = box_scores
    if score_thresh is not None:
        scores_mask = (box_scores >= score_thresh)
        box_scores = box_scores[scores_mask]
        box_preds = box_preds[scores_mask]

    selected = torch.tensor([], dtype=torch.long)
    if box_scores.shape[0] > 0:
        k = min(nms_config.NMS_PRE_MAXSIZE, box_scores.shape[0])
        box_scores_nms, indices = torch.topk(box_scores, k=k)
        boxes_for_nms = box_preds[indices][:, 0:7].detach().cpu().numpy()
        keep = rotated_nms_cpu(boxes_for_nms, box_scores_nms.detach().cpu().numpy(),
                               nms_config.NMS_THRESH)
        keep = torch.as_tensor(keep, dtype=torch.long)[:nms_config.NMS_POST_MAXSIZE]
        selected = indices[keep]

    if score_thresh is not None:
        original_idxs = scores_mask.nonzero().view(-1)
        selected = original_idxs[selected]
    return selected, src_box_scores[selected]
