import argparse
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import plot_robustness as pr
from calib import Calib
from perturb.camera import brightness, resolution
from perturb.pipeline import CorruptionSpec, SegMapCache, corrupt_points

SCORE = 0.3
PAINT = LinearSegmentedColormap.from_list("paint", ["#cde2fb", "#3987e5", "#0d366b"])
PT_GRAY = "#b9b8b1"


class Frame:
    def __init__(self, bundle, fid):
        self.dir = Path(bundle) / fid
        self.fid = fid
        self.points = np.fromfile(self.dir / f"{fid}.bin", dtype=np.float32).reshape(-1, 6)
        self.img = cv2.imread(str(self.dir / f"{fid}.png"))
        self.calib_path = self.dir / "calib.txt"
        self.calib = Calib(str(self.calib_path))
        self.seg = SegMapCache(self.dir / "segcache")
        self.gt = np.load(self.dir / "gt_lidar.npy")
        with open(self.dir / "preds.pkl", "rb") as f:
            self.preds = pickle.load(f)

    def corrupt(self, config):
        return corrupt_points(self.points, self.fid, CorruptionSpec.parse(config), self.calib_path,
                              self.seg)

    def image(self, config):
        spec = CorruptionSpec.parse(config)
        if spec.camera and spec.camera[0] == "brightness":
            return brightness(self.img, spec.camera[1])
        if spec.camera and spec.camera[0] == "resolution":
            return resolution(self.img, spec.camera[1])
        if spec.camera and spec.camera[0] == "camera_dead":
            return np.zeros_like(self.img)
        return self.img

    def pred(self, model, config):
        boxes, scores = self.preds[f"{model}|{config}"]
        return boxes[scores >= SCORE]


def corners(box):
    x, y, l, w, h = box[0], box[1], box[3], box[4], box[6]
    c, s = np.cos(h), np.sin(h)
    pts = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def bev_to_plot(xy):
    return np.stack([-xy[..., 1], xy[..., 0]], axis=-1)


def draw_box(ax, box, **kw):
    c = bev_to_plot(corners(box))
    ax.add_patch(Polygon(c, closed=True, **kw))
    front = bev_to_plot(np.array([(box[0] + np.cos(box[6]) * box[3] / 2),
                                  (box[1] + np.sin(box[6]) * box[3] / 2)]))
    ctr = bev_to_plot(np.array(box[:2]))
    ax.plot([ctr[0], front[0]], [ctr[1], front[1]], color=kw.get("edgecolor", pr.INK), lw=0.7,
            solid_capstyle="round", zorder=kw.get("zorder", 3))


def bev_points(ax, pts, paint=True, s=0.35):
    xy = bev_to_plot(pts[:, :2])
    if paint:
        car = pts[:, 5] > 0.05
        ax.scatter(xy[~car, 0], xy[~car, 1], s=s, c=PT_GRAY, lw=0, rasterized=True, zorder=1)
        ax.scatter(xy[car, 0], xy[car, 1], s=s * 2.2, c=pts[car, 5], cmap=PAINT, vmin=0, vmax=1,
                   lw=0, rasterized=True, zorder=2)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=s, c=PT_GRAY, lw=0, rasterized=True, zorder=1)


def bev_window(gt, margin=6.0):
    xy = bev_to_plot(gt[:, :2])
    lo, hi = xy.min(0) - margin, xy.max(0) + margin
    lo[1] = max(lo[1], 0.0)
    return lo, hi


def scale_bar(ax, lo, hi, length=10.0):
    bar = AnchoredSizeBar(ax.transData, length, f"{length:g} m", "lower right", pad=0.3,
                          borderpad=0.7, sep=2, frameon=True, size_vertical=0.012 * (hi[1] - lo[1]),
                          color=pr.INK, label_top=True, fontproperties=FontProperties(size=pr.SMALL))
    bar.patch.set(facecolor="white", edgecolor="none", alpha=0.9)
    bar.set_zorder(8)
    ax.add_artist(bar)


def bev_axes(ax, lo, hi):
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(pr.GRID)
        s.set_linewidth(0.6)
    scale_bar(ax, lo, hi)


def image_points(ax, img, pts, calib, crop=None, s=1.4, bg_s=0.12, bg_alpha=0.30):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb, interpolation="bilinear")
    uv, _, front = calib.project_velo_to_image(pts[:, :3])
    h, w = img.shape[:2]
    keep = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, sc = uv[keep], pts[keep, 5]
    bg = sc <= 0.05
    ax.scatter(uv[bg, 0], uv[bg, 1], s=bg_s, c="#ffffff", alpha=bg_alpha, lw=0, rasterized=True)
    ax.scatter(uv[~bg, 0], uv[~bg, 1], s=s, c=sc[~bg], cmap=PAINT, vmin=0, vmax=1, lw=0,
               rasterized=True)
    if crop:
        (x0, x1), (y0, y1) = crop
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    else:
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
    ax.axis("off")


def car_crop(fr, pad=60, aspect=3.0):
    uv = []
    for b in fr.gt:
        c = corners(b)
        z = np.array([b[2] - b[5] / 2, b[2] + b[5] / 2])
        pts = np.array([[x, y, zz] for x, y in c for zz in z])
        p, _, f = fr.calib.project_velo_to_image(pts)
        if f.all():
            uv.append(p)
    uv = np.concatenate(uv)
    h, w = fr.img.shape[:2]
    x0, x1 = max(uv[:, 0].min() - pad, 0), min(uv[:, 0].max() + pad, w)
    y0, y1 = max(uv[:, 1].min() - pad, 0), min(uv[:, 1].max() + pad, h)
    cx, cy, ww, hh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if ww / hh > aspect:
        hh = ww / aspect
    else:
        ww = hh * aspect
    hh = min(hh, h)
    ww = min(ww, w)
    cx = min(max(cx, ww / 2), w - ww / 2)
    cy = min(max(cy, hh / 2), h - hh / 2)
    return (cx - ww / 2, cx + ww / 2), (cy - hh / 2, cy + hh / 2)


def paint_colorbar(fig, x1, y_label, width=1.25):
    fw, fh = fig.get_size_inches()
    bar_h = 0.06
    y_bar = y_label - 0.045 - bar_h
    cax = fig.add_axes([(x1 - width) / fw, y_bar / fh, width / fw, bar_h / fh])
    sm = plt.cm.ScalarMappable(cmap=PAINT, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    cax.tick_params(labelsize=7.5, colors=pr.MUTED, length=0, pad=2)
    fig.text((x1 - width) / fw, y_label / fh, "car score (gray: below 0.05)", fontsize=7.5,
             color=pr.INK2, ha="left", va="bottom")


def in_box(pts, b):
    d = pts[:, :2] - b[:2]
    c, s = np.cos(b[6]), np.sin(b[6])
    along, across = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return (np.abs(along) < b[3] / 2) & (np.abs(across) < b[4] / 2) & (np.abs(pts[:, 2] - b[2]) <= b[5] / 2)


def paint_kept(fr, config):
    clean, corr = fr.points[:, 5], fr.corrupt(config)[:, 5]
    num = den = 0.0
    for b in fr.gt:
        m = in_box(fr.points, b)
        if (clean[m] > 0).sum() < 5:
            continue
        den += clean[m].mean()
        num += corr[m].mean()
    return num / den if den > 0 else float("nan")


def fig_paint_overlay(fr, out):
    h, w = fr.img.shape[:2]
    lo, hi = bev_window(fr.gt, margin=8)
    a_bev = (hi[0] - lo[0]) / (hi[1] - lo[1])
    fw, gap, foot, head = pr.TEXT_W, 0.22, 0.17, 0.50
    wi = (fw - gap - a_bev * foot) / (1 + a_bev * h / w)
    hi_img = wi * h / w
    hb = hi_img + foot
    fh = head + hb
    fig = plt.figure(figsize=(fw, fh))
    ax_img = fig.add_axes([0.0, foot / fh, wi / fw, hi_img / fh])
    ax_bev = fig.add_axes([(wi + gap) / fw, 0.0, (fw - wi - gap) / fw, hb / fh])
    img = cv2.addWeighted(cv2.cvtColor(cv2.cvtColor(fr.img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
                          0.75, np.full_like(fr.img, 255), 0.25, 0)
    image_points(ax_img, img, fr.points, fr.calib, s=1.6, bg_s=0.08, bg_alpha=0.45)
    pr.titled(ax_img, "Camera view", "LiDAR points projected into the image, colored by their paint")
    bev_points(ax_bev, fr.points)
    for b in fr.gt:
        draw_box(ax_bev, b, fill=False, edgecolor=pr.INK, lw=0.8, zorder=4)
    bev_axes(ax_bev, lo, hi)
    pr.titled(ax_bev, "Bird's-eye view", "ground truth cars outlined")
    paint_colorbar(fig, x1=wi - 0.02, y_label=foot + hi_img + 0.27)
    fig.text(wi / fw, 0.0, f"KITTI validation frame {fr.fid}", fontsize=pr.SMALL, color=pr.INK2,
             ha="right", va="bottom")
    pr.save(fig, out, "fig_paint_overlay")


def fig_corruption_gallery(fr, out):
    crop = car_crop(fr)
    (cx0, cx1), (cy0, cy1) = crop
    lo, hi = bev_window(fr.gt, margin=5)
    kept = {c: paint_kept(fr, c) for c in ("brightness@3", "resolution@3")}
    cam = [("Clean", "clean", "reference"),
           ("Brightness, heavy", "brightness@3",
            f"−9.1 EV, {100 * kept['brightness@3']:.0f} % of the paint kept"),
           ("Resolution, heavy", "resolution@3",
            f"1/16 scale, {100 * kept['resolution@3']:.0f} % of the paint kept"),
           ("Calibration shift, heavy", "calib_translate@3", "1 m, paint sampled at the wrong pixels")]
    lid = [("Clean", "clean", "reference"),
           ("Gaussian noise, heavy", "gaussian_noise@3", "σ = 10 cm per axis"),
           ("Beam reduction, medium", "beam_reduction@2", "32 of 64 beams"),
           ("Beam reduction, heavy", "beam_reduction@3", "16 of 64 beams")]
    fw, gx, gb = pr.TEXT_W, 0.20, 0.14
    wc = (fw - gx) / 2
    hc = wc * (cy1 - cy0) / (cx1 - cx0)
    wb = (fw - 3 * gb) / 4
    hb = wb * (hi[1] - lo[1]) / (hi[0] - lo[0])
    y_lid_head = hb + 0.47
    y_cam2 = y_lid_head + 0.30
    y_cam1 = y_cam2 + hc + 0.38
    y_cam_head = y_cam1 + hc + 0.36
    fh = y_cam_head + 0.17
    fig = plt.figure(figsize=(fw, fh))
    for k, (title, cfg, sub) in enumerate(cam):
        r, c = divmod(k, 2)
        ax = fig.add_axes([c * (wc + gx) / fw, (y_cam2 if r else y_cam1) / fh, wc / fw, hc / fh])
        image_points(ax, fr.image(cfg), fr.corrupt(cfg), fr.calib, crop=crop, s=2.4, bg_s=0.10)
        pr.titled(ax, title, sub)
    for k, (title, cfg, sub) in enumerate(lid):
        ax = fig.add_axes([k * (wb + gb) / fw, 0.0, wb / fw, hb / fh])
        pts = fr.corrupt(cfg)
        bev_points(ax, pts, s=0.5)
        bev_axes(ax, lo, hi)
        pr.titled(ax, title, f"{sub}\n{len(pts):,} points", lines=2)
    for y, text in ((y_cam_head, "Camera and calibration: paint the model receives"),
                    (y_lid_head, "LiDAR: bird's-eye view, points colored by paint")):
        fig.text(0.0, y / fh, text, fontsize=9.0, fontweight="semibold", color=pr.INK, va="bottom")
    paint_colorbar(fig, x1=fw - 0.03, y_label=y_cam_head)
    pr.save(fig, out, "fig_corruption_gallery")


def fig_failure_case(fr, out):
    rows = [("painted", "PointPainting (early)"), ("focals_conv_f", "Focals Conv-F (deep)"),
            ("clocs", "CLOCs (late)")]
    cols = [("clean", "Clean"), ("camera_dead@1", "Camera failure"),
            ("calib_translate@3", "Calibration shift 1 m")]
    lo, hi = bev_window(fr.gt, margin=4)
    fig, axes = plt.subplots(3, 3, figsize=(pr.FULL_W, 6.0))
    for i, (m, mlabel) in enumerate(rows):
        col = pr.MODELS[m][2]
        for j, (cfg, clabel) in enumerate(cols):
            ax = axes[i, j]
            pts = fr.corrupt(cfg)
            bev_points(ax, pts, paint=(m == "painted"), s=0.45)
            for b in fr.gt:
                draw_box(ax, b, fill=False, edgecolor=pr.INK, lw=0.9, zorder=4)
            pb = fr.pred(m, cfg)
            for b in pb:
                draw_box(ax, b, fill=True, facecolor=col, alpha=0.30, edgecolor="none", zorder=3)
                draw_box(ax, b, fill=False, edgecolor=col, lw=1.3, zorder=5)
            hit = (np.linalg.norm(fr.gt[:, None, :2] - pb[None, :, :2], axis=2) < 1.0) \
                if len(pb) else np.zeros((len(fr.gt), 0), bool)
            tp, fp = int(hit.any(1).sum()), int((~hit.any(0)).sum()) if len(pb) else 0
            bev_axes(ax, lo, hi)
            ax.text(0.0, -0.015, f"{tp} of {len(fr.gt)} cars found · {fp} false box{'' if fp == 1 else 'es'}",
                    transform=ax.transAxes, fontsize=6.6, color=pr.INK2, va="top", ha="left")
            if i == 0:
                ax.set_title(clabel, loc="left", fontsize=8, pad=4)
            if j == 0:
                ax.set_ylabel(mlabel, fontsize=7.8, color=pr.INK, labelpad=4)
    handles = [Line2D([], [], color=pr.INK, lw=0.9, label="ground truth car")]
    handles += [Patch(fc=(*matplotlib.colors.to_rgb(pr.MODELS[m][2]), 0.3), ec=pr.MODELS[m][2], lw=1.2,
                      label=f"{pr.MODELS[m][1]} prediction") for m, _ in rows]
    handles += [Line2D([], [], ls="none", marker="o", ms=3, mfc="#3987e5", mec="none",
                       label="painted point (early fusion only)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               fontsize=6.8, handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(h_pad=1.4, w_pad=0.4)
    pr.save(fig, out, "fig_failure_case")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--frame", default="002012")
    ap.add_argument("--out", default=str(REPO / "results"))
    args = ap.parse_args()
    fr = Frame(args.bundle, args.frame)
    out = Path(args.out) / "figures"
    fig_paint_overlay(fr, out)
    fig_corruption_gallery(fr, out)
    fig_failure_case(fr, out)


if __name__ == "__main__":
    main()
