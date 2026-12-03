import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plot_robustness as pr

INK, INK2, MUTED, SURFACE = pr.INK, pr.INK2, pr.MUTED, pr.SURFACE
DATA_FC = "#f2f1ec"
OP_EC = "#b9b8b0"
CAM, LID = "#7a5c3a", "#3f4a57"


def box(ax, cx, cy, w, h, text, kind="op", fc=None, fs=6.6, bold=False, tc=None):
    style = dict(op=dict(fc=SURFACE, ec=OP_EC, lw=0.8), data=dict(fc=DATA_FC, ec="none", lw=0),
                 fuse=dict(fc=fc, ec="none", lw=0), out=dict(fc=INK, ec="none", lw=0))[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.32", zorder=3, **style))
    color = tc or ("#ffffff" if kind in ("fuse", "out") else INK)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, zorder=4,
            fontweight="semibold" if bold or kind in ("fuse", "out") else "normal", linespacing=1.2)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6.5,
                                 color=color, lw=lw, ls=ls, zorder=2, shrinkA=0, shrinkB=0.6))


def tag(ax, x, y, text, color=MUTED, ha="left"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=5.9, color=color, style="italic", zorder=4)


def fig_fusion_stages(out):
    W, H = 10.0, 1.25
    L, R, C = 2.45, 7.55, 5.0
    lw_, cw = 4.3, 9.4
    rows = [11.6, 9.55, 7.5, 5.45, 3.4, 1.35]
    cols = [
        ("Early fusion", "PointPainting (ours)", "painted", 2,
         [("Mask R-CNN", "op"), None, None], [None, None, None],
         "project points into the image (calib)\nappend s_car to every point",
         [("painted points  N × 6", "data"), ("PointPillars", "op")]),
        ("Deep fusion", "Focals Conv-F", "focals_conv_f", 3,
         [("ResNet-50 features", "op"), None, None], [("voxelize", "op"), ("sparse 3D convs", "op"), None],
         "focal conv: voxels → pixels (calib)\nadd image features to voxel features",
         [("Voxel R-CNN head", "op")]),
        ("Late fusion", "CLOCs (ours, head only)", "clocs", 4,
         [("Mask R-CNN", "op"), ("2D boxes + scores", "data"), None],
         [("PointPillars (frozen)", "op"), ("3D candidates", "data"), None],
         "project 3D boxes into the image (calib)\npair with 2D boxes, re-score (CNN)",
         []),
    ]
    fig, ax = plt.subplots(figsize=(pr.FULL_W, 3.75))
    gap = 0.9
    for k, (stage, model, key, frow, cam, lid, fuse_txt, after) in enumerate(cols):
        x0 = k * (W + gap)
        col = pr.MODELS[key][2]
        ax.text(x0 + 0.3, 13.55, stage, fontsize=8.4, fontweight="semibold", color=INK, va="center")
        ax.plot([x0 + 0.3, x0 + 1.5], [12.95, 12.95], color=col, lw=2.4, solid_capstyle="round")
        ax.text(x0 + 1.75, 12.95, model, fontsize=6.8, color=INK2, va="center")
        box(ax, x0 + L, rows[0], lw_, H, "camera image", "data", bold=True)
        box(ax, x0 + R, rows[0], lw_, H, "LiDAR points", "data", bold=True)
        for lane_x, items in ((L, cam), (R, lid)):
            y_prev = rows[0] - H / 2
            for r, it in enumerate(items, start=1):
                if r >= frow:
                    break
                if it is None:
                    continue
                arrow(ax, x0 + lane_x, y_prev, x0 + lane_x, rows[r] + H / 2)
                box(ax, x0 + lane_x, rows[r], lw_, H, it[0], it[1])
                y_prev = rows[r] - H / 2
            arrow(ax, x0 + lane_x, y_prev, x0 + lane_x, rows[frow] + H * 0.62)
        box(ax, x0 + C, rows[frow], cw, H * 1.24, fuse_txt, "fuse", fc=col, fs=6.3)
        tag(ax, x0 + C + cw / 2 + 0.15, rows[frow] + H * 0.95, "", MUTED)
        y_prev = rows[frow] - H * 0.62
        r = frow
        for txt, kind in after:
            r += 1
            arrow(ax, x0 + C, y_prev, x0 + C, rows[r] + H / 2)
            box(ax, x0 + C, rows[r], cw * 0.62, H, txt, kind)
            y_prev = rows[r] - H / 2
        arrow(ax, x0 + C, y_prev, x0 + C, rows[5] + H / 2)
        box(ax, x0 + C, rows[5], cw * 0.62, H, "3D boxes (Car)", "out")
        if k:
            ax.plot([x0 - gap / 2, x0 - gap / 2], [0.6, 13.9], color="#e6e5df", lw=0.8)
    ly = -0.35
    items = (("data", "data", 0.3), ("op", "network / operation", 4.4),
             ("fuse", "camera meets LiDAR: the only step that uses the calibration", 12.6))
    for kind, lab, x in items:
        if kind == "fuse":
            for i, m in enumerate(pr.FUSION):
                ax.add_patch(FancyBboxPatch((x + i * 0.62, ly - 0.32), 0.5, 0.64,
                                            boxstyle="round,pad=0,rounding_size=0.15",
                                            fc=pr.MODELS[m][2], ec="none"))
            tx = x + 3 * 0.62 + 0.3
        else:
            ax.add_patch(FancyBboxPatch((x, ly - 0.32), 1.1, 0.64, boxstyle="round,pad=0,rounding_size=0.2",
                                        fc=DATA_FC if kind == "data" else SURFACE,
                                        ec=OP_EC if kind == "op" else "none", lw=0.8))
            tx = x + 1.45
        ax.text(tx, ly, lab, fontsize=6.4, color=INK2, va="center")
    ax.set_xlim(0, 3 * W + 2 * gap)
    ax.set_ylim(-0.9, 14.0)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    pr.save(fig, out, "fig_fusion_stages")


def fig_injection(out):
    fig, ax = plt.subplots(figsize=(pr.FULL_W, 2.95))
    H = 4.4
    rows = {"lidar": 21.0, "camera": 14.5, "calib": 8.0}
    disk = {"lidar": "painted points\nN × 6, on disk", "camera": "camera image\non disk",
            "calib": "calibration\nP2 · R0 · Tr_velo→cam"}
    corr = {"lidar": "LiDAR corruption\nnoise on x, y, z · drop beams",
            "camera": "camera corruption\ndarken · downscale · black image",
            "calib": "calibration corruption\nrigid error · pure translation"}
    x1, w1, x2, w2 = 7.6, 13.6, 26.0, 15.2
    for k, y in rows.items():
        box(ax, x1, y, w1, H, disk[k], "data", fs=6.2)
        arrow(ax, x1 + w1 / 2, y, x2 - w2 / 2, y)
        box(ax, x2, y, w2, H, corr[k], "op", fs=6.2)
    ax.text(x2, 25.2, "seeded per (corruption, severity, frame)", ha="center", va="bottom",
            fontsize=6.0, color=MUTED, style="italic")
    px0, px1, py0, py1 = 36.0, 53.2, 4.2, 24.8
    ax.add_patch(FancyBboxPatch((px0, py0), px1 - px0, py1 - py0, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=SURFACE, ec=OP_EC, lw=0.8, zorder=1))
    for k, y in rows.items():
        arrow(ax, x2 + w2 / 2, y, px0, y)
    ax.text(px0 + 1.0, py1 - 1.7, "what each model receives", fontsize=6.8, fontweight="semibold",
            color=INK, va="center")
    entries = [("painted", "PointPainting · LiDAR-only", "corrupted points, re-painted*"),
               ("focals_conv_f", "Focals Conv-F", "points + corrupted image + calib"),
               ("clocs", "CLOCs", "3D candidates + 2D boxes + calib")]
    for i, (m, name, what) in enumerate(entries):
        y = py1 - 5.2 - i * 4.6
        ax.plot([px0 + 1.0, px0 + 1.0], [y - 1.15, y + 1.15], color=pr.MODELS[m][2], lw=2.4,
                solid_capstyle="round")
        ax.text(px0 + 1.8, y + 0.55, name, fontsize=6.3, fontweight="semibold", color=INK, va="center")
        ax.text(px0 + 1.8, y - 0.75, what, fontsize=6.0, color=INK2, va="center")
    ax.text(px0 + 1.0, py0 + 1.5, "* projected with the corrupted calib onto\n"
            "   the cached Mask R-CNN map (s_car)", fontsize=5.5, color=MUTED, va="center",
            linespacing=1.25)
    xm, wm = 59.2, 8.6
    box(ax, xm, 14.5, wm, 6.4, "KITTI metric\nCar 3D AP R40", "out", fs=6.3)
    arrow(ax, px1, 14.5, xm - wm / 2, 14.5)
    yb = 1.6
    ax.plot([x1, x1, xm, xm], [rows["calib"] - H / 2, yb, yb, 14.5 - 3.4], color=INK2, lw=0.9,
            ls=(0, (3, 2)), zorder=2)
    arrow(ax, xm, 14.5 - 4.0, xm, 14.5 - 3.25, color=INK2)
    ax.text((x1 + xm) / 2, yb + 0.5, "clean calibration: GT boxes, FOV filter, box → camera conversion",
            ha="center", va="bottom", fontsize=6.0, color=INK2, zorder=3,
            bbox=dict(fc=SURFACE, ec="none", pad=0.6))
    ax.text(0.6, 27.6, "CorruptedKittiDataset (evaluation only)", fontsize=8.2, fontweight="semibold",
            color=INK, va="center")
    ax.set_xlim(0, 64.0)
    ax.set_ylim(0.4, 28.8)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    pr.save(fig, out, "fig_injection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pr.REPO / "results" / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    fig_fusion_stages(out)
    fig_injection(out)


if __name__ == "__main__":
    main()
