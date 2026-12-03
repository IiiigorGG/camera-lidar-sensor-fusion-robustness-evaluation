import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib import font_manager
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perturb.levels import LEVELS

FULL = "3769"

for _f in ("/mnt/c/Windows/Fonts/segoeui.ttf", "/mnt/c/Windows/Fonts/seguisb.ttf"):
    if Path(_f).exists():
        font_manager.fontManager.addfont(_f)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

MODELS = {
    "painted": ("PointPainting (early)", "PointPainting", "#2a78d6", "o"),
    "focals_conv_f": ("Focals Conv-F (deep)", "Focals Conv-F", "#eb6834", "s"),
    "clocs": ("CLOCs (late)", "CLOCs", "#1baf7a", "^"),
    "lidar_only": ("LiDAR-only PointPillars", "LiDAR-only", MUTED, "D"),
}
FUSION = ["painted", "focals_conv_f", "clocs"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 4,
})
FULL_W = 6.3
TEXT_W = 446.5 / 72 - 0.04
SMALL = 7.0
LW, MS = 1.6, 4.6


def model_line(ax, xs, ys, m, **kw):
    label, _, col, mk = MODELS[m]
    ref = m == "lidar_only"
    ax.plot(xs, ys, color=col, lw=1.2 if ref else LW, ls=(0, (3, 2)) if ref else "-",
            marker=mk, ms=MS - (0.8 if ref else 0), mfc=col, mec=SURFACE, mew=0.9,
            zorder=2 if ref else 3, label=label, **kw)


def hgrid(ax):
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def titled(ax, title, sub=None, lines=1):
    pad = 4.0 + lines * 8.8
    ax.set_title(title, pad=pad)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, pad - 2.5),
                    textcoords="offset points", ha="left", va="top", fontsize=SMALL, color=INK2,
                    linespacing=1.15, annotation_clip=False)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


class Results:
    def __init__(self, path):
        self.rows = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["frames"] == FULL:
                    self.rows[(r["model"], r["config"])] = r

    def get(self, model, config, key="3d_mod"):
        r = self.rows.get((model, config))
        return float(r[key]) if r and r.get(key) not in (None, "", "nan") else math.nan

    def rr(self, model, config, key="3d_mod"):
        if model == "lidar_only":
            lid = lidar_part(config)
            if lid is None:
                return 1.0
            config = lid
        if config == "clean":
            return 1.0
        return self.get(model, config, key) / self.get(model, "clean", key)


def lidar_part(config):
    if config == "clean":
        return "clean"
    parts = [p for p in config.split("+") if p.split("@")[0] in ("gaussian_noise", "beam_reduction")]
    return parts[0] if parts else None


SEV = (1, 2, 3)
PANELS = [
    ("Gaussian noise", "gaussian_noise@{s}", "gaussian_noise"),
    ("Beam reduction", "beam_reduction@{s}", "beam_reduction"),
    ("Brightness", "brightness@{s}", "brightness"),
    ("Resolution", "resolution@{s}", "resolution"),
    ("Calib. error", "calib_misalign@{s}", "calib_misalign"),
    ("Calib. shift", "calib_translate@{s}", "calib_translate"),
    ("Noise + brightness", "gaussian_noise@{s}+brightness@{s}", "combo"),
    ("Beams + resolution", "beam_reduction@{s}+resolution@{s}", "combo"),
]
GROUP = {"gaussian_noise": "LiDAR", "beam_reduction": "LiDAR", "brightness": "Camera",
         "resolution": "Camera", "calib_misalign": "Calibration", "calib_translate": "Calibration",
         "combo": "LiDAR + camera"}


def subtitles(levels):
    ev = [math.log2(g) for g in levels["brightness"]["gain"]]
    res = [round(1 / s) for s in levels["resolution"]["scale"]]
    rot = [math.degrees(r) for r in levels["calib_misalign"]["rot_sigma_rad"]]
    tr = [t * 100 for t in levels["calib_misalign"]["trans_sigma_m"]]
    return {
        "gaussian_noise": "σ = " + " / ".join(f"{s * 100:g}" for s in levels["gaussian_noise"]["sigma_m"]) + " cm",
        "beam_reduction": " / ".join(str(b) for b in levels["beam_reduction"]["beams"]) + " of 64 beams",
        "brightness": " / ".join(f"{e:.1f}" for e in ev).replace("-", "−") + " EV",
        "resolution": "scale " + " / ".join(f"1/{r}" for r in res),
        "calib_misalign": "σ = " + " / ".join(f"{r:.2f}" for r in rot) + "°\nσ = "
                          + " / ".join(f"{t:g}" for t in tr) + " cm",
        "calib_translate": " / ".join(f"{t:g}" for t in levels["calib_translate"]["trans_norm_m"]) + " m shift",
        "combo": "both at the same severity",
    }


def fig_rr_curves(res, levels, out):
    subs = subtitles(levels)
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 3.9), sharey=True)
    xs = [0, 1, 2, 3]
    for ax, (title, tpl, key) in zip(axes.flat, PANELS):
        cfgs = ["clean"] + [tpl.format(s=s) for s in SEV]
        hgrid(ax)
        for m in ["lidar_only"] + FUSION:
            ys = [res.rr(m, c) for c in cfgs]
            if all(math.isnan(y) for y in ys[1:]):
                continue
            model_line(ax, xs, ys, m)
        titled(ax, title, subs[key], lines=2)
        ax.set_xticks(xs, ["clean", "L", "M", "H"])
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(0.3, 1.04)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.text(0.03, 0.03, GROUP[key], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.4, color=MUTED, style="italic")
    for ax in axes[:, 0]:
        ax.set_ylabel("RR (AP / own clean AP)")
    handles = [Line2D([], [], color=MODELS[m][2], marker=MODELS[m][3], mec=SURFACE, mew=0.9,
                      lw=1.2 if m == "lidar_only" else LW, ms=MS,
                      ls=(0, (3, 2)) if m == "lidar_only" else "-", label=MODELS[m][0])
               for m in FUSION + ["lidar_only"]]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(h_pad=1.6, w_pad=0.6)
    save(fig, out, "fig_rr_curves")


ROW_GROUPS = [
    ("LiDAR", [f"{n}@{s}" for n in ("gaussian_noise", "beam_reduction") for s in SEV]),
    ("Camera", [f"{n}@{s}" for n in ("brightness", "resolution") for s in SEV] + ["camera_dead@1"]),
    ("Calibration", [f"{n}@{s}" for n in ("calib_misalign", "calib_translate") for s in SEV]),
    ("LiDAR + camera", [f"gaussian_noise@{s}+brightness@{s}" for s in SEV]
     + [f"beam_reduction@{s}+resolution@{s}" for s in SEV]),
]
NICE = {"gaussian_noise": "noise", "beam_reduction": "beams", "brightness": "brightness",
        "resolution": "resolution", "calib_misalign": "calib. error", "calib_translate": "calib. shift",
        "camera_dead": "camera failure"}
SEV_NAME = {1: "L", 2: "M", 3: "H"}


def nice_config(c):
    parts = []
    for p in c.split("+"):
        n, s = p.split("@")
        parts.append(NICE[n] if n == "camera_dead" else f"{NICE[n]} {SEV_NAME[int(s)]}")
    return " + ".join(parts)


def group_mrr(res, m, cfgs):
    v = [res.rr(m, c) for c in cfgs]
    return float(np.mean(v)) if v and not any(math.isnan(x) for x in v) else math.nan


def fig_rr_heatmap(res, out):
    models = FUSION + ["lidar_only"]
    stage = {"painted": "early", "focals_conv_f": "deep", "clocs": "late", "lidar_only": "reference"}
    items = []
    for g, cfgs in ROW_GROUPS:
        items.append(("head", g))
        items += [("row", c) for c in cfgs]
    n = len(items)
    cmap = LinearSegmentedColormap.from_list("loss", BLUE_RAMP)
    vmax = 0.7
    fig, ax = plt.subplots(figsize=(4.7, 6.0))
    for i, (kind, c) in enumerate(items):
        if kind == "head":
            ax.text(-0.62, i + 0.12, c, ha="right", va="center", fontsize=7.6, fontweight="semibold",
                    color=INK)
            continue
        ax.text(-0.62, i, nice_config(c), ha="right", va="center", fontsize=7, color=INK2)
        for j, m in enumerate(models):
            if m == "lidar_only" and lidar_part(c) is None:
                txt, loss = "1", 0.0
            elif m == "lidar_only" and "+" in c:
                txt, loss = "–", None
            else:
                v = res.rr(m, c)
                txt, loss = ("pending", None) if math.isnan(v) else (f"{v:.2f}", 1 - v)
            fc = "#f4f3ef" if loss is None else cmap(min(max(loss, 0), vmax) / vmax)
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.44), 0.94, 0.88, fc=fc, ec="none"))
            lum = np.dot(to_rgb(fc), [0.2126, 0.7152, 0.0722])
            tc = "#ffffff" if lum < 0.45 else (MUTED if txt in ("–", "pending", "1") else INK)
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=tc)
    for j, m in enumerate(models):
        ax.plot([j - 0.3, j + 0.3], [-0.55, -0.55], color=MODELS[m][2], lw=2.4,
                solid_capstyle="round", clip_on=False)
        ax.text(j, -0.85, f"{MODELS[m][1]}\n{stage[m]}", ha="center", va="bottom", fontsize=7,
                color=INK, linespacing=1.15)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(n - 0.5, -0.6)
    ax.axis("off")
    fig.text(0.98, 0.005, "RR = AP / own clean AP · Car 3D R40 mod · darker = more AP lost",
             ha="right", va="bottom", fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.34, right=0.99, top=0.93, bottom=0.03)
    save(fig, out, "fig_rr_heatmap")


def fig_group_mrr(res, out):
    groups = [
        ("LiDAR", ROW_GROUPS[0][1]),
        ("Camera", [f"{n}@{s}" for n in ("brightness", "resolution") for s in SEV]),
        ("Camera failure", ["camera_dead@1"]),
        ("Calib. error", [f"calib_misalign@{s}" for s in SEV]),
        ("Calib. shift", [f"calib_translate@{s}" for s in SEV]),
        ("LiDAR + camera", ROW_GROUPS[3][1]),
    ]
    models = FUSION + ["lidar_only"]
    dodge = {"painted": -0.14, "focals_conv_f": 0.0, "clocs": 0.14, "lidar_only": 0.0}
    fig, ax = plt.subplots(figsize=(FULL_W * 0.72, 2.75))
    for i, (g, cfgs) in enumerate(groups):
        vals = {m: group_mrr(res, m, cfgs) for m in (models if g == "LiDAR" else FUSION)}
        vals = {m: v for m, v in vals.items() if not math.isnan(v)}
        lo, hi = min(vals.values()), max(vals.values())
        ax.plot([lo, hi], [i, i], color=GRID, lw=3.2, solid_capstyle="round", zorder=1)
        for m, v in vals.items():
            ref = m == "lidar_only"
            ax.plot(v, i + (0.0 if ref else dodge[m]), ls="none", marker=MODELS[m][3],
                    ms=MS + 0.8 if ref else MS + 1.4, mfc=MODELS[m][2], mec=SURFACE, mew=1.0,
                    zorder=3)
    ax.axvline(1.0, color=AXIS, lw=0.8, zorder=0)
    ax.text(1.0, -0.75, "no loss", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_yticks(range(len(groups)), [g for g, _ in groups])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=7.8)
    ax.set_ylim(len(groups) - 0.5, -0.8)
    ax.set_xlim(0.58, 1.02)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("mean RR over the group (AP / own clean AP, Car 3D R40 moderate)")
    handles = [Line2D([], [], ls="none", marker=MODELS[m][3], ms=MS + 1, mfc=MODELS[m][2],
                      mec=SURFACE, label=MODELS[m][0]) for m in models]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
              handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    save(fig, out, "fig_group_mrr")


def fig_camera_lost(res, out):
    lid = res.get("lidar_only", "clean")
    rows = [
        ("CC, point-wise concat", 39.5 / 60.0, None),
        ("PointPainting (ours)", res.get("painted", "camera_dead@1") / lid, MODELS["painted"][2]),
        ("PA, PointAugmenting", 47.0 / 60.0, None),
        ("CLOCs (ours)", res.get("clocs", "camera_dead@1") / res.get("clocs_passthrough", "clean"),
         MODELS["clocs"][2]),
        ("TransFusion", 61.7 / 60.0, None),
    ]
    pub_fc = "#d5d4cd"
    fig, ax = plt.subplots(figsize=(FULL_W * 0.78, 2.05))
    for i, (lab, v, col) in enumerate(rows):
        pub = col is None
        ax.barh(i, v, height=0.56, color=pub_fc if pub else col, zorder=3, linewidth=0)
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", ha="left", fontsize=7.2,
                color=INK2 if pub else INK, fontweight="normal" if pub else "semibold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(INK if r[2] is not None else INK2)
    ax.axvline(1.0, color=INK2, lw=0.8, zorder=2)
    ax.text(1.0, -0.72, "own LiDAR-only level", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(len(rows) - 0.5, -0.75)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("AP with the camera lost / AP of the model's own LiDAR-only counterpart")
    fig.text(0.01, 1.0, "grey: Bai et al. 2022, nuScenes mAP, all six cameras dropped   ·   "
             "colour: ours, KITTI val, Car 3D AP R40 moderate", fontsize=6.6, color=MUTED,
             ha="left", va="bottom")
    fig.tight_layout()
    save(fig, out, "fig_camera_lost")


def fig_calib_translate(res, levels, out):
    d = [0.0] + list(levels["calib_translate"]["trans_norm_m"])
    fig, ax = plt.subplots(figsize=(FULL_W * 0.96, 3.0))
    fig.subplots_adjust(left=0.10, right=0.64, bottom=0.17, top=0.93)
    hgrid(ax)
    dead = res.rr("painted", "camera_dead@1")
    ax.plot([-0.04, d[-1]], [dead, dead], color=MODELS["painted"][2], lw=0.8, ls=(0, (1, 2)),
            zorder=1)
    ax.text(0.02, dead + 0.005, f"PointPainting under camera failure ({dead:.2f})", fontsize=SMALL,
            color=INK2, va="bottom", ha="left")
    for m in FUSION:
        ys = [1.0] + [res.rr(m, f"calib_translate@{s}") for s in SEV]
        if all(math.isnan(v) for v in ys[1:]):
            continue
        model_line(ax, d, ys, m)
        ax.annotate(f"{MODELS[m][1]} {ys[-1]:.2f}", (d[-1], ys[-1]), xytext=(7, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=SMALL, color=INK,
                    annotation_clip=False)
    bx = 1.38
    ax.text(bx - 0.03, 1.012, "Bai et al., 1 m", fontsize=SMALL, color=INK2, ha="left", va="bottom",
            clip_on=False)
    for lab, v, ytxt in [("TransFusion", 0.9925, 0.9965), ("PA", 0.9637, 0.9700), ("CC", 0.9550, 0.9435)]:
        ax.plot(bx, v, marker="_", ms=8, mec=MUTED, mew=1.4, zorder=4, clip_on=False)
        ax.text(bx + 0.04, ytxt, f"{lab} {v:.3f}", fontsize=SMALL, color=INK2, va="center", ha="left",
                clip_on=False)
    ax.set_xticks(d, ["0", "0.25", "0.5", "1"])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.62, 1.03)
    ax.set_xlabel("calibration shift (m), random direction, no rotation")
    ax.set_ylabel("RR (AP / own clean AP)")
    save(fig, out, "fig_calib_translate")


def fig_compounding(res, out):
    fig, ax = plt.subplots(figsize=(FULL_W * 0.5, 2.9))
    ax.plot([0.3, 1.0], [0.3, 1.0], color=AXIS, lw=0.9, zorder=1)
    ax.text(0.40, 0.415, "independent damage (below: worse)", fontsize=6.3, color=MUTED, ha="left", va="bottom",
            rotation=45, rotation_mode="anchor")
    for m in FUSION:
        xs, ys = [], []
        for lid, cam in (("gaussian_noise", "brightness"), ("beam_reduction", "resolution")):
            for s in SEV:
                x = res.rr(m, f"{lid}@{s}") * res.rr(m, f"{cam}@{s}")
                y = res.rr(m, f"{lid}@{s}+{cam}@{s}")
                if not (math.isnan(x) or math.isnan(y)):
                    xs.append(x)
                    ys.append(y)
        if xs:
            ax.plot(xs, ys, ls="none", marker=MODELS[m][3], ms=MS + 0.4, mfc=MODELS[m][2],
                    mec=SURFACE, mew=0.9, label=MODELS[m][1], zorder=3)
    ax.annotate("Focals Conv-F,\nnoise + brightness H", (0.74, 0.335), xytext=(0.79, 0.43),
                fontsize=6.3, color=INK2, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=4))
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("RR(LiDAR) × RR(camera), each measured alone")
    ax.set_ylabel("RR of the combination")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, out, "fig_compounding")


def fig_failure_modes(res, out):
    cfgs = [("clean", "Clean"), ("camera_dead@1", "Camera failure"), ("calib_translate@3", "Calib. shift H"),
            ("calib_misalign@3", "Calib. error H"), ("brightness@3", "Brightness H")]
    metrics = [("3d_mod", "3D AP, moderate", 100), ("pred_per_frame", "Boxes per frame", None),
               ("recall_0.7", "Recall (3D IoU > 0.7)", 1)]
    col = MODELS["painted"][2]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.75), sharey=True)
    for ax, (key, title, xmax) in zip(axes, metrics):
        vals = [res.get("painted", c, key) for c, _ in cfgs]
        for i, v in enumerate(vals):
            emph = cfgs[i][0] in ("camera_dead@1", "calib_translate@3")
            ax.barh(i, v, height=0.56, color=MUTED if i == 0 else (col if emph else "#9ec5f4"), zorder=3)
            ax.text(v * 1.015, i, f"{v:.1f}" if key != "recall_0.7" else f"{v:.2f}", va="center",
                    ha="left", fontsize=SMALL, color=INK if emph else INK2)
        ax.set_title(title)
        ax.set_xlim(0, (max(vals) * 1.22) if xmax is None else xmax * 1.0)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(cfgs)), [c[1] for c in cfgs])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].set_ylim(len(cfgs) - 0.5, -0.5)
    axes[0].set_xlim(0, 100)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig_painted_failure_modes")


def fig_ap_vs_lidar_only(res, levels, out):
    subs = subtitles(levels)
    ref = res.get("lidar_only", "clean")
    panels = [("Brightness", "brightness", subs["brightness"]),
              ("Resolution", "resolution", subs["resolution"]),
              ("Calib. error", "calib_misalign", subs["calib_misalign"]),
              ("Calib. shift", "calib_translate", subs["calib_translate"])]
    fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 2.5), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.62]})
    for ax, (title, name, sub) in zip(axes, panels):
        hgrid(ax)
        ax.axhline(ref, color=INK2, lw=0.9, zorder=2)
        for m in ("painted", "clocs"):
            ys = [res.get(m, "clean")] + [res.get(m, f"{name}@{s}") for s in SEV]
            model_line(ax, [0, 1, 2, 3], ys, m)
        titled(ax, title, sub, lines=2)
        ax.set_xticks([0, 1, 2, 3], ["clean", "L", "M", "H"])
        ax.set_xlim(-0.25, 3.25)
    ax = axes[-1]
    hgrid(ax)
    ax.axhline(ref, color=INK2, lw=0.9, zorder=2)
    for i, m in enumerate(("painted", "clocs")):
        v = res.get(m, "camera_dead@1")
        ax.plot(i, v, ls="none", marker=MODELS[m][3], ms=MS + 1.2, mfc=MODELS[m][2], mec=SURFACE,
                mew=1.0, zorder=3)
        ax.annotate(f"{v:.1f}", (i, v), xytext=(0, -10), textcoords="offset points", ha="center",
                    fontsize=SMALL, color=INK)
    titled(ax, "Camera failure", lines=2)
    ax.set_xticks([0, 1], ["early", "late"])
    ax.set_xlim(-0.6, 1.6)
    axes[0].set_ylabel("3D AP, moderate")
    axes[0].set_ylim(50, 82)
    axes[-1].text(0.5, ref + 0.6, f"LiDAR-only\n{ref:.1f}", fontsize=SMALL, color=INK2, ha="center",
                  va="bottom", linespacing=1.1)
    handles = [Line2D([], [], color=MODELS[m][2], marker=MODELS[m][3], mec=SURFACE, lw=LW, ms=MS,
                      label=MODELS[m][0]) for m in ("painted", "clocs")]
    handles.append(Line2D([], [], color=INK2, lw=0.9,
                          label="PointPillars (LiDAR-only)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, "fig_ap_vs_lidar_only")


def fmt(v, d=2):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def table_clean(res, out):
    rows = [("LiDAR-only PointPillars (zoo 7728)", "--", "lidar_only"),
            ("PointPainting (ours)", "early", "painted"),
            ("Focals Conv-F (official ckpt)", "deep", "focals_conv_f"),
            ("CLOCs passthrough (no fusion)", "--", "clocs_passthrough"),
            ("CLOCs (ours, head only)", "late", "clocs")]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Fusion & 3D easy & 3D mod & 3D hard & BEV mod \\", r"\midrule"]
    for name, stage, m in rows:
        v = [res.get(m, "clean", k) for k in ("3d_easy", "3d_mod", "3d_hard", "bev_mod")]
        lines.append(f"{name} & {stage} & " + " & ".join(fmt(x) for x in v) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(out, "tab_clean_ap.tex", lines)


def table_rr(res, out):
    models = FUSION + ["lidar_only"]
    lines = [r"\begin{tabular}{l" + "c" * len(models) + "}", r"\toprule",
             "Corruption & " + " & ".join(MODELS[m][1] for m in models) + r" \\", r"\midrule"]
    for g, cfgs in ROW_GROUPS:
        lines.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (len(models) + 1, g))
        for c in cfgs:
            cells = []
            for m in models:
                if m == "lidar_only" and lidar_part(c) is None:
                    cells.append("1")
                elif m == "lidar_only" and "+" in c:
                    cells.append("--")
                else:
                    cells.append(fmt(res.rr(m, c), 3))
            lines.append(r"\quad " + nice_config(c) + " & " + " & ".join(cells) + r" \\")
        cells = []
        for m in models:
            cfg_used = [c for c in cfgs if not (m == "lidar_only" and ("+" in c or lidar_part(c) is None))]
            cells.append(r"\textbf{" + fmt(group_mrr(res, m, cfg_used), 3) + "}" if cfg_used else "--")
        lines.append(r"\quad mRR & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    _write(out, "tab_rr.tex", lines)


def _write(out, name, lines):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO / "results" / "robustness.csv"))
    ap.add_argument("--out", default=str(REPO / "results"))
    args = ap.parse_args()
    res, levels = Results(args.csv), LEVELS
    figs, tabs = Path(args.out) / "figures", Path(args.out) / "tables"
    fig_rr_curves(res, levels, figs)
    fig_rr_heatmap(res, figs)
    fig_group_mrr(res, figs)
    fig_camera_lost(res, figs)
    fig_calib_translate(res, levels, figs)
    fig_compounding(res, figs)
    fig_failure_modes(res, figs)
    fig_ap_vs_lidar_only(res, levels, figs)
    table_clean(res, tabs)
    table_rr(res, tabs)


if __name__ == "__main__":
    main()
