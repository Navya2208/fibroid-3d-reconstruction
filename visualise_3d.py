# import sys
# import importlib, types
# _pip_mpl = "/home/sony-r301/.local/lib/python3.10/site-packages"
# if _pip_mpl not in sys.path:
#     sys.path.insert(0, _pip_mpl)
# for _key in list(sys.modules.keys()):
#     if "mpl_toolkits" in _key:
#         del sys.modules[_key]

# """
# visualise_3d.py — 3D surface mesh render of predicted vs ground truth fibroid volumes.

# Uses marching cubes to extract the fibroid surface from the binary .nii.gz volumes,
# then renders both meshes together in a single 3D figure from multiple angles.

# Requirements:
#     pip install scikit-image --break-system-packages

# Usage:
#     python3 visualise_3d.py                              # all primary subjects
#     python3 visualise_3d.py --model v6                   # use v6 outputs
#     python3 visualise_3d.py --subject UMD_221129_251     # single subject
#     python3 visualise_3d.py --top 12                     # top-12 by Dice only
#     python3 visualise_3d.py --summary_only               # skip per-subject, make panel

# Output:
#     output/viz_3d_{model}/{subject_id}_3d.png            # per-subject 4-view render
#     output/viz_3d_{model}/summary_3d.png                 # panel of all subjects
# """

# import argparse
# import csv
# import os
# from pathlib import Path

# import nibabel as nib
# import numpy as np
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d.art3d import Poly3DCollection
# from tqdm import tqdm

# try:
#     from skimage.measure import marching_cubes
# except ImportError:
#     print("❌ scikit-image not found. Run:")
#     print("   pip install scikit-image --break-system-packages")
#     exit(1)

# # ─────────────────────────────────────────────
# # CONFIG
# # ─────────────────────────────────────────────
# RECON_DIRS = {
#     "v6":  "output/test_reconstructions_v3",
#     "v8b": "output/test_reconstructions_v8b",
# }
# CSV_FILES = {
#     "v6":  "logs/test_eval_v3_results.csv",
#     "v8b": "logs/test_eval_v8b_results.csv",
# }

# DPI         = 150
# GT_COLOR    = (0.20, 0.85, 0.40, 0.30)   # green, semi-transparent
# PRED_COLOR  = (0.95, 0.25, 0.25, 0.45)   # red, slightly more opaque
# GT_EDGE     = (0.10, 0.60, 0.20, 0.08)
# PRED_EDGE   = (0.70, 0.10, 0.10, 0.08)

# # 4 viewpoints: (elevation, azimuth)
# VIEWS = [
#     (30,  45,  "Front-Left"),
#     (30,  135, "Front-Right"),
#     (70,  90,  "Top-Down"),
#     (10,  90,  "Front"),
# ]


# # ─────────────────────────────────────────────
# # HELPERS
# # ─────────────────────────────────────────────

# def load_vol(path: str) -> np.ndarray:
#     return nib.load(path).get_fdata().astype(np.float32)


# def vol_to_mesh(vol: np.ndarray, level: float = 0.5):
#     """
#     Run marching cubes on a binary volume.
#     Returns (verts, faces) or (None, None) if volume is empty.
#     """
#     if vol.sum() < 10:
#         return None, None
#     try:
#         verts, faces, _, _ = marching_cubes(vol, level=level, step_size=1)
#         return verts, faces
#     except Exception:
#         return None, None


# def mesh_to_poly(verts, faces, color):
#     """Convert marching cubes output to a Poly3DCollection."""
#     mesh = Poly3DCollection(
#         verts[faces],
#         alpha=color[3],
#         facecolor=color[:3],
#         edgecolor="none",
#         linewidth=0
#     )
#     return mesh


# def get_vol_bounds(vol: np.ndarray):
#     """Return (min, max) coordinate bounds of the non-zero region."""
#     coords = np.argwhere(vol > 0.5)
#     if len(coords) == 0:
#         return np.array([0, 0, 0]), np.array(vol.shape)
#     return coords.min(axis=0), coords.max(axis=0)


# # ─────────────────────────────────────────────
# # PER-SUBJECT 3D FIGURE
# # ─────────────────────────────────────────────

# def plot_subject_3d(sid, gt_vol, pred_vol, dice, recall, precision, out_path):
#     """
#     4-panel figure showing GT + Pred meshes from 4 viewpoints.
#     """
#     gt_verts,   gt_faces   = vol_to_mesh(gt_vol)
#     pred_verts, pred_faces = vol_to_mesh(pred_vol)

#     if gt_verts is None and pred_verts is None:
#         print(f"  Skipping {sid} — both volumes empty")
#         return

#     fig = plt.figure(figsize=(14, 4.2), facecolor="#0d0d0d")

#     fig.text(
#         0.5, 0.97,
#         f"{sid}   |   Dice {dice:.3f}   Precision {precision:.3f}   Recall {recall:.3f}",
#         ha="center", va="top", fontsize=9, color="white",
#         fontfamily="monospace", fontweight="bold"
#     )

#     # Axis bounds — use GT to set consistent limits
#     ref_vol  = gt_vol if gt_verts is not None else pred_vol
#     mn, mx   = get_vol_bounds(ref_vol)
#     pad      = 8
#     lim_min  = max(0, mn.min() - pad)
#     lim_max  = min(ref_vol.shape[0], mx.max() + pad)

#     for vi, (elev, azim, view_label) in enumerate(VIEWS):
#         ax = fig.add_subplot(1, 4, vi + 1, projection="3d",
#                              facecolor="#0d0d0d")

#         # Draw GT mesh
#         if gt_verts is not None:
#             ax.add_collection3d(mesh_to_poly(gt_verts, gt_faces, GT_COLOR))

#         # Draw Pred mesh
#         if pred_verts is not None:
#             ax.add_collection3d(mesh_to_poly(pred_verts, pred_faces, PRED_COLOR))

#         ax.set_xlim(lim_min, lim_max)
#         ax.set_ylim(lim_min, lim_max)
#         ax.set_zlim(lim_min, lim_max)
#         ax.view_init(elev=elev, azim=azim)

#         ax.set_xlabel("X", fontsize=5, color="#555555", labelpad=1)
#         ax.set_ylabel("Y", fontsize=5, color="#555555", labelpad=1)
#         ax.set_zlabel("Z", fontsize=5, color="#555555", labelpad=1)
#         ax.tick_params(colors="#333333", labelsize=4)
#         for spine in ax.spines.values():
#             spine.set_edgecolor("#222222")
#         ax.xaxis.pane.fill = False
#         ax.yaxis.pane.fill = False
#         ax.zaxis.pane.fill = False
#         ax.xaxis.pane.set_edgecolor("#1e1e1e")
#         ax.yaxis.pane.set_edgecolor("#1e1e1e")
#         ax.zaxis.pane.set_edgecolor("#1e1e1e")
#         ax.grid(True, color="#1e1e1e", linewidth=0.4)

#         ax.set_title(view_label, fontsize=7, color="#888888",
#                      fontfamily="monospace", pad=4)

#     # Legend
#     from matplotlib.patches import Patch
#     legend_elements = [
#         Patch(facecolor=GT_COLOR[:3],   alpha=0.7, label="Ground Truth"),
#         Patch(facecolor=PRED_COLOR[:3], alpha=0.7, label="Prediction"),
#     ]
#     fig.legend(
#         handles=legend_elements,
#         loc="lower center", ncol=2,
#         fontsize=7.5, framealpha=0.15,
#         labelcolor="white", facecolor="#1a1a1a",
#         edgecolor="#333333",
#         bbox_to_anchor=(0.5, -0.01)
#     )

#     plt.tight_layout(rect=[0, 0.06, 1, 0.94])
#     plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
#                 facecolor=fig.get_facecolor())
#     plt.close(fig)


# # ─────────────────────────────────────────────
# # SUMMARY PANEL
# # ─────────────────────────────────────────────

# def plot_summary_3d(subjects, recon_dir, out_path, title):
#     """
#     One 3D thumbnail per subject (single front-left view).
#     Sorted best → worst Dice.
#     """
#     subjects_sorted = sorted(subjects, key=lambda x: x["dice"], reverse=True)
#     n       = len(subjects_sorted)
#     n_cols  = min(6, n)
#     n_rows  = (n + n_cols - 1) // n_cols

#     fig = plt.figure(figsize=(n_cols * 2.4, n_rows * 2.6 + 0.7),
#                      facecolor="#0d0d0d")
#     fig.suptitle(title, fontsize=9, color="white",
#                  fontfamily="monospace", fontweight="bold", y=1.005)

#     for i, subj in enumerate(tqdm(subjects_sorted, desc="Summary thumbnails")):
#         sid  = subj["subject"]
#         dice = subj["dice"]

#         pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
#         gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

#         ax = fig.add_subplot(n_rows, n_cols, i + 1, projection="3d",
#                              facecolor="#0d0d0d")

#         if pred_path.exists() and gt_path.exists():
#             gt_vol   = load_vol(str(gt_path))
#             pred_vol = load_vol(str(pred_path))

#             gt_verts,   gt_faces   = vol_to_mesh(gt_vol)
#             pred_verts, pred_faces = vol_to_mesh(pred_vol)

#             if gt_verts is not None:
#                 ax.add_collection3d(mesh_to_poly(gt_verts, gt_faces, GT_COLOR))
#             if pred_verts is not None:
#                 ax.add_collection3d(mesh_to_poly(pred_verts, pred_faces, PRED_COLOR))

#             ref_vol = gt_vol if gt_verts is not None else pred_vol
#             mn, mx  = get_vol_bounds(ref_vol)
#             pad     = 6
#             lim_min = max(0, mn.min() - pad)
#             lim_max = min(ref_vol.shape[0], mx.max() + pad)
#             ax.set_xlim(lim_min, lim_max)
#             ax.set_ylim(lim_min, lim_max)
#             ax.set_zlim(lim_min, lim_max)
#         else:
#             ax.text2D(0.5, 0.5, "missing", ha="center", va="center",
#                       color="#555555", fontsize=6, transform=ax.transAxes)

#         ax.view_init(elev=30, azim=45)
#         ax.set_axis_off()
#         ax.xaxis.pane.fill = False
#         ax.yaxis.pane.fill = False
#         ax.zaxis.pane.fill = False

#         colour = ("#44dd77" if dice >= 0.65
#                   else "#f5c842" if dice >= 0.45
#                   else "#ff5555")
#         ax.set_title(f"{sid.split('_')[-1]}  {dice:.3f}",
#                      fontsize=6, color=colour,
#                      fontfamily="monospace", pad=2)

#     plt.tight_layout(pad=0.5)
#     plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
#                 facecolor=fig.get_facecolor())
#     plt.close(fig)
#     print(f"  Saved 3D summary → {out_path}")


# # ─────────────────────────────────────────────
# # MAIN
# # ─────────────────────────────────────────────

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--model",   default="v8b",
#                         choices=list(RECON_DIRS.keys()))
#     parser.add_argument("--subject", default=None)
#     parser.add_argument("--top",     type=int, default=None)
#     parser.add_argument("--summary_only", action="store_true")
#     args = parser.parse_args()

#     recon_dir = RECON_DIRS[args.model]
#     csv_file  = CSV_FILES[args.model]
#     out_dir   = f"output/viz_3d_{args.model}"
#     os.makedirs(out_dir, exist_ok=True)

#     if not Path(csv_file).exists():
#         print(f"CSV not found: {csv_file}")
#         return

#     with open(csv_file) as f:
#         rows = list(csv.DictReader(f))

#     primary = [r for r in rows if r.get("cohort", "primary") == "primary"]

#     if args.subject:
#         primary = [r for r in primary if r["subject"] == args.subject]
#         if not primary:
#             print(f"Subject {args.subject} not found.")
#             return

#     primary.sort(key=lambda r: float(r["dice"]), reverse=True)

#     if args.top:
#         primary = primary[:args.top]

#     print(f"\nModel   : {args.model}")
#     print(f"Recon   : {recon_dir}")
#     print(f"Output  : {out_dir}")
#     print(f"Subjects: {len(primary)}\n")

#     # ── Per-subject 4-view renders ─────────────────────────────────────────
#     if not args.summary_only:
#         for row in tqdm(primary, desc="3D renders"):
#             sid  = row["subject"]
#             dice = float(row["dice"])
#             rec  = float(row["recall"])
#             prec = float(row["precision"])

#             pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
#             gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

#             if not pred_path.exists() or not gt_path.exists():
#                 print(f"  Skipping {sid} — .nii.gz missing")
#                 continue

#             gt_vol   = load_vol(str(gt_path))
#             pred_vol = load_vol(str(pred_path))

#             plot_subject_3d(
#                 sid, gt_vol, pred_vol, dice, rec, prec,
#                 f"{out_dir}/{sid}_3d.png"
#             )

#         print(f"\n✅ Per-subject 3D renders → {out_dir}/")

#     # ── Summary panel ──────────────────────────────────────────────────────
#     mean_dice = np.mean([float(r["dice"]) for r in primary])
#     plot_summary_3d(
#         [{"subject": r["subject"], "dice": float(r["dice"])} for r in primary],
#         recon_dir,
#         f"{out_dir}/summary_3d.png",
#         f"Fibroid 3D Reconstruction — {args.model.upper()} | "
#         f"n={len(primary)} | Mean Dice {mean_dice:.3f}"
#     )

#     print(f"\nOpen with:")
#     print(f"  eog {out_dir}/summary_3d.png")
#     if not args.summary_only:
#         best = primary[0]["subject"]
#         print(f"  eog {out_dir}/{best}_3d.png   # best subject")


# if __name__ == "__main__":
#     main()

# import sys
# sys.path = [p for p in sys.path if "dist-packages" not in p]

import sys
import os

# Ensure local packages (~/.local) take priority over system packages (/usr/lib)
local_path = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if local_path in sys.path:
    sys.path.remove(local_path)
sys.path.insert(0, local_path)

# Clear existing references to ensure the fresh version is loaded
for module in list(sys.modules.keys()):
    if "mpl_toolkits" in module or "matplotlib" in module:
        del sys.modules[module]

"""
visualise_3d.py — 3D surface mesh render of predicted vs ground truth fibroid volumes.
Uses vedo + marching cubes for clean, publication-quality renders.

Requirements:
    pip install vedo scikit-image --break-system-packages

Usage:
    python3 visualise_3d.py                              # all primary subjects (v8b)
    python3 visualise_3d.py --model v6                   # use v6 outputs
    python3 visualise_3d.py --subject UMD_221129_251     # single subject
    python3 visualise_3d.py --top 12                     # top-12 by Dice only
    python3 visualise_3d.py --summary_only               # skip per-subject, panel only

Output:
    output/viz_3d_{model}/{subject_id}_3d.png            # per-subject 4-view render
    output/viz_3d_{model}/summary_3d.png                 # panel of all subjects
"""

import argparse
import csv
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

try:
    import vedo as vd
    from vedo import Plotter
except ImportError:
    print("vedo not found. Run:")
    print("   pip install vedo --break-system-packages")
    sys.exit(1)

try:
    from skimage.measure import marching_cubes
except ImportError:
    print("scikit-image not found. Run:")
    print("   pip install scikit-image --break-system-packages")
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RECON_DIRS = {
    "v6":  "output/test_reconstructions_v3",
    "v8b": "output/test_reconstructions_v8b",
}
CSV_FILES = {
    "v6":  "logs/test_eval_v3_results.csv",
    "v8b": "logs/test_eval_v8b_results.csv",
}

DPI = 150

# 4 viewpoints (elevation degrees, azimuth degrees, label)
VIEWS = [
    (30,  45,  "Front-Left"),
    (30,  135, "Front-Right"),
    (70,  90,  "Top-Down"),
    (10,  90,  "Front"),
]

GT_RGB     = (50,  220, 100)   # green
PRED_RGB   = (240, 60,  60)    # red
GT_ALPHA   = 0.35
PRED_ALPHA = 0.55


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_vol(path):
    return nib.load(path).get_fdata().astype(np.float32)


def vol_to_mesh(vol, level=0.5):
    """Marching cubes → vedo Mesh, or None if volume empty."""
    if vol.sum() < 10:
        return None
    try:
        verts, faces, _, _ = marching_cubes(vol, level=level, step_size=1)
        return vd.Mesh([verts, faces])
    except Exception as e:
        print(f"    marching_cubes failed: {e}")
        return None


def render_views(gt_mesh, pred_mesh, vol_shape, views, size=(400, 400)):
    """
    Render each view offscreen with vedo.
    Returns list of (H, W, 3) uint8 numpy arrays.
    """
    cx = vol_shape[0] / 2
    cy = vol_shape[1] / 2
    cz = vol_shape[2] / 2
    dist = max(vol_shape) * 2.2

    images = []
    for elev, azim, _ in views:
        plt_v = Plotter(offscreen=True, size=size, bg=(13, 13, 13))

        if gt_mesh is not None:
            gm = gt_mesh.clone().color(GT_RGB).alpha(GT_ALPHA)
            plt_v.add(gm)

        if pred_mesh is not None:
            pm = pred_mesh.clone().color(PRED_RGB).alpha(PRED_ALPHA)
            plt_v.add(pm)

        elev_r = np.radians(elev)
        azim_r = np.radians(azim)
        cam_x  = cx + dist * np.cos(elev_r) * np.cos(azim_r)
        cam_y  = cy + dist * np.cos(elev_r) * np.sin(azim_r)
        cam_z  = cz + dist * np.sin(elev_r)

        plt_v.camera.SetPosition(cam_x, cam_y, cam_z)
        plt_v.camera.SetFocalPoint(cx, cy, cz)
        plt_v.camera.SetViewUp(0, 0, 1)

        plt_v.show(resetcam=False)
        img = plt_v.screenshot(asarray=True)
        plt_v.close()
        images.append(img)

    return images


# ─────────────────────────────────────────────
# PER-SUBJECT FIGURE  — 4 views side by side
# ─────────────────────────────────────────────

def plot_subject_3d(sid, gt_vol, pred_vol, dice, recall, precision, out_path):
    gt_mesh   = vol_to_mesh(gt_vol)
    pred_mesh = vol_to_mesh(pred_vol)

    if gt_mesh is None and pred_mesh is None:
        print(f"  Skipping {sid} — both volumes empty")
        return

    view_imgs = render_views(gt_mesh, pred_mesh, gt_vol.shape, VIEWS,
                             size=(400, 400))

    fig, axes = plt.subplots(1, len(VIEWS),
                             figsize=(len(VIEWS) * 3.8, 4.4),
                             facecolor="#0d0d0d")

    fig.text(
        0.5, 0.97,
        f"{sid}   |   Dice {dice:.3f}   Precision {precision:.3f}   Recall {recall:.3f}",
        ha="center", va="top", fontsize=9, color="white",
        fontfamily="monospace", fontweight="bold"
    )

    for ax, img, (_, _, label) in zip(axes, view_imgs, VIEWS):
        ax.imshow(img)
        ax.set_title(label, fontsize=7.5, color="#aaaaaa",
                     fontfamily="monospace", pad=3)
        ax.axis("off")

    legend_elements = [
        Patch(facecolor=[c/255 for c in GT_RGB],   alpha=0.8, label="Ground Truth"),
        Patch(facecolor=[c/255 for c in PRED_RGB], alpha=0.8, label="Prediction"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2,
               fontsize=8, framealpha=0.15, labelcolor="white",
               facecolor="#1a1a1a", edgecolor="#333333",
               bbox_to_anchor=(0.5, -0.01))

    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ─────────────────────────────────────────────
# SUMMARY PANEL  — one thumbnail per subject
# ─────────────────────────────────────────────

def plot_summary_3d(subjects, recon_dir, out_path, title):
    subjects_sorted = sorted(subjects, key=lambda x: x["dice"], reverse=True)
    n      = len(subjects_sorted)
    n_cols = min(6, n)
    n_rows = (n + n_cols - 1) // n_cols

    thumbs = []
    for subj in tqdm(subjects_sorted, desc="3D thumbnails"):
        sid       = subj["subject"]
        pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
        gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

        if pred_path.exists() and gt_path.exists():
            gm = vol_to_mesh(load_vol(str(gt_path)))
            pm = vol_to_mesh(load_vol(str(pred_path)))
            ref_vol = load_vol(str(gt_path))
            imgs = render_views(gm, pm, ref_vol.shape,
                                [(30, 45, "")], size=(220, 220))
            thumbs.append(imgs[0])
        else:
            thumbs.append(np.zeros((220, 220, 3), dtype=np.uint8))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.2, n_rows * 2.5 + 0.7),
                             facecolor="#0d0d0d")
    axes = np.array(axes).reshape(-1)
    fig.suptitle(title, fontsize=9, color="white",
                 fontfamily="monospace", fontweight="bold", y=1.005)

    for i, (subj, img) in enumerate(zip(subjects_sorted, thumbs)):
        dice = subj["dice"]
        ax   = axes[i]
        ax.imshow(img)
        ax.axis("off")
        colour = ("#44dd77" if dice >= 0.65
                  else "#f5c842" if dice >= 0.45
                  else "#ff5555")
        ax.set_title(f"{subj['subject'].split('_')[-1]}  {dice:.3f}",
                     fontsize=6, color=colour,
                     fontfamily="monospace", pad=2)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved 3D summary → {out_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        default="v8b",
                        choices=list(RECON_DIRS.keys()))
    parser.add_argument("--subject",      default=None)
    parser.add_argument("--top",          type=int, default=None)
    parser.add_argument("--summary_only", action="store_true")
    args = parser.parse_args()

    recon_dir = RECON_DIRS[args.model]
    csv_file  = CSV_FILES[args.model]
    out_dir   = f"output/viz_3d_{args.model}"
    os.makedirs(out_dir, exist_ok=True)

    if not Path(csv_file).exists():
        print(f"CSV not found: {csv_file}")
        return

    with open(csv_file) as f:
        rows = list(csv.DictReader(f))

    primary = [r for r in rows if r.get("cohort", "primary") == "primary"]

    if args.subject:
        primary = [r for r in primary if r["subject"] == args.subject]
        if not primary:
            print(f"Subject {args.subject} not found.")
            return

    primary.sort(key=lambda r: float(r["dice"]), reverse=True)
    if args.top:
        primary = primary[:args.top]

    print(f"\nModel   : {args.model}")
    print(f"Recon   : {recon_dir}")
    print(f"Output  : {out_dir}")
    print(f"Subjects: {len(primary)}\n")

    # ── Per-subject 4-view renders ──────────────────────────────────────
    if not args.summary_only:
        for row in tqdm(primary, desc="3D renders"):
            sid  = row["subject"]
            dice = float(row["dice"])
            rec  = float(row["recall"])
            prec = float(row["precision"])

            pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
            gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

            if not pred_path.exists() or not gt_path.exists():
                print(f"  Skipping {sid} — .nii.gz missing")
                continue

            plot_subject_3d(
                sid,
                load_vol(str(gt_path)),
                load_vol(str(pred_path)),
                dice, rec, prec,
                f"{out_dir}/{sid}_3d.png"
            )

        print(f"\n✅ Per-subject 3D renders → {out_dir}/")

    # ── Summary panel ───────────────────────────────────────────────────
    mean_dice = np.mean([float(r["dice"]) for r in primary])
    plot_summary_3d(
        [{"subject": r["subject"], "dice": float(r["dice"])} for r in primary],
        recon_dir,
        f"{out_dir}/summary_3d.png",
        f"Fibroid 3D Reconstruction — {args.model.upper()} | "
        f"n={len(primary)} | Mean Dice {mean_dice:.3f}"
    )

    print(f"\nOpen with:")
    print(f"  eog {out_dir}/summary_3d.png")
    if not args.summary_only and primary:
        print(f"  eog {out_dir}/{primary[0]['subject']}_3d.png   # best subject")


if __name__ == "__main__":
    main()