"""
visualise_results.py — Multi-slice grid visualisation for fibroid reconstruction results.

Generates a publication-quality figure for each test subject showing:
  - Row 1: Axial slices    (top-down view)
  - Row 2: Coronal slices  (front view)
  - Row 3: Sagittal slices (side view)

Each row shows 7 evenly-spaced slices across the volume.
Columns are colour-coded: GT=green, Pred=red, Overlay=both.

Output: output/viz_results/{subject_id}_grid.png
        output/viz_results/summary_grid.png  ← top-N subjects on one figure

Usage:
    python3 visualise_results.py                         # all subjects
    python3 visualise_results.py --model v6              # choose model version
    python3 visualise_results.py --subject UMD_221129_251  # single subject
    python3 visualise_results.py --top 12                # summary of top-12 by Dice
"""

import argparse
import csv
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG  — edit these if your paths differ
# ─────────────────────────────────────────────
RECON_DIRS = {
    "v6":  "output/test_reconstructions_v3",
    "v8b": "output/test_reconstructions_v8b",
}
CSV_FILES = {
    "v6":  "logs/test_eval_v3_results.csv",
    "v8b": "logs/test_eval_v8b_results.csv",
}

N_SLICES_PER_PLANE = 7     # columns in the grid
DPI                = 150
CMAP_BACKGROUND    = "gray"

# Colours
GT_COLOUR   = (0.20, 0.85, 0.40)   # green
PRED_COLOUR = (0.95, 0.25, 0.25)   # red
OL_GT_ALPHA = 0.55
OL_PR_ALPHA = 0.65


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_vol(path: str) -> np.ndarray:
    return nib.load(path).get_fdata().astype(np.float32)


def get_slices(vol: np.ndarray, axis: int, n: int) -> list:
    """Return n evenly-spaced 2D slices along `axis`."""
    size    = vol.shape[axis]
    indices = np.linspace(0, size - 1, n, dtype=int)
    slices  = []
    for i in indices:
        if axis == 0:   s = vol[i, :, :]
        elif axis == 1: s = vol[:, i, :]
        else:           s = vol[:, :, i]
        slices.append(s)
    return slices


def make_overlay(gt_slice, pred_slice):
    """
    Returns an RGBA image:
      GT only     → green
      Pred only   → red
      Overlap     → yellow
      Background  → black
    """
    h, w  = gt_slice.shape
    rgba  = np.zeros((h, w, 4), dtype=np.float32)

    gt   = gt_slice   > 0.5
    pred = pred_slice > 0.5

    # GT only — green
    mask = gt & ~pred
    rgba[mask] = [*GT_COLOUR,   0.85]

    # Pred only — red
    mask = pred & ~gt
    rgba[mask] = [*PRED_COLOUR, 0.85]

    # Overlap — yellow
    mask = gt & pred
    rgba[mask] = [1.0, 0.92, 0.1, 0.95]

    return rgba


def find_best_axis_slice(vol: np.ndarray) -> int:
    """Return index of the slice with most fibroid voxels (for thumbnail)."""
    best, best_i = 0, vol.shape[2] // 2
    for i in range(vol.shape[2]):
        s = vol[:, :, i].sum()
        if s > best:
            best, best_i = s, i
    return best_i


# ─────────────────────────────────────────────
# PER-SUBJECT FIGURE
# ─────────────────────────────────────────────

def plot_subject(sid: str, gt_vol: np.ndarray, pred_vol: np.ndarray,
                 dice: float, recall: float, precision: float,
                 out_path: str):
    """
    3-row × (N_SLICES_PER_PLANE × 3) column grid.
    Within each row: [GT slices | Pred slices | Overlay slices]
    """
    planes     = [("Axial", 2), ("Coronal", 1), ("Sagittal", 0)]
    n          = N_SLICES_PER_PLANE
    n_cols     = n * 3          # GT block | Pred block | Overlay block
    n_rows     = len(planes)

    fig = plt.figure(figsize=(n_cols * 1.05, n_rows * 1.35 + 1.1),
                     facecolor="#0d0d0d")

    # Title
    fig.text(
        0.5, 0.985,
        f"{sid}   |   Dice {dice:.3f}   Precision {precision:.3f}   Recall {recall:.3f}",
        ha="center", va="top", fontsize=9, color="white",
        fontfamily="monospace", fontweight="bold"
    )

    # Column-group labels
    for ci, label in enumerate(["GROUND TRUTH", "PREDICTION", "OVERLAY"]):
        x = (ci * n + n / 2) / n_cols
        fig.text(x, 0.958, label, ha="center", va="top",
                 fontsize=7.5, color=["#44dd77", "#ff5555", "#f5e642"][ci],
                 fontfamily="monospace", fontweight="bold")

    gs = gridspec.GridSpec(
        n_rows, n_cols,
        figure=fig,
        top=0.935, bottom=0.04,
        left=0.035, right=0.985,
        hspace=0.06, wspace=0.03
    )

    for row_i, (plane_name, axis) in enumerate(planes):
        gt_slices   = get_slices(gt_vol,   axis, n)
        pred_slices = get_slices(pred_vol, axis, n)

        # Row label
        fig.text(
            0.012, 1 - (row_i + 0.5) / n_rows,
            plane_name, ha="center", va="center",
            fontsize=6.5, color="#aaaaaa",
            fontfamily="monospace", rotation=90
        )

        for col_i in range(n):
            gt_s   = gt_slices[col_i]
            pred_s = pred_slices[col_i]

            # ── GT ──────────────────────────────────────
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow(gt_s.T, cmap="Greens", vmin=0, vmax=1,
                      origin="lower", aspect="auto")
            ax.axis("off")
            if row_i == 0 and col_i == 0:
                ax.set_title("GT", fontsize=5, color="#44dd77", pad=2)

            # ── Prediction ──────────────────────────────
            ax = fig.add_subplot(gs[row_i, n + col_i])
            ax.imshow(pred_s.T, cmap="Reds", vmin=0, vmax=1,
                      origin="lower", aspect="auto")
            ax.axis("off")

            # ── Overlay ─────────────────────────────────
            ax = fig.add_subplot(gs[row_i, 2 * n + col_i])
            bg = np.zeros((*gt_s.T.shape, 3))
            ax.imshow(bg, origin="lower", aspect="auto")
            ax.imshow(make_overlay(gt_s.T, pred_s.T),
                      origin="lower", aspect="auto", interpolation="nearest")
            ax.axis("off")

    # Legend
    legend_elements = [
        Patch(facecolor=GT_COLOUR,   label="GT only"),
        Patch(facecolor=PRED_COLOUR, label="Pred only"),
        Patch(facecolor=(1.0, 0.92, 0.1), label="Overlap"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center",
        ncol=3, fontsize=6.5, framealpha=0.15,
        labelcolor="white", facecolor="#1a1a1a",
        edgecolor="#444444", bbox_to_anchor=(0.5, 0.0)
    )

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ─────────────────────────────────────────────
# SUMMARY GRID  (thumbnail per subject)
# ─────────────────────────────────────────────

def plot_summary(subjects: list, recon_dir: str, out_path: str, title: str):
    """
    One thumbnail per subject — best axial overlay slice + Dice label.
    Sorted by Dice descending.
    """
    subjects_sorted = sorted(subjects, key=lambda x: x["dice"], reverse=True)
    n               = len(subjects_sorted)
    n_cols          = min(6, n)
    n_rows          = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.0, n_rows * 2.2 + 0.6),
        facecolor="#0d0d0d"
    )
    axes = np.array(axes).reshape(-1)

    fig.suptitle(title, fontsize=10, color="white",
                 fontfamily="monospace", fontweight="bold", y=1.01)

    for i, subj in enumerate(subjects_sorted):
        sid  = subj["subject"]
        dice = subj["dice"]
        ax   = axes[i]

        pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
        gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

        if pred_path.exists() and gt_path.exists():
            pred_vol = load_vol(str(pred_path))
            gt_vol   = load_vol(str(gt_path))
            best_i   = find_best_axis_slice(gt_vol)
            gt_s     = gt_vol[:, :, best_i].T
            pred_s   = pred_vol[:, :, best_i].T
            bg       = np.zeros((*gt_s.shape, 3))
            ax.imshow(bg, origin="lower", aspect="auto")
            ax.imshow(make_overlay(gt_s, pred_s),
                      origin="lower", aspect="auto", interpolation="nearest")
        else:
            ax.set_facecolor("#1a1a1a")
            ax.text(0.5, 0.5, "missing", ha="center", va="center",
                    color="#666666", fontsize=6, transform=ax.transAxes)

        # Dice colour: green=good, amber=mid, red=poor
        colour = ("#44dd77" if dice >= 0.65
                  else "#f5c842" if dice >= 0.45
                  else "#ff5555")
        ax.set_title(f"{sid.split('_')[-1]}  {dice:.3f}",
                     fontsize=6, color=colour,
                     fontfamily="monospace", pad=2)
        ax.axis("off")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved summary → {out_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="v8b",
                        choices=list(RECON_DIRS.keys()),
                        help="Which model's outputs to visualise")
    parser.add_argument("--subject", default=None,
                        help="Single subject ID (e.g. UMD_221129_251)")
    parser.add_argument("--top",     type=int, default=None,
                        help="Only process top-N subjects by Dice")
    parser.add_argument("--summary_only", action="store_true",
                        help="Skip per-subject grids, only make summary figure")
    args = parser.parse_args()

    recon_dir = RECON_DIRS[args.model]
    csv_file  = CSV_FILES[args.model]
    out_dir   = f"output/viz_results_{args.model}"
    os.makedirs(out_dir, exist_ok=True)

    # Load CSV results
    if not Path(csv_file).exists():
        print(f"CSV not found: {csv_file}")
        print("Run the test eval script first.")
        return

    with open(csv_file) as f:
        rows = list(csv.DictReader(f))

    # Filter to primary cohort only
    primary = [r for r in rows if r.get("cohort", "primary") == "primary"]

    if args.subject:
        primary = [r for r in primary if r["subject"] == args.subject]
        if not primary:
            print(f"Subject {args.subject} not found in {csv_file}")
            return

    # Sort by Dice descending
    primary.sort(key=lambda r: float(r["dice"]), reverse=True)

    if args.top:
        primary = primary[:args.top]

    print(f"\nModel : {args.model}")
    print(f"Recon : {recon_dir}")
    print(f"Output: {out_dir}")
    print(f"Subjects to visualise: {len(primary)}\n")

    # ── Per-subject grids ──────────────────────────────────────────────────
    if not args.summary_only:
        for row in tqdm(primary, desc="Generating grids"):
            sid  = row["subject"]
            dice = float(row["dice"])
            rec  = float(row["recall"])
            prec = float(row["precision"])

            pred_path = Path(recon_dir) / f"{sid}_pred.nii.gz"
            gt_path   = Path(recon_dir) / f"{sid}_gt.nii.gz"

            if not pred_path.exists() or not gt_path.exists():
                print(f"  Skipping {sid} — .nii.gz not found")
                continue

            pred_vol = load_vol(str(pred_path))
            gt_vol   = load_vol(str(gt_path))

            out_path = f"{out_dir}/{sid}_grid.png"
            plot_subject(sid, gt_vol, pred_vol, dice, rec, prec, out_path)

        print(f"\n✅ Per-subject grids → {out_dir}/")

    # ── Summary grid ───────────────────────────────────────────────────────
    mean_dice = np.mean([float(r["dice"]) for r in primary])
    summary_title = (
        f"Fibroid 3D Reconstruction — {args.model.upper()} | "
        f"n={len(primary)} | Mean Dice {mean_dice:.3f}"
    )
    summary_path = f"{out_dir}/summary_grid.png"
    plot_summary(
        [{"subject": r["subject"], "dice": float(r["dice"])} for r in primary],
        recon_dir, summary_path, summary_title
    )

    print(f"✅ Summary grid    → {summary_path}")
    print(f"\nOpen with:")
    print(f"  eog {out_dir}/summary_grid.png")
    if not args.summary_only:
        print(f"  eog {out_dir}/UMD_221129_251_grid.png   # best subject")
        print(f"  eog {out_dir}/UMD_221129_072_grid.png   # worst subject")


if __name__ == "__main__":
    main()