"""
prepare_data_v2.py  —  Add sagittal + coronal slice extraction

This is a targeted patch to your existing prepare_data.py.
It reuses all your existing logic (normalize_mri, resample_to_isotropic,
resize_slice, etc.) and adds only what's needed:

  1. Runs sagittal + coronal planes (axial already done)
  2. Fixes the filename to include total_slices so depth_pos can be computed
     correctly in the dataset. Your axial files are named:
         UMD_221129_001_axial_0042_fibroid.png
     New sagittal/coronal files will be named:
         UMD_221129_001_sagittal_0042_296_fibroid.png
                                       ^^^
                                       total slices in this plane — needed
                                       for depth = idx / (total - 1)

  3. Skips subjects already processed (safe to resume if interrupted)

After this completes, translate the new slices:
    python3 train_GAN.py translate
(translates everything in output/slices/mri/ including new planes)
"""

import os
import logging
import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from scipy.ndimage import zoom
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIG — must match your existing prepare_data.py exactly
# ─────────────────────────────────────────────
DATA_DIR           = "data/mri_dataset"
OUTPUT_DIR         = "output/slices"
SLICE_SIZE         = (256, 256)
FIBROID_LABEL      = 3
MIN_FIBROID_PIXELS = 20
CONTEXT_SLICES     = 1       # same as your original

# Only the two new planes — axial already done
PLANES = ["sagittal", "coronal"]

LOG_FILE    = "logs/prepare_data_v2.log"
SUMMARY_CSV = "logs/slice_summary_v2.csv"

os.makedirs(f"{OUTPUT_DIR}/mri",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/seg",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/preview", exist_ok=True)
os.makedirs("logs",                  exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# HELPERS  (copied verbatim from your prepare_data.py)
# ─────────────────────────────────────────────

def normalize_mri(volume: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(volume, 1), np.percentile(volume, 99)
    volume  = np.clip(volume, p1, p99)
    volume  = (volume - p1) / (p99 - p1 + 1e-8)
    return (volume * 255).astype(np.uint8)


def resample_to_isotropic(t2_vol, seg_vol, original_spacing):
    zoom_factors = (
        original_spacing[0] / original_spacing[0],
        original_spacing[1] / original_spacing[1],
        original_spacing[2] / original_spacing[0]
    )
    log.info(f"  Resampling Z by {zoom_factors[2]:.1f}x "
             f"({original_spacing[2]:.2f}mm → {original_spacing[0]:.2f}mm)")
    t2_resampled  = zoom(t2_vol,  zoom_factors, order=1)
    seg_resampled = zoom(seg_vol.astype(np.float32), zoom_factors, order=0)
    return t2_resampled, seg_resampled.astype(np.int16)


def resize_slice(arr: np.ndarray, target: tuple) -> np.ndarray:
    factors = (target[0] / arr.shape[0], target[1] / arr.shape[1])
    return zoom(arr, factors, order=1)


def get_slice(volume: np.ndarray, plane: str, idx: int) -> np.ndarray:
    if plane == "axial":    return volume[:, :, idx]
    if plane == "sagittal": return volume[idx, :, :]
    if plane == "coronal":  return volume[:, idx, :]


def get_plane_size(volume: np.ndarray, plane: str) -> int:
    if plane == "axial":    return volume.shape[2]
    if plane == "sagittal": return volume.shape[0]
    if plane == "coronal":  return volume.shape[1]


def fibroid_pixel_count(seg_slice: np.ndarray) -> int:
    return int((seg_slice == FIBROID_LABEL).sum())


def save_preview(mri_slice, seg_slice, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(mri_slice, cmap="gray")
    axes[0].set_title("MRI"); axes[0].axis("off")
    overlay = np.zeros((*mri_slice.shape, 3), dtype=np.uint8)
    overlay[..., 0] = mri_slice
    overlay[..., 1][seg_slice == FIBROID_LABEL] = 200
    axes[1].imshow(overlay)
    axes[1].set_title("Fibroid overlay"); axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


# ─────────────────────────────────────────────
# PROCESS ONE SUBJECT
# ─────────────────────────────────────────────

def process_subject(subject_dir: Path, stats: list) -> int:
    subject_id = subject_dir.name

    # Skip if all planes already extracted for this subject
    already_done = all(
        len(list(Path(f"{OUTPUT_DIR}/mri").glob(f"{subject_id}_{plane}_*.png"))) > 0
        for plane in PLANES
    )
    if already_done:
        log.info(f"[{subject_id}] Already done — skipping")
        return 0

    t2_files  = list(subject_dir.glob("*_t2*.nii.gz"))
    seg_files = list(subject_dir.glob("*_seg*.nii.gz"))
    if not t2_files or not seg_files:
        log.warning(f"[{subject_id}] Missing NIfTI files — skipping")
        return 0

    try:
        t2_img  = nib.load(str(t2_files[0]))
        seg_img = nib.load(str(seg_files[0]))
    except Exception as e:
        log.error(f"[{subject_id}] Load failed: {e}")
        return 0

    t2_vol  = t2_img.get_fdata().astype(np.float32)
    seg_vol = seg_img.get_fdata().astype(np.int16)
    spacing = t2_img.header.get_zooms()

    t2_vol, seg_vol = resample_to_isotropic(t2_vol, seg_vol, spacing)
    log.info(f"[{subject_id}] Shape after resample: {t2_vol.shape}")

    unique_labels = np.unique(seg_vol)
    t2_norm       = normalize_mri(t2_vol)
    saved_count   = 0

    for plane in PLANES:
        # Per-plane skip check
        existing = list(Path(f"{OUTPUT_DIR}/mri").glob(f"{subject_id}_{plane}_*.png"))
        if existing:
            log.info(f"[{subject_id}][{plane}] {len(existing)} files exist — skipping")
            saved_count += len(existing)
            continue

        n_slices = get_plane_size(t2_vol, plane)

        fibroid_indices = [
            i for i in range(n_slices)
            if fibroid_pixel_count(get_slice(seg_vol, plane, i)) >= MIN_FIBROID_PIXELS
        ]

        if not fibroid_indices:
            log.info(f"[{subject_id}][{plane}] No fibroid slices found")
            continue

        if CONTEXT_SLICES > 0:
            expanded = set()
            for idx in fibroid_indices:
                for offset in range(-CONTEXT_SLICES, CONTEXT_SLICES + 1):
                    ni = idx + offset
                    if 0 <= ni < n_slices:
                        expanded.add(ni)
            all_indices = sorted(expanded)
        else:
            all_indices = fibroid_indices

        log.info(f"[{subject_id}][{plane}] {len(fibroid_indices)} fibroid → "
                 f"{len(all_indices)} total (n_slices={n_slices})")

        for i in all_indices:
            mri_s = get_slice(t2_norm, plane, i)
            seg_s = get_slice(seg_vol, plane, i)

            mri_r = resize_slice(mri_s, SLICE_SIZE)
            seg_r = resize_slice(seg_s.astype(np.float32), SLICE_SIZE).astype(np.int16)

            is_fibroid = i in fibroid_indices
            tag        = "fibroid" if is_fibroid else "context"

            # [KEY CHANGE vs original prepare_data.py]
            # Filename now includes n_slices as a separate numeric field:
            #   {subject_id}_{plane}_{idx:04d}_{n_slices}_{tag}.png
            #
            # Why: the dataset needs to compute depth_pos = idx / (n_slices - 1)
            # to tell the model WHERE in the volume this slice comes from.
            # Without n_slices in the filename there's no way to recover it.
            #
            # The regex in recon3d_v4.py matches this:
            #   r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_(\d+)_"
            #   group 1 = subject_id
            #   group 2 = plane
            #   group 3 = idx
            #   group 4 = n_slices  ← new field
            fname = f"{subject_id}_{plane}_{i:04d}_{n_slices}_{tag}"

            Image.fromarray(mri_r).save(f"{OUTPUT_DIR}/mri/{fname}.png")

            seg_vis = ((seg_r > 0).astype(np.uint8)) * 255
            Image.fromarray(seg_vis).save(f"{OUTPUT_DIR}/seg/{fname}.png")

            if is_fibroid and saved_count % 10 == 0:
                save_preview(mri_r, seg_r, f"{OUTPUT_DIR}/preview/{fname}.png")

            saved_count += 1

        stats.append({
            "subject":        subject_id,
            "plane":          plane,
            "fibroid_slices": len(fibroid_indices),
            "total_saved":    len(all_indices),
            "n_slices_plane": n_slices,
            "vol_shape":      str(t2_vol.shape),
            "seg_labels":     str(unique_labels.tolist())
        })

    return saved_count


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    data_root    = Path(DATA_DIR)
    subject_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    log.info(f"Found {len(subject_dirs)} subjects | Extracting planes: {PLANES}")

    stats        = []
    total_slices = 0

    for subject_dir in tqdm(subject_dirs, desc="Subjects"):
        n = process_subject(subject_dir, stats)
        total_slices += n

    if stats:
        df = pd.DataFrame(stats)
        df.to_csv(SUMMARY_CSV, index=False)
        log.info("=" * 50)
        log.info(f"Done. New slices saved: {total_slices}")
        log.info(f"Summary: {SUMMARY_CSV}")
    else:
        log.info("No new slices — all subjects already processed.")

    log.info("")
    log.info("Next step — translate new slices to fake-US:")
    log.info("  python3 train_GAN.py translate")

if __name__ == "__main__":
    main()