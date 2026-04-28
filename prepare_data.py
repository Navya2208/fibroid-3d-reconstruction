# """
# Phase 1 - Step 1: MRI Data Preparation
# Reads UMD-style NIfTI data, extracts 2D slices containing fibroids,
# normalizes them, and saves as PNG for CycleGAN training.

# Expected folder structure:
#     data/mri_dataset/
#         UMD_221129_001/
#             UMD_221129_001_t2.nii.gz
#             UMD_221129_001_seg.nii.gz
#         UMD_221129_002/
#             ...
# """

# import os
# import glob
# import json
# import logging
# import numpy as np
# import nibabel as nib
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm
# from PIL import Image
# from scipy.ndimage import zoom
# import matplotlib.pyplot as plt

# # ─────────────────────────────────────────────
# # CONFIG — edit these paths to match your setup
# # ─────────────────────────────────────────────
# DATA_DIR    = "data/mri_dataset"        # root folder with all UMD_* subfolders
# OUTPUT_DIR  = "output/slices"           # where PNGs get saved
# SLICE_SIZE  = (256, 256)                # resize all slices to this (H, W)
# PLANES      = ["axial", "sagittal", "coronal"]   # which planes to extract
# MIN_FIBROID_PIXELS = 50                 # skip slices with tiny fibroid presence
# FIBROID_LABEL      = None               # set to int (e.g. 2) if you know it; 
#                                         # None = auto-detect (any non-zero = fibroid)
# CONTEXT_SLICES = 1   # also save N neighbouring slices around fibroid slices (0 = off)

# LOG_FILE = "logs/prepare_data.log"
# # ─────────────────────────────────────────────

# os.makedirs(f"{OUTPUT_DIR}/mri",     exist_ok=True)
# os.makedirs(f"{OUTPUT_DIR}/seg",     exist_ok=True)
# os.makedirs(f"{OUTPUT_DIR}/preview", exist_ok=True)
# os.makedirs("logs",                  exist_ok=True)

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.FileHandler(LOG_FILE),
#         logging.StreamHandler()
#     ]
# )
# log = logging.getLogger(__name__)


# # ─────────────────────────────────────────────
# # HELPERS
# # ─────────────────────────────────────────────

# def normalize_mri(volume: np.ndarray) -> np.ndarray:
#     """Clip to 1st–99th percentile, then scale to [0, 255] uint8."""
#     p1, p99 = np.percentile(volume, 1), np.percentile(volume, 99)
#     volume = np.clip(volume, p1, p99)
#     volume = (volume - p1) / (p99 - p1 + 1e-8)
#     return (volume * 255).astype(np.uint8)


# def resize_slice(arr: np.ndarray, target: tuple) -> np.ndarray:
#     """Resize a 2D array to target (H, W) using zoom."""
#     factors = (target[0] / arr.shape[0], target[1] / arr.shape[1])
#     return zoom(arr, factors, order=1)


# def get_slice(volume: np.ndarray, plane: str, idx: int) -> np.ndarray:
#     if plane == "axial":     return volume[:, :, idx]
#     if plane == "sagittal":  return volume[idx, :, :]
#     if plane == "coronal":   return volume[:, idx, :]


# def fibroid_pixel_count(seg_slice: np.ndarray) -> int:
#     if FIBROID_LABEL is not None:
#         return int((seg_slice == FIBROID_LABEL).sum())
#     else:
#         return int((seg_slice > 0).sum())


# def get_plane_size(volume: np.ndarray, plane: str) -> int:
#     if plane == "axial":    return volume.shape[2]
#     if plane == "sagittal": return volume.shape[0]
#     if plane == "coronal":  return volume.shape[1]


# def save_preview(mri_slice, seg_slice, path):
#     """Save a side-by-side MRI + segmentation overlay as PNG."""
#     fig, axes = plt.subplots(1, 2, figsize=(8, 4))
#     axes[0].imshow(mri_slice, cmap="gray"); axes[0].set_title("MRI"); axes[0].axis("off")
#     overlay = np.zeros((*mri_slice.shape, 3), dtype=np.uint8)
#     overlay[..., 0] = mri_slice  # R channel = MRI
#     if FIBROID_LABEL is not None:
#         overlay[..., 1][seg_slice == FIBROID_LABEL] = 200   # green = fibroid
#     else:
#         overlay[..., 1][seg_slice > 0] = 200
#     axes[1].imshow(overlay); axes[1].set_title("Fibroid overlay"); axes[1].axis("off")
#     plt.tight_layout()
#     plt.savefig(path, dpi=80)
#     plt.close()


# # ─────────────────────────────────────────────
# # MAIN PROCESSING
# # ─────────────────────────────────────────────

# def process_subject(subject_dir: Path, stats: list) -> int:
#     subject_id = subject_dir.name

#     # Find files — supports both *_t2.nii.gz and *_t2w.nii.gz naming
#     t2_files  = list(subject_dir.glob("*_t2*.nii.gz"))
#     seg_files = list(subject_dir.glob("*_seg*.nii.gz"))

#     if not t2_files:
#         log.warning(f"[{subject_id}] No T2 NIfTI found — skipping")
#         return 0
#     if not seg_files:
#         log.warning(f"[{subject_id}] No segmentation NIfTI found — skipping")
#         return 0

#     t2_path  = t2_files[0]
#     seg_path = seg_files[0]
#     log.info(f"[{subject_id}] Loading: {t2_path.name} + {seg_path.name}")

#     try:
#         t2_img  = nib.load(str(t2_path))
#         seg_img = nib.load(str(seg_path))
#     except Exception as e:
#         log.error(f"[{subject_id}] Failed to load NIfTI: {e}")
#         return 0

#     t2_vol  = t2_img.get_fdata().astype(np.float32)
#     seg_vol = seg_img.get_fdata().astype(np.int16)

#     # Log unique labels so you can verify FIBROID_LABEL
#     unique_labels = np.unique(seg_vol)
#     log.info(f"[{subject_id}] Volume shape: {t2_vol.shape} | Seg labels: {unique_labels}")

#     t2_norm = normalize_mri(t2_vol)

#     saved_count = 0

#     for plane in PLANES:
#         n_slices = get_plane_size(t2_vol, plane)

#         # Find slices with fibroid
#         fibroid_indices = []
#         for i in range(n_slices):
#             seg_s = get_slice(seg_vol, plane, i)
#             if fibroid_pixel_count(seg_s) >= MIN_FIBROID_PIXELS:
#                 fibroid_indices.append(i)

#         if not fibroid_indices:
#             log.info(f"[{subject_id}][{plane}] No fibroid-containing slices found")
#             continue

#         # Expand with context slices
#         if CONTEXT_SLICES > 0:
#             expanded = set()
#             for idx in fibroid_indices:
#                 for offset in range(-CONTEXT_SLICES, CONTEXT_SLICES + 1):
#                     ni = idx + offset
#                     if 0 <= ni < n_slices:
#                         expanded.add(ni)
#             all_indices = sorted(expanded)
#         else:
#             all_indices = fibroid_indices

#         log.info(f"[{subject_id}][{plane}] {len(fibroid_indices)} fibroid slices → "
#                  f"{len(all_indices)} total (with context)")

#         for i in all_indices:
#             mri_s = get_slice(t2_norm, plane, i)
#             seg_s = get_slice(seg_vol, plane, i)

#             mri_r = resize_slice(mri_s, SLICE_SIZE)
#             seg_r = resize_slice(seg_s.astype(np.float32), SLICE_SIZE).astype(np.int16)

#             is_fibroid_slice = i in fibroid_indices
#             tag = "fibroid" if is_fibroid_slice else "context"
#             fname = f"{subject_id}_{plane}_{i:04d}_{tag}"

#             # Save MRI slice
#             Image.fromarray(mri_r).save(f"{OUTPUT_DIR}/mri/{fname}.png")

#             # Save seg slice (scale to 0–255 for visibility)
#             seg_vis = ((seg_r > 0).astype(np.uint8)) * 255
#             Image.fromarray(seg_vis).save(f"{OUTPUT_DIR}/seg/{fname}.png")

#             # Save one preview per fibroid slice
#             if is_fibroid_slice and saved_count % 5 == 0:
#                 save_preview(mri_r, seg_r, f"{OUTPUT_DIR}/preview/{fname}.png")

#             saved_count += 1

#         stats.append({
#             "subject": subject_id,
#             "plane": plane,
#             "fibroid_slices": len(fibroid_indices),
#             "total_saved": len(all_indices),
#             "volume_shape": str(t2_vol.shape),
#             "seg_labels": str(unique_labels.tolist())
#         })

#     return saved_count


# def main():
#     data_root = Path(DATA_DIR)
#     if not data_root.exists():
#         log.error(f"DATA_DIR not found: {DATA_DIR}")
#         return

#     subject_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
#     log.info(f"Found {len(subject_dirs)} subject folders in {DATA_DIR}")

#     if not subject_dirs:
#         log.error("No subject folders found. Check DATA_DIR path.")
#         return

#     stats = []
#     total_slices = 0

#     for subject_dir in tqdm(subject_dirs, desc="Processing subjects"):
#         n = process_subject(subject_dir, stats)
#         total_slices += n
#         log.info(f"  → Saved {n} slices")

#     # Save summary CSV
#     if stats:
#         df = pd.DataFrame(stats)
#         df.to_csv("logs/slice_summary.csv", index=False)
#         log.info(f"\n{'='*50}")
#         log.info(f"DONE. Total slices saved: {total_slices}")
#         log.info(f"Output folder: {OUTPUT_DIR}/")
#         log.info(f"Summary CSV:   logs/slice_summary.csv")
#         log.info(f"Check previews in: {OUTPUT_DIR}/preview/")
#         log.info(f"\nUnique seg labels across all subjects:")
#         all_labels = df["seg_labels"].unique()
#         for l in all_labels:
#             log.info(f"  {l}")
#         log.info(f"\n>>> IMPORTANT: Check the seg labels above and set")
#         log.info(f"    FIBROID_LABEL in the CONFIG if fibroid = specific int (e.g. 2)")
#     else:
#         log.warning("No slices were saved. Check your DATA_DIR and file naming.")


# if __name__ == "__main__":
#     main()


"""
Phase 1 - Step 1: MRI Data Preparation
Reads UMD-style NIfTI data, extracts 2D slices containing fibroids,
normalizes them, and saves as PNG for CycleGAN training.

Expected folder structure:
    data/mri_dataset/
        UMD_221129_001/
            UMD_221129_001_t2.nii.gz
            UMD_221129_001_seg.nii.gz
        UMD_221129_002/
            ...
"""

import os
import glob
import json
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
# CONFIG — edit these paths to match your setup
# ─────────────────────────────────────────────
DATA_DIR    = "data/mri_dataset"        # root folder with all UMD_* subfolders
OUTPUT_DIR  = "output/slices"           # where PNGs get saved
SLICE_SIZE  = (256, 256)                # resize all slices to this (H, W)
PLANES      = ["axial"]   # which planes to extract
MIN_FIBROID_PIXELS = 20                 # skip slices with tiny fibroid presence
FIBROID_LABEL      = 3               # set to int (e.g. 2) if you know it; 
                                        # None = auto-detect (any non-zero = fibroid)
CONTEXT_SLICES = 1   # also save N neighbouring slices around fibroid slices (0 = off)

LOG_FILE = "logs/prepare_data.log"
# ─────────────────────────────────────────────

os.makedirs(f"{OUTPUT_DIR}/mri",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/seg",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/preview", exist_ok=True)
os.makedirs("logs",                  exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def normalize_mri(volume: np.ndarray) -> np.ndarray:
    """Clip to 1st–99th percentile, then scale to [0, 255] uint8."""
    p1, p99 = np.percentile(volume, 1), np.percentile(volume, 99)
    volume = np.clip(volume, p1, p99)
    volume = (volume - p1) / (p99 - p1 + 1e-8)
    return (volume * 255).astype(np.uint8)

def resample_to_isotropic(t2_vol, seg_vol, original_spacing):
    """Resample volume to isotropic 0.446mm spacing."""
    zoom_factors = (
        original_spacing[0] / original_spacing[0],  # X — no change
        original_spacing[1] / original_spacing[1],  # Y — no change  
        original_spacing[2] / original_spacing[0]   # Z — stretch from 6.6 to 0.446
    )
    log.info(f"Resampling Z by factor {zoom_factors[2]:.1f}x "
             f"({original_spacing[2]:.2f}mm → {original_spacing[0]:.2f}mm)")
    
    t2_resampled  = zoom(t2_vol,  zoom_factors, order=1)  # linear for MRI
    seg_resampled = zoom(seg_vol.astype(np.float32), zoom_factors, order=0)  # nearest for seg
    return t2_resampled, seg_resampled.astype(np.int16)


def resize_slice(arr: np.ndarray, target: tuple) -> np.ndarray:
    """Resize a 2D array to target (H, W) using zoom."""
    factors = (target[0] / arr.shape[0], target[1] / arr.shape[1])
    return zoom(arr, factors, order=1)


def get_slice(volume: np.ndarray, plane: str, idx: int) -> np.ndarray:
    if plane == "axial":     return volume[:, :, idx]
    if plane == "sagittal":  return volume[idx, :, :]
    if plane == "coronal":   return volume[:, idx, :]


def fibroid_pixel_count(seg_slice: np.ndarray) -> int:
    if FIBROID_LABEL is not None:
        return int((seg_slice == FIBROID_LABEL).sum())
    else:
        return int((seg_slice > 0).sum())


def get_plane_size(volume: np.ndarray, plane: str) -> int:
    if plane == "axial":    return volume.shape[2]
    if plane == "sagittal": return volume.shape[0]
    if plane == "coronal":  return volume.shape[1]


def save_preview(mri_slice, seg_slice, path):
    """Save a side-by-side MRI + segmentation overlay as PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(mri_slice, cmap="gray"); axes[0].set_title("MRI"); axes[0].axis("off")
    overlay = np.zeros((*mri_slice.shape, 3), dtype=np.uint8)
    overlay[..., 0] = mri_slice  # R channel = MRI
    if FIBROID_LABEL is not None:
        overlay[..., 1][seg_slice == FIBROID_LABEL] = 200   # green = fibroid
    else:
        overlay[..., 1][seg_slice > 0] = 200
    axes[1].imshow(overlay); axes[1].set_title("Fibroid overlay"); axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


# ─────────────────────────────────────────────
# MAIN PROCESSING
# ─────────────────────────────────────────────

def process_subject(subject_dir: Path, stats: list) -> int:
    subject_id = subject_dir.name

    # Find files — supports both *_t2.nii.gz and *_t2w.nii.gz naming
    t2_files  = list(subject_dir.glob("*_t2*.nii.gz"))
    seg_files = list(subject_dir.glob("*_seg*.nii.gz"))

    if not t2_files:
        log.warning(f"[{subject_id}] No T2 NIfTI found — skipping")
        return 0
    if not seg_files:
        log.warning(f"[{subject_id}] No segmentation NIfTI found — skipping")
        return 0

    t2_path  = t2_files[0]
    seg_path = seg_files[0]
    log.info(f"[{subject_id}] Loading: {t2_path.name} + {seg_path.name}")

    try:
        t2_img  = nib.load(str(t2_path))
        seg_img = nib.load(str(seg_path))
    except Exception as e:
        log.error(f"[{subject_id}] Failed to load NIfTI: {e}")
        return 0

    t2_vol  = t2_img.get_fdata().astype(np.float32)
    seg_vol = seg_img.get_fdata().astype(np.int16)

    # ADD THESE 3 LINES
    spacing = t2_img.header.get_zooms()
    t2_vol, seg_vol = resample_to_isotropic(t2_vol, seg_vol, spacing)
    log.info(f"[{subject_id}] After resampling: {t2_vol.shape}")

    # Log unique labels so you can verify FIBROID_LABEL
    unique_labels = np.unique(seg_vol)
    log.info(f"[{subject_id}] Volume shape: {t2_vol.shape} | Seg labels: {unique_labels}")

    t2_norm = normalize_mri(t2_vol)

    saved_count = 0

    for plane in PLANES:
        n_slices = get_plane_size(t2_vol, plane)

        # Find slices with fibroid
        fibroid_indices = []
        for i in range(n_slices):
            seg_s = get_slice(seg_vol, plane, i)
            if fibroid_pixel_count(seg_s) >= MIN_FIBROID_PIXELS:
                fibroid_indices.append(i)

        if not fibroid_indices:
            log.info(f"[{subject_id}][{plane}] No fibroid-containing slices found")
            continue

        # Expand with context slices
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

        log.info(f"[{subject_id}][{plane}] {len(fibroid_indices)} fibroid slices → "
                 f"{len(all_indices)} total (with context)")

        for i in all_indices:
            mri_s = get_slice(t2_norm, plane, i)
            seg_s = get_slice(seg_vol, plane, i)

            mri_r = resize_slice(mri_s, SLICE_SIZE)
            seg_r = resize_slice(seg_s.astype(np.float32), SLICE_SIZE).astype(np.int16)

            is_fibroid_slice = i in fibroid_indices
            tag = "fibroid" if is_fibroid_slice else "context"
            fname = f"{subject_id}_{plane}_{i:04d}_{tag}"

            # Save MRI slice
            Image.fromarray(mri_r).save(f"{OUTPUT_DIR}/mri/{fname}.png")

            # Save seg slice (scale to 0–255 for visibility)
            seg_vis = ((seg_r > 0).astype(np.uint8)) * 255
            Image.fromarray(seg_vis).save(f"{OUTPUT_DIR}/seg/{fname}.png")

            # Save one preview per fibroid slice
            if is_fibroid_slice and saved_count % 5 == 0:
                save_preview(mri_r, seg_r, f"{OUTPUT_DIR}/preview/{fname}.png")

            saved_count += 1

        stats.append({
            "subject": subject_id,
            "plane": plane,
            "fibroid_slices": len(fibroid_indices),
            "total_saved": len(all_indices),
            "volume_shape": str(t2_vol.shape),
            "seg_labels": str(unique_labels.tolist())
        })

    return saved_count


def main():
    data_root = Path(DATA_DIR)
    if not data_root.exists():
        log.error(f"DATA_DIR not found: {DATA_DIR}")
        return

    subject_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    log.info(f"Found {len(subject_dirs)} subject folders in {DATA_DIR}")

    if not subject_dirs:
        log.error("No subject folders found. Check DATA_DIR path.")
        return

    stats = []
    total_slices = 0

    for subject_dir in tqdm(subject_dirs, desc="Processing subjects"):
        n = process_subject(subject_dir, stats)
        total_slices += n
        log.info(f"  → Saved {n} slices")

    # Save summary CSV
    if stats:
        df = pd.DataFrame(stats)
        df.to_csv("logs/slice_summary.csv", index=False)
        log.info(f"\n{'='*50}")
        log.info(f"DONE. Total slices saved: {total_slices}")
        log.info(f"Output folder: {OUTPUT_DIR}/")
        log.info(f"Summary CSV:   logs/slice_summary.csv")
        log.info(f"Check previews in: {OUTPUT_DIR}/preview/")
        log.info(f"\nUnique seg labels across all subjects:")
        all_labels = df["seg_labels"].unique()
        for l in all_labels:
            log.info(f"  {l}")
        log.info(f"\n>>> IMPORTANT: Check the seg labels above and set")
        log.info(f"    FIBROID_LABEL in the CONFIG if fibroid = specific int (e.g. 2)")
    else:
        log.warning("No slices were saved. Check your DATA_DIR and file naming.")


if __name__ == "__main__":
    main()
