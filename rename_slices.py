"""
rename_slices.py  —  Insert n_slices into sagittal/coronal filenames

Problem
───────
Existing sagittal/coronal files are named:
    UMD_221129_001_sagittal_0322_context.png
    UMD_221129_001_sagittal_0323_fibroid.png

The dataset needs:
    UMD_221129_001_sagittal_0322_672_context.png
    UMD_221129_001_sagittal_0323_672_fibroid.png
                                 ^^^
                                 total slices in this plane —
                                 needed for depth_pos = idx / (total - 1)

What this script does
─────────────────────
1. Scans all three directories for sagittal + coronal files
2. Groups files by subject + plane
3. Computes n_slices = max(idx) + 1 per group from the existing filenames
4. Renames every file in the group to insert n_slices
5. Does a dry run first — prints all renames before touching anything
6. Skips files that are already in the correct format (safe to re-run)
7. Skips axial files entirely — those don't need n_slices

Directories affected
────────────────────
    output/slices/mri/              MRI slice PNGs
    output/slices/seg/              Segmentation mask PNGs
    output/translated_us_slices/    Fake-US PNGs (CycleGAN output)

Run
───
    # Dry run first — see what would be renamed, nothing changed
    python3 rename_slices.py --dry-run

    # Apply renames
    python3 rename_slices.py
"""

import re
import sys
import logging
from pathlib import Path
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DIRECTORIES = [
    "output/slices/mri",
    "output/slices/seg",
    "output/translated_us_slices",
]

LOG_FILE = "logs/rename_slices.log"

# Regex for OLD format (no n_slices):
#   UMD_221129_001_sagittal_0322_context.png
#   UMD_221129_001_coronal_0045_fibroid.png
# Captures: (subject_id) (plane) (idx) (tag)
OLD_PATTERN = re.compile(
    r"^(UMD_\d+_\d+)_(sagittal|coronal)_(\d+)_(fibroid|context)(\.png)$"
)

# Regex for NEW format (already has n_slices) — skip these:
#   UMD_221129_001_sagittal_0322_672_context.png
NEW_PATTERN = re.compile(
    r"^(UMD_\d+_\d+)_(sagittal|coronal)_(\d+)_(\d+)_(fibroid|context)(\.png)$"
)

import os
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# STEP 1 — Build rename map for one directory
# ─────────────────────────────────────────────

def build_rename_map(directory: Path) -> dict:
    """
    Returns {old_path: new_path} for all files needing renaming in directory.

    Strategy:
      - Group files by (subject_id, plane)
      - Find max idx in each group → n_slices = max_idx + 1
      - Build new filename with n_slices inserted before the tag
    """
    if not directory.exists():
        log.warning(f"Directory not found, skipping: {directory}")
        return {}

    # Group files by subject+plane key
    # groups[(subject_id, plane)] = list of (idx, path)
    groups  = defaultdict(list)
    already_correct = 0
    unmatched = 0

    for f in sorted(directory.glob("*.png")):
        name = f.name

        # Skip files already in new format
        if NEW_PATTERN.match(name):
            already_correct += 1
            continue

        m = OLD_PATTERN.match(name)
        if not m:
            # Axial files or other formats — skip silently
            unmatched += 1
            continue

        subject_id, plane, idx_str, tag, ext = m.groups()
        groups[(subject_id, plane)].append((int(idx_str), f, tag, ext))

    if already_correct:
        log.info(f"  {directory.name}: {already_correct} files already in new format")
    if unmatched:
        log.info(f"  {directory.name}: {unmatched} files skipped (axial or other format)")

    # Build rename map
    rename_map = {}
    for (subject_id, plane), items in groups.items():
        # n_slices = max idx + 1
        # This recovers the original total from the highest-indexed slice
        max_idx  = max(idx for idx, _, _, _ in items)
        n_slices = max_idx + 1

        for idx, path, tag, ext in items:
            new_name = f"{subject_id}_{plane}_{idx:04d}_{n_slices}_{tag}{ext}"
            new_path = path.parent / new_name
            if path != new_path:
                rename_map[path] = new_path

    return rename_map


# ─────────────────────────────────────────────
# STEP 2 — Apply or preview renames
# ─────────────────────────────────────────────

def apply_renames(rename_map: dict, dry_run: bool, dir_label: str):
    if not rename_map:
        log.info(f"  {dir_label}: nothing to rename")
        return

    log.info(f"  {dir_label}: {len(rename_map)} files to rename")

    # Show a sample of what will happen
    sample = list(rename_map.items())[:3]
    for old, new in sample:
        log.info(f"    {old.name}")
        log.info(f"    → {new.name}")

    if len(rename_map) > 3:
        log.info(f"    ... and {len(rename_map) - 3} more")

    if dry_run:
        log.info(f"  [DRY RUN] No files changed.")
        return

    # Sanity check — make sure no new path already exists (would overwrite)
    conflicts = [new for new in rename_map.values() if new.exists()]
    if conflicts:
        log.error(f"  {len(conflicts)} target paths already exist — aborting to avoid overwrite")
        log.error(f"  First conflict: {conflicts[0]}")
        log.error(f"  Re-run with --dry-run to inspect, or delete conflicting files first.")
        return

    renamed = 0
    errors  = 0
    for old_path, new_path in rename_map.items():
        try:
            old_path.rename(new_path)
            renamed += 1
        except Exception as e:
            log.error(f"  Failed to rename {old_path.name}: {e}")
            errors += 1

    log.info(f"  {dir_label}: {renamed} renamed, {errors} errors")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    dry_run = "--dry-run" in sys.argv

    if dry_run:
        log.info("=" * 55)
        log.info("DRY RUN — no files will be changed")
        log.info("Run without --dry-run to apply renames")
        log.info("=" * 55)
    else:
        log.info("=" * 55)
        log.info("APPLYING renames across all directories")
        log.info("=" * 55)

    total_to_rename = 0

    for dir_str in DIRECTORIES:
        directory  = Path(dir_str)
        log.info(f"\nScanning: {directory}")
        rename_map = build_rename_map(directory)
        total_to_rename += len(rename_map)
        apply_renames(rename_map, dry_run, directory.name)

    log.info("")
    if dry_run:
        log.info(f"Dry run complete. {total_to_rename} files would be renamed.")
        log.info("Run without --dry-run to apply.")
    else:
        log.info(f"Done. {total_to_rename} files processed.")
        log.info("")
        log.info("Next: start v4 training:")
        log.info("  python3 recon3d_v4.py")


if __name__ == "__main__":
    main()