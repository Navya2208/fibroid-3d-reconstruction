"""
find_small_fibroids.py
Reads fibroid fill % from cache and prints a distribution.
Run from your project root.
"""

import json
import torch
import numpy as np
from pathlib import Path

CACHE_DIR  = "cache/volumes_context_v6"
SPLIT_FILE = "data/subject_split.json"

with open(SPLIT_FILE) as f:
    split = json.load(f)

train_ids = split["train"]
print(f"Training subjects: {len(train_ids)}\n")

fills  = []
sizes  = []
report = []

for sid in sorted(train_ids):
    pt = Path(CACHE_DIR) / f"{sid}.pt"
    if not pt.exists():
        continue
    cache = torch.load(pt, map_location="cpu")
    if not cache.get("has_fibroid"):
        continue

    fill    = cache.get("fibroid_fill", None)
    pad     = cache.get("pad_used", None)
    vol     = cache["volume"].squeeze(0).numpy()
    n_voxels = int(vol.sum())

    if fill is not None:
        fills.append(fill)
        sizes.append(n_voxels)
        report.append((sid, fill, n_voxels, pad))

# Sort by fill ascending
report.sort(key=lambda x: x[1])

print(f"{'Subject':<25} {'Fill%':>7} {'Voxels':>8} {'Pad':>5}")
print("=" * 50)
for sid, fill, vox, pad in report:
    flag = " ← SMALL" if fill < 0.05 else ""
    print(f"{sid:<25} {fill*100:>6.2f}% {vox:>8} {str(pad):>5}{flag}")

fills  = np.array(fills)
print("\n" + "=" * 50)
print(f"Total subjects with fibroid: {len(fills)}")
print(f"Fill % — mean: {fills.mean()*100:.2f}%  "
      f"median: {np.median(fills)*100:.2f}%  "
      f"min: {fills.min()*100:.2f}%  "
      f"max: {fills.max()*100:.2f}%")
print(f"\nSubjects with fill < 5%:  {(fills < 0.05).sum()}")
print(f"Subjects with fill < 10%: {(fills < 0.10).sum()}")
print(f"Subjects with fill < 20%: {(fills < 0.20).sum()}")
print(f"Subjects with fill >= 20%: {(fills >= 0.20).sum()}")