# quick_check_probmaps.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROBMAP_DIR = Path("cache/unet_probmaps/")
maps = sorted(PROBMAP_DIR.glob("*.npy"))

print(f"Total prob maps: {len(maps)}")  # should be 123281

# Check a few random ones
import random
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for ax, p in zip(axes.flat, random.sample(maps, 10)):
    arr = np.load(p)
    ax.imshow(arr, cmap="hot", vmin=0, vmax=1)
    ax.set_title(f"max={arr.max():.2f}\nmean={arr.mean():.3f}", fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig("probmap_sanity_check.png", dpi=150)
print("Saved probmap_sanity_check.png")