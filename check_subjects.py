import torch
import numpy as np
from pathlib import Path

subjects  = ["UMD_221129_240", "UMD_221129_227", "UMD_221129_210"]
CACHE_DIR = "cache/volumes_context_v6"
MRI_DIR   = "data/mri_dataset"

for sid in subjects:
    print(f"\n{'='*50}")
    print(f"Subject: {sid}")
    pt = Path(CACHE_DIR) / f"{sid}.pt"
    if pt.exists():
        c   = torch.load(pt, map_location="cpu")
        vol = c["volume"].squeeze(0).numpy()
        print(f"  has_fibroid:  {c.get('has_fibroid')}")
        print(f"  fibroid_fill: {c.get('fibroid_fill')}")
        print(f"  pad_used:     {c.get('pad_used')}")
        print(f"  vol_shape:    {c.get('vol_shape')}")
        print(f"  voxels:       {int(vol.sum())}")
        print(f"  vol min/max:  {vol.min():.3f} / {vol.max():.3f}")
    else:
        print("  NO CACHE FILE")
    slices = list(Path("output/translated_us_slices").glob(f"{sid}*.png"))
    print(f"  US slices:    {len(slices)}")
    seg = list((Path(MRI_DIR) / sid).glob("*_seg*.nii.gz")) if (Path(MRI_DIR) / sid).exists() else []
    print(f"  seg files:    {[f.name for f in seg]}")