
import json, re, logging, csv
import numpy as np
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn as nn
from PIL import Image
import nibabel as nib
from tqdm import tqdm

# paste your full model class here and run one subject at a time
with open("data/subject_split.json") as f:
    test_ids = list(json.load(f)["test"])

print(f"Test subjects: {len(test_ids)}")
print(f"First 3: {test_ids[:3]}")

# Count slices per subject
slices = list(Path("output/translated_us_slices").glob("*.png"))
per_subject = defaultdict(int)
for p in slices:
    m = re.search(r"(UMD_\d+_\d+)", p.name)
    if m and m.group(1) in set(test_ids):
        per_subject[m.group(1)] += 1

for sid in sorted(per_subject)[:10]:
    print(f"  {sid}: {per_subject[sid]} slices")
