import json, torch
from pathlib import Path
from collections import defaultdict

with open("data/subject_split.json") as f:
    split = json.load(f)

test_ids = set(split["test"])
print(f"Test subjects: {len(test_ids)}")

# Check how big each cache file is
total = 0
for sid in sorted(test_ids):
    pt = Path(f"cache/volumes_context_v6/{sid}.pt")
    if pt.exists():
        mb = pt.stat().st_size / 1e6
        total += mb
        
print(f"Total cache size for test subjects: {total:.1f} MB")

# Check how many PNG slices exist for test subjects
import re
from pathlib import Path
slices = list(Path("output/translated_us_slices").glob("*.png"))
test_slices = [p for p in slices if any(sid in p.name for sid in test_ids)]
print(f"Total test slice PNGs: {len(test_slices)}")