"""
thresh_search.py — Find optimal threshold on val set using v6 checkpoint.
Run from project root: python3 thresh_search.py
"""

import json, re, logging
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

FAKE_US_DIR   = "output/translated_us_slices"
CACHE_DIR     = "cache/volumes_context_v6"
SPLIT_FILE    = "data/subject_split.json"
CKPT_PATH     = "checkpoints/recon3d_v6/best_model.pth"
SLICE_SIZE    = 256
VOL_SIZE      = 128
SLICE_SPACING = 0.15
MAX_SLICES    = 50
BATCH_SIZE    = 4
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

# ── MODEL ──────────────────────────────────────────────────────────────────

class ConvBn2D(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(oc), nn.LeakyReLU(0.2, inplace=True))
    def forward(self, x): return self.b(x)

class ContextEncoderBlock(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.local_path   = ConvBn2D(ic, oc, stride=stride)
        self.context_path = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(oc), nn.LeakyReLU(0.2, inplace=True))
        self.fuse = nn.Conv2d(oc * 2, oc, 1)
    def forward(self, x):
        return self.fuse(torch.cat([self.local_path(x), self.context_path(x)], dim=1))

class ConvBn3D(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv3d(ic, oc, 3, padding=1, bias=False),
            nn.BatchNorm3d(oc), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(oc, oc, 3, padding=1, bias=False),
            nn.BatchNorm3d(oc), nn.LeakyReLU(0.2, inplace=True))
    def forward(self, x): return self.b(x)

class FibroidReconContext(nn.Module):
    def __init__(self, n_slices=3, vol_size=128):
        super().__init__()
        self.e1 = nn.Sequential(ContextEncoderBlock(n_slices, 16), ConvBn2D(16, 16))
        self.e2 = nn.Sequential(ContextEncoderBlock(16, 32, 2),    ConvBn2D(32, 32))
        self.e3 = nn.Sequential(ContextEncoderBlock(32, 64, 2),    ConvBn2D(64, 64))
        self.e4 = nn.Sequential(ConvBn2D(64, 128, 2),  ConvBn2D(128, 128))
        self.e5 = nn.Sequential(ConvBn2D(128, 128, 2), ConvBn2D(128, 128))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Sequential(
            nn.Flatten(),
            nn.Linear(129, 512), nn.LeakyReLU(0.2),
            nn.Dropout(0.4),
            nn.Linear(512, 128 * 2 * 2 * 2), nn.LeakyReLU(0.2))
        self.d1 = ConvBn3D(128, 64); self.d2 = ConvBn3D(64, 32)
        self.d3 = ConvBn3D(32, 16);  self.d4 = ConvBn3D(16, 8)
        self.d5 = ConvBn3D(8, 8);    self.d6 = ConvBn3D(8, 8)
        self.up  = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.out = nn.Conv3d(8, 1, 1)
        nn.init.constant_(self.out.bias, -2.5)

    def forward(self, x, depth_pos):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        e4 = self.e4(e3); e5 = self.e5(e4)
        feat = torch.cat([self.gap(e5).view(x.shape[0], -1), depth_pos], dim=1)
        seed = self.fc(feat).view(-1, 128, 2, 2, 2)
        d = self.d1(self.up(seed)); d = self.d2(self.up(d))
        d = self.d3(self.up(d));    d = self.d4(self.up(d))
        d = self.d5(self.up(d));    d = self.d6(self.up(d))
        return self.out(d)

# ── HELPERS ────────────────────────────────────────────────────────────────

def load_slice(path):
    return np.array(Image.open(path).convert("L").resize((SLICE_SIZE, SLICE_SIZE))) / 255.0

def get_subject_samples(fake_us_dir, sid):
    items = []
    for p in sorted(Path(fake_us_dir).glob(f"{sid}*.png")):
        m = re.search(r"(UMD_\d+_\d+)_(axial)_(\d+)_(\d+)_(fibroid|context)", p.name)
        if m:
            items.append((int(m.group(3)), int(m.group(4)), p)); continue
        m = re.search(r"(UMD_\d+_\d+)_(axial)_(\d+)_(fibroid|context)", p.name)
        if m:
            items.append((int(m.group(3)), None, p))
    return sorted(items, key=lambda x: x[0])

def infer_subject(model, items):
    n           = len(items)
    chosen      = (list(range(n)) if n <= MAX_SLICES
                   else [int(round(i*(n-1)/(MAX_SLICES-1))) for i in range(MAX_SLICES)])
    spacing_idx = max(1, int(n * SLICE_SPACING))
    prob_sum    = np.zeros((VOL_SIZE, VOL_SIZE, VOL_SIZE), dtype=np.float32)
    count       = 0
    bs, bd      = [], []

    def flush(bs, bd):
        s_t = torch.FloatTensor(np.stack(bs)).to(DEVICE)
        d_t = torch.FloatTensor(bd).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(model(s_t, d_t).float()).cpu().numpy()

    for ci in chosen:
        idx, total_from_fname, path = items[ci]
        total = total_from_fname if total_from_fname is not None else n
        depth = idx / max(total - 1, 1)
        nbrs  = [items[max(0, min(n-1, ci+off))][2] for off in [-spacing_idx, 0, spacing_idx]]
        bs.append(np.stack([load_slice(p) for p in nbrs]) * 2 - 1)
        bd.append([depth])
        if len(bs) == BATCH_SIZE:
            for p in flush(bs, bd): prob_sum += p[0]; count += 1
            bs, bd = [], []
    if bs:
        for p in flush(bs, bd): prob_sum += p[0]; count += 1

    return prob_sum / max(count, 1)

def dice_score(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    return float((2*tp) / (2*tp + (~gt & pred).sum() + (~pred & gt).sum() + 1e-6))

# ── MAIN ───────────────────────────────────────────────────────────────────

def main():
    with open(SPLIT_FILE) as f:
        val_ids = json.load(f)["val"]
    log.info(f"Val subjects: {len(val_ids)}")

    model = FibroidReconContext().to(DEVICE)
    ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log.info(f"Loaded v6 checkpoint — epoch {ckpt['epoch']}, val Dice {ckpt['dice']:.4f}")

    # Collect prob volumes for all val subjects
    prob_vols, gt_vols = [], []
    for sid in tqdm(val_ids, desc="Val inference"):
        pt = Path(CACHE_DIR) / f"{sid}.pt"
        if not pt.exists(): continue
        cache = torch.load(pt, map_location="cpu")
        if not cache.get("has_fibroid"): continue
        items = get_subject_samples(FAKE_US_DIR, sid)
        if not items: continue
        prob_vols.append(infer_subject(model, items))
        gt_vols.append(cache["volume"].squeeze(0).numpy())
        del cache

    log.info(f"\nSearching thresholds on {len(prob_vols)} val subjects...\n")

    # Search thresholds
    thresholds = np.arange(0.05, 0.55, 0.05)
    print(f"{'Threshold':>12} {'Mean Dice':>12} {'Median Dice':>13}")
    print("=" * 40)

    best_thresh = 0.3
    best_mean   = 0.0

    for t in thresholds:
        dices = [dice_score((pv > t).astype(np.float32), gv)
                 for pv, gv in zip(prob_vols, gt_vols)]
        mean_d   = np.mean(dices)
        median_d = np.median(dices)
        marker   = " ← best" if mean_d > best_mean else ""
        print(f"{t:>12.2f} {mean_d:>12.4f} {median_d:>13.4f}{marker}")
        if mean_d > best_mean:
            best_mean   = mean_d
            best_thresh = t

    print(f"\n★ Best threshold: {best_thresh:.2f} (mean Dice {best_mean:.4f})")
    print(f"  Use this in test_eval_v2.py → VAL_THRESHOLD = {best_thresh:.2f}")

if __name__ == "__main__":
    main()