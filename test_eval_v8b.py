"""
test_eval_v8b.py — Evaluation script for recon3d_v8b checkpoint.

Changes from test_eval_v3.py
─────────────────────────────
1. FibroidReconContext updated to v8b architecture
   - n_slices=4 (3 US slices + 1 U-Net prob map)
   - prob_branch added (dedicated spatial branch)

2. infer_subject updated to load U-Net prob map as channel 4
   - Loads from cache/unet_probmaps/{stem}.npy
   - Falls back to zeros if not found

3. CKPT_PATH → checkpoints/recon3d_v8b/best_model.pth
4. OUTPUT_DIR / LOG_FILE / CSV_OUT → v8b paths

Everything else (postprocessing, TTA, metrics, CSV, NIfTI output)
is identical to test_eval_v3.py.
"""

import os, re, json, logging, csv
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter, label
from PIL import Image
import nibabel as nib
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FAKE_US_DIR      = "output/translated_us_slices"
CACHE_DIR        = "cache/volumes_context_v6"
PROBMAP_DIR      = "cache/unet_probmaps"          # [v8b]
SPLIT_FILE       = "data/subject_split.json"
CKPT_PATH        = "checkpoints/recon3d_v8b/best_model.pth"
OUTPUT_DIR       = "output/test_reconstructions_v8b"
LOG_FILE         = "logs/test_eval_v8b.log"
CSV_OUT          = "logs/test_eval_v8b_results.csv"

SLICE_SIZE       = 256
VOL_SIZE         = 128
VAL_THRESHOLD    = 0.30
SLICE_SPACING    = 0.15
MAX_SLICES       = 50
BATCH_SIZE       = 4
GAUSSIAN_SIGMA   = 1.0
USE_CONNECTED_COMP = True
USE_TTA          = True

MIN_FIBROID_FILL = 0.01

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# MODEL  — v8b architecture
# ─────────────────────────────────────────────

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
    def __init__(self, n_slices=4, vol_size=128):   # [v8b] n_slices=4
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

        # [v8b] Dedicated spatial prob map branch
        self.prob_branch = nn.Sequential(
            nn.Conv2d(1, 16,  3, stride=2, padding=1),   # 256→128
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),   # 128→64
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),   # 64→32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 32→16
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(2),                      # →(128,2,2)
            nn.Flatten(),                                 # →512
            nn.Linear(512, 128 * 2 * 2 * 2),
            nn.LeakyReLU(0.2))

        self.d1 = ConvBn3D(128, 64); self.d2 = ConvBn3D(64, 32)
        self.d3 = ConvBn3D(32, 16);  self.d4 = ConvBn3D(16, 8)
        self.d5 = ConvBn3D(8, 8);    self.d6 = ConvBn3D(8, 8)
        self.up  = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.out = nn.Conv3d(8, 1, 1)
        nn.init.constant_(self.out.bias, -2.5)

    def forward(self, x, depth_pos):
        # x: (B, 4, 256, 256)
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        e4 = self.e4(e3); e5 = self.e5(e4)
        feat      = torch.cat([self.gap(e5).view(x.shape[0], -1), depth_pos], dim=1)
        seed_main = self.fc(feat)
        seed_prob = self.prob_branch(x[:, 3:4, :, :])     # channel 3 only
        seed      = (seed_main + seed_prob).view(-1, 128, 2, 2, 2)
        d = self.d1(self.up(seed)); d = self.d2(self.up(d))
        d = self.d3(self.up(d));    d = self.d4(self.up(d))
        d = self.d5(self.up(d));    d = self.d6(self.up(d))
        return self.out(d)


# ─────────────────────────────────────────────
# HELPERS  (unchanged from test_eval_v3.py)
# ─────────────────────────────────────────────

def compute_metrics(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    fp = (pred & ~gt).sum()
    fn = (~pred & gt).sum()
    return {
        "dice":      float((2*tp) / (2*tp + fp + fn + 1e-6)),
        "iou":       float(tp / (tp + fp + fn + 1e-6)),
        "precision": float(tp / (tp + fp + 1e-6)),
        "recall":    float(tp / (tp + fn + 1e-6)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
    }

def print_summary(label, results):
    if not results:
        log.info(f"{label}: no results"); return
    dices = [r["dice"]      for r in results]
    ious  = [r["iou"]       for r in results]
    precs = [r["precision"] for r in results]
    recs  = [r["recall"]    for r in results]
    log.info(f"\n{'='*70}")
    log.info(f"  {label}  (n={len(results)})")
    log.info(f"{'='*70}")
    log.info(f"  Mean   Dice: {np.mean(dices):.4f} ± {np.std(dices):.4f}")
    log.info(f"  Median Dice: {np.median(dices):.4f}")
    log.info(f"  Mean   IoU:  {np.mean(ious):.4f}")
    log.info(f"  Mean   Prec: {np.mean(precs):.4f}")
    log.info(f"  Mean   Rec:  {np.mean(recs):.4f}")
    log.info(f"  Best  : {max(dices):.4f} — {results[np.argmax(dices)]['subject']}")
    log.info(f"  Worst : {min(dices):.4f} — {results[np.argmin(dices)]['subject']}")
    log.info(f"{'='*70}")
    return dices

def keep_largest_component(vol):
    labeled, n = label(vol)
    if n == 0: return vol
    sizes    = np.bincount(labeled.flat)
    sizes[0] = 0
    return (labeled == sizes.argmax()).astype(np.float32)

def postprocess(prob_vol):
    smoothed = gaussian_filter(prob_vol, sigma=GAUSSIAN_SIGMA)
    binary   = (smoothed > VAL_THRESHOLD).astype(np.float32)
    if USE_CONNECTED_COMP:
        binary = keep_largest_component(binary)
    return binary

def save_nifti(vol, path):
    nib.save(nib.Nifti1Image(vol.astype(np.float32), np.eye(4)), path)

def save_overlay_png(pred, gt, path):
    mid = pred.shape[2] // 2
    p, g = pred[:, :, mid], gt[:, :, mid]
    h, w = p.shape
    canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
    canvas[:, :w, 1] = (g * 255).astype(np.uint8)
    canvas[:, w:, 0] = (p * 255).astype(np.uint8)
    canvas[:, w:, 1] = np.clip((g * 80).astype(np.uint8), 0, 80)
    Image.fromarray(canvas).save(path)

def load_slice(path):
    return np.array(
        Image.open(path).convert("L").resize((SLICE_SIZE, SLICE_SIZE))) / 255.0

def get_subject_samples(sid):
    items = []
    for p in sorted(Path(FAKE_US_DIR).glob(f"{sid}*.png")):
        m = re.search(
            r"(UMD_\d+_\d+)_(axial)_(\d+)_(\d+)_(fibroid|context)", p.name)
        if m: items.append((int(m.group(3)), int(m.group(4)), p)); continue
        m = re.search(
            r"(UMD_\d+_\d+)_(axial)_(\d+)_(fibroid|context)", p.name)
        if m: items.append((int(m.group(3)), None, p))
    return sorted(items, key=lambda x: x[0])

def infer_subject(model, items):
    """Run inference with 4-channel input (3 US slices + U-Net prob map)."""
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
        total       = total_from_fname if total_from_fname is not None else n
        depth       = idx / max(total - 1, 1)
        nbrs        = [items[max(0, min(n-1, ci+off))][2]
                       for off in [-spacing_idx, 0, spacing_idx]]

        # US slices — normalised to [-1, 1]
        slices_np   = np.stack([load_slice(p) for p in nbrs]) * 2 - 1  # (3,256,256)

        # [v8b] U-Net prob map for centre slice — kept in [0, 1]
        centre_stem  = nbrs[1].stem
        probmap_path = Path(PROBMAP_DIR) / f"{centre_stem}.npy"
        if probmap_path.exists():
            probmap = np.load(probmap_path).astype(np.float32)          # (256,256)
        else:
            probmap = np.zeros((SLICE_SIZE, SLICE_SIZE), dtype=np.float32)
        probmap = probmap[np.newaxis, :]                                 # (1,256,256)

        # Concatenate → (4, 256, 256)
        combined = np.concatenate([slices_np, probmap], axis=0)

        bs.append(combined)
        bd.append([depth])

        if USE_TTA:
            # Flip US slices horizontally; also flip prob map
            combined_flip = np.concatenate(
                [np.flip(slices_np, axis=2).copy(),
                 np.flip(probmap,   axis=2).copy()], axis=0)
            bs.append(combined_flip)
            bd.append([depth])

        if len(bs) >= BATCH_SIZE:
            probs = flush(bs, bd)
            for i, p in enumerate(probs):
                if USE_TTA and i % 2 == 1:
                    p = np.flip(p, axis=3).copy()
                prob_sum += p[0]; count += 1
            bs, bd = [], []

    if bs:
        probs = flush(bs, bd)
        for i, p in enumerate(probs):
            if USE_TTA and i % 2 == 1:
                p = np.flip(p, axis=3).copy()
            prob_sum += p[0]; count += 1

    return prob_sum / max(count, 1)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def evaluate():
    with open(SPLIT_FILE) as f:
        test_ids = json.load(f)["test"]
    log.info(f"Test subjects: {len(test_ids)}")
    log.info(f"Exclusion threshold: fill < {MIN_FIBROID_FILL*100:.1f}%")

    model = FibroidReconContext().to(DEVICE)
    ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log.info(f"Loaded v8b — epoch {ckpt['epoch']}, val Dice {ckpt['dice']:.4f}")

    all_results      = []
    primary_results  = []
    excluded_results = []

    log.info("\n" + "=" * 70)
    log.info(f"{'Subject':<25} {'Dice':>6} {'IoU':>6} {'Prec':>6} "
             f"{'Rec':>6} {'Fill%':>7} {'Flag':>10}")
    log.info("=" * 70)

    for sid in tqdm(test_ids, desc="Subjects"):
        pt = Path(CACHE_DIR) / f"{sid}.pt"
        if not pt.exists(): continue
        cache = torch.load(pt, map_location="cpu")
        if not cache.get("has_fibroid"): continue

        fill   = cache.get("fibroid_fill", 0.07)
        gt_vol = cache["volume"].squeeze(0).numpy()
        items  = get_subject_samples(sid)
        if not items: continue

        prob_vol = infer_subject(model, items)
        pred_vol = postprocess(prob_vol)

        m = compute_metrics(pred_vol, gt_vol)
        m["subject"] = sid
        m["fill"]    = float(fill)

        excluded = fill < MIN_FIBROID_FILL
        flag     = "EXCLUDED" if excluded else ""

        log.info(f"{sid:<25} {m['dice']:>6.4f} {m['iou']:>6.4f} "
                 f"{m['precision']:>6.4f} {m['recall']:>6.4f} "
                 f"{fill*100:>6.2f}% {flag:>10}")

        all_results.append(m)
        if excluded:
            excluded_results.append(m)
        else:
            primary_results.append(m)

        save_nifti(pred_vol, f"{OUTPUT_DIR}/{sid}_pred.nii.gz")
        save_nifti(gt_vol,   f"{OUTPUT_DIR}/{sid}_gt.nii.gz")
        save_overlay_png(pred_vol, gt_vol, f"{OUTPUT_DIR}/{sid}_overlay.png")
        del cache, prob_vol, pred_vol, gt_vol

    # ── Results ────────────────────────────────────────────────────────────
    print_summary("FULL COHORT (all subjects)", all_results)
    print_summary(f"PRIMARY COHORT (fill >= {MIN_FIBROID_FILL*100:.0f}%)", primary_results)

    if excluded_results:
        log.info(f"\n── Excluded subjects (fill < {MIN_FIBROID_FILL*100:.1f}%) ──")
        for r in excluded_results:
            log.info(f"  {r['subject']}  fill={r['fill']*100:.2f}%  "
                     f"Dice={r['dice']:.4f}")

    # ── CSV ────────────────────────────────────────────────────────────────
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["subject","dice","iou","precision",
                           "recall","fill","tp","fp","fn","cohort"])
        w.writeheader()
        for r in all_results:
            row = dict(r)
            row["cohort"] = "excluded" if r["fill"] < MIN_FIBROID_FILL else "primary"
            w.writerow(row)

    log.info(f"\nCSV       → {CSV_OUT}")
    log.info(f"NIfTI/PNG → {OUTPUT_DIR}/")

if __name__ == "__main__":
    evaluate()