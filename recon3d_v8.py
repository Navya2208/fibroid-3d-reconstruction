"""
recon3d_v8b.py  —  3D fibroid reconstruction, spatial prob map branch

Changes from v8
───────────────
1. Dedicated spatial prob map branch
                            v8 fed the prob map as channel 4 into the shared
                            encoder, which then collapsed everything via
                            AdaptiveAvgPool2d (GAP). The spatial "fibroid is HERE"
                            signal was destroyed before the FC bottleneck.

                            v8b adds a separate convolutional branch that takes
                            ONLY the prob map (channel 3), encodes it spatially
                            through 4 strided conv layers → 2×2 spatial grid,
                            and projects it to a (128, 2, 2, 2) seed vector.
                            This seed is ADDED to the main FC seed before the
                            3D decoder, preserving spatial location all the way
                            into the volume reconstruction.

                            Why addition not concatenation:
                            Both branches produce the same shape (128*2*2*2).
                            Addition acts as a spatial prior correction — the
                            prob branch nudges the FC seed toward the fibroid
                            location without doubling decoder complexity.

2. Main encoder still takes 4 channels
                            Channels 0-2 = US slices [-1,1]
                            Channel 3   = U-Net prob map [0,1]
                            The shared encoder still sees the prob map in context
                            with the US slices. The dedicated branch additionally
                            processes it in isolation with full spatial resolution.

3. All v8 / v6 fixes retained
                            Adaptive crop padding, per-sample Dice, spaced slice
                            sampling, fixed val seed, ReduceLROnPlateau,
                            VAL_THRESHOLD=0.3, focal weight clamp, FOCAL_ALPHA=0.95,
                            flip+brightness augmentation, AMP, warm-start bias,
                            two-pattern regex, prob map fallback to zeros.

4. New ckpt/log paths       checkpoints/recon3d_v8b, logs/recon3d_v8b.log
                            cache/volumes_context_v6 reused (no rebuild).
"""

import os
import re
import json
import logging
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torch.cuda.amp import GradScaler, autocast
from scipy.ndimage import zoom
from PIL import Image
import nibabel as nib
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FAKE_US_DIR   = "output/translated_us_slices"
MRI_DATA_DIR  = "data/mri_dataset"
CACHE_DIR     = "cache/volumes_context_v6"   # reuse v6 cache — no rebuild needed
PROBMAP_DIR   = "cache/unet_probmaps"        # pre-computed U-Net prob maps
SPLIT_FILE    = "data/subject_split.json"

CKPT_DIR      = "checkpoints/recon3d_v8b"
OUTPUT_DIR    = "output/reconstructions_v8b"
LOG_FILE      = "logs/recon3d_v8b.log"

SLICE_SIZE    = 256
VOL_SIZE      = 128
N_SLICES      = 4        # 3 US slices + 1 U-Net prob map
BATCH_SIZE    = 8
NUM_EPOCHS    = 100
LR            = 8e-5
FIBROID_LABEL = 3

# Adaptive padding parameters (unchanged from v6)
PAD_FRACTION  = 0.5
MIN_PAD       = 8
MAX_PAD       = 32

# Loss weights
LAMBDA_BCE    = 1.0
LAMBDA_DICE   = 3.0
LAMBDA_FOCAL  = 1.0
FOCAL_GAMMA   = 2.0
FOCAL_ALPHA   = 0.95

SLICE_SPACING       = 0.15
VAL_THRESHOLD       = 0.3
SAMPLES_PER_EPOCH   = 5000
USE_AMP             = True
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"

for d in [CKPT_DIR, OUTPUT_DIR, CACHE_DIR, "logs", "data"]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# PRE-CACHING ENGINE  (unchanged from v6)
# ─────────────────────────────────────────────

def compute_adaptive_padding(coords: np.ndarray) -> int:
    bbox_size  = coords.max(axis=0) - coords.min(axis=0)
    median_dim = float(np.median(bbox_size))
    pad        = int(median_dim * PAD_FRACTION)
    pad        = max(MIN_PAD, min(MAX_PAD, pad))
    return pad


def precache_context_volumes(mri_data_dir, cache_dir, vol_size, fibroid_label):
    cache_path   = Path(cache_dir)
    subject_dirs = sorted([d for d in Path(mri_data_dir).iterdir() if d.is_dir()])
    log.info(f"Building adaptive-padding cache in {cache_dir}...")
    log.info(f"Pad = clamp({PAD_FRACTION} × fibroid_bbox, {MIN_PAD}, {MAX_PAD})")

    count      = 0
    pad_values = []

    for subject_dir in tqdm(subject_dirs, desc="Caching"):
        subj_id  = subject_dir.name
        out_path = cache_path / f"{subj_id}.pt"
        if out_path.exists():
            count += 1
            continue

        seg_files = list(subject_dir.glob("*_seg*.nii.gz"))
        t2_files  = list(subject_dir.glob("*_t2*.nii.gz"))
        if not seg_files or not t2_files:
            continue

        try:
            seg_img = nib.load(str(seg_files[0]))
            t2_img  = nib.load(str(t2_files[0]))
            seg_vol = seg_img.get_fdata().astype(np.float32)
            spacing = t2_img.header.get_zooms()

            zf      = (1.0, 1.0, float(spacing[2]) / float(spacing[0]))
            seg_vol = zoom(seg_vol, zf, order=0)
            mask    = (seg_vol == fibroid_label).astype(np.float32)

            coords = np.argwhere(mask > 0)
            if len(coords) == 0:
                torch.save({"has_fibroid": False}, str(out_path))
                continue

            pad   = compute_adaptive_padding(coords)
            min_c = np.maximum(coords.min(axis=0) - pad, 0)
            max_c = np.minimum(coords.max(axis=0) + pad, np.array(mask.shape))

            cropped = mask[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]
            factors = tuple(vol_size / s for s in cropped.shape)
            resized = zoom(cropped, factors, order=0).astype(np.float32)

            fibroid_fill = resized.sum() / resized.size
            pad_values.append(pad)

            torch.save({
                "volume":       torch.FloatTensor(resized).unsqueeze(0),
                "has_fibroid":  True,
                "bbox":         [min_c.tolist(), max_c.tolist()],
                "vol_shape":    list(mask.shape),
                "pad_used":     pad,
                "fibroid_fill": float(fibroid_fill)
            }, str(out_path))
            count += 1

        except Exception as e:
            log.warning(f"Failed {subj_id}: {e}")

    if pad_values:
        log.info(
            f"Cache ready: {count} subjects | "
            f"Pad used — mean: {np.mean(pad_values):.1f}, "
            f"min: {min(pad_values)}, max: {max(pad_values)}"
        )
    else:
        log.info(f"Cache ready: {count} subjects (all from existing cache).")


# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────

class ConvBn2D(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(oc), nn.LeakyReLU(0.2, inplace=True)
        )
    def forward(self, x): return self.b(x)

class ContextEncoderBlock(nn.Module):
    def __init__(self, ic, oc, stride=1):
        super().__init__()
        self.local_path   = ConvBn2D(ic, oc, stride=stride)
        self.context_path = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(oc), nn.LeakyReLU(0.2, inplace=True)
        )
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
            nn.BatchNorm3d(oc), nn.LeakyReLU(0.2, inplace=True)
        )
    def forward(self, x): return self.b(x)

class FibroidReconContext(nn.Module):
    def __init__(self, n_slices=4, vol_size=128):
        super().__init__()

        # ── Shared 2D encoder (takes all 4 channels) ──────────────────────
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
            nn.Linear(512, 128 * 2 * 2 * 2), nn.LeakyReLU(0.2),
        )

        # ── [v8b] Spatial prob map branch ─────────────────────────────────
        # Processes prob map (channel 3) in isolation with full spatial res.
        # 4 strided convs: 256→128→64→32→16, then AdaptiveAvgPool2d(2) → 2×2
        # Projects to same shape as FC output so they can be added directly.
        #
        # Spatial layout is preserved: a fibroid blob in the bottom-left of
        # the prob map produces a different 2×2 activation than top-right,
        # giving the 3D decoder a spatial prior that GAP would destroy.
        self.prob_branch = nn.Sequential(
            nn.Conv2d(1, 16,  3, stride=2, padding=1),   # 256→128
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),   # 128→64
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),   # 64→32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 32→16
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(2),                      # →(128, 2, 2)
            nn.Flatten(),                                 # →512
            nn.Linear(512, 128 * 2 * 2 * 2),
            nn.LeakyReLU(0.2),
        )

        # ── 3D decoder (unchanged from v6) ────────────────────────────────
        self.d1 = ConvBn3D(128, 64); self.d2 = ConvBn3D(64, 32)
        self.d3 = ConvBn3D(32, 16);  self.d4 = ConvBn3D(16, 8)
        self.d5 = ConvBn3D(8, 8);    self.d6 = ConvBn3D(8, 8)
        self.up  = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.out = nn.Conv3d(8, 1, 1)

        nn.init.constant_(self.out.bias, -2.5)  # warm-start: sigmoid(-2.5)≈0.08

    def forward(self, x, depth_pos):
        # x: (B, 4, 256, 256)
        # ── Shared encoder path ───────────────────────────────────────────
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        e4 = self.e4(e3); e5 = self.e5(e4)
        feat      = torch.cat([self.gap(e5).view(x.shape[0], -1), depth_pos], dim=1)
        seed_main = self.fc(feat)                            # (B, 128*2*2*2)

        # ── [v8b] Spatial prob map path ───────────────────────────────────
        prob_map  = x[:, 3:4, :, :]                         # (B, 1, 256, 256)
        seed_prob = self.prob_branch(prob_map)               # (B, 128*2*2*2)

        # Add spatial prior to main seed, then reshape to 3D
        seed = (seed_main + seed_prob).view(-1, 128, 2, 2, 2)

        # ── 3D decoder ────────────────────────────────────────────────────
        d = self.d1(self.up(seed)); d = self.d2(self.up(d))
        d = self.d3(self.up(d));    d = self.d4(self.up(d))
        d = self.d5(self.up(d));    d = self.d6(self.up(d))
        return self.out(d)


# ─────────────────────────────────────────────
# LOSS  (unchanged from v6)
# ─────────────────────────────────────────────

def combined_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)

    sig   = torch.sigmoid(logits)
    B     = sig.shape[0]
    sig_f = sig.view(B, -1)
    tgt_f = target.view(B, -1)
    inter    = (sig_f * tgt_f).sum(dim=1)
    dice_per = 1 - (2 * inter + 1e-6) / (sig_f.sum(dim=1) + tgt_f.sum(dim=1) + 1e-6)
    dice     = dice_per.mean()

    p_t          = sig * target + (1 - sig) * (1 - target)
    alpha_t      = FOCAL_ALPHA * target + (1 - FOCAL_ALPHA) * (1 - target)
    focal_weight = torch.clamp((1 - p_t) ** FOCAL_GAMMA, min=0.2)
    focal        = (alpha_t * focal_weight * bce).mean()

    return LAMBDA_BCE * bce + LAMBDA_DICE * dice + LAMBDA_FOCAL * focal


# ─────────────────────────────────────────────
# DATASET  (unchanged from v8)
# ─────────────────────────────────────────────

class FibroidContextDataset(Dataset):
    def __init__(self, fake_us_dir, cache_dir, subject_ids, augment=False):
        self.augment     = augment
        self.probmap_dir = Path(PROBMAP_DIR)
        self.samples     = []

        all_paths = sorted(Path(fake_us_dir).glob("*.png"))
        groups    = defaultdict(list)

        for p in all_paths:
            m = re.search(
                r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_(\d+)_(fibroid|context)",
                p.name
            )
            if m:
                sid = m.group(1)
                if sid in subject_ids:
                    groups[f"{sid}_{m.group(2)}"].append(
                        (int(m.group(3)), int(m.group(4)), p, sid)
                    )
                continue

            m = re.search(
                r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_(fibroid|context)",
                p.name
            )
            if m:
                sid = m.group(1)
                if sid in subject_ids:
                    groups[f"{sid}_{m.group(2)}"].append(
                        (int(m.group(3)), None, p, sid)
                    )

        self.cache = {
            s: torch.load(Path(cache_dir) / f"{s}.pt", map_location="cpu")
            for s in subject_ids
            if (Path(cache_dir) / f"{s}.pt").exists()
        }

        fills = [
            d["fibroid_fill"] for d in self.cache.values()
            if d.get("has_fibroid") and "fibroid_fill" in d
        ]
        if fills:
            log.info(
                f"Fibroid fill in 128³ — mean: {np.mean(fills):.3f} "
                f"({np.mean(fills)*100:.1f}%), "
                f"min: {min(fills):.3f}, max: {max(fills):.3f}"
            )

        probmap_hits  = 0
        probmap_total = 0

        for key in groups:
            items = sorted(groups[key], key=lambda x: x[0])
            n     = len(items)

            for i, (idx, n_slices_from_fname, path, subj_id) in enumerate(items):
                if subj_id not in self.cache:
                    continue
                if not self.cache[subj_id].get("has_fibroid"):
                    continue

                total = n_slices_from_fname if n_slices_from_fname is not None else n
                depth = idx / max(total - 1, 1)

                spacing_idx = max(1, int(n * SLICE_SPACING))
                offsets     = [-spacing_idx, 0, spacing_idx]
                nbrs        = [
                    items[max(0, min(n - 1, i + off))][2]
                    for off in offsets
                ]
                self.samples.append((nbrs, subj_id, depth))

                if probmap_total < 500:
                    probmap_total += 1
                    if (self.probmap_dir / f"{path.stem}.npy").exists():
                        probmap_hits += 1

        if probmap_total > 0:
            log.info(
                f"[v8b] Prob map coverage: "
                f"{probmap_hits}/{probmap_total} "
                f"({probmap_hits/probmap_total*100:.1f}%) — "
                f"{'✅ good' if probmap_hits/probmap_total > 0.9 else '⚠️  low, check PROBMAP_DIR'}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        paths, subj_id, dpos = self.samples[idx]
        vol = self.cache[subj_id]["volume"]

        slices = [
            np.array(Image.open(p).convert("L").resize((SLICE_SIZE, SLICE_SIZE))) / 255.0
            for p in paths
        ]

        if self.augment and random.random() > 0.5:
            slices = [np.fliplr(s).copy() for s in slices]
            vol    = torch.flip(vol, dims=[3]).clone()

        if self.augment:
            brightness = random.uniform(0.85, 1.15)
            slices     = [np.clip(s * brightness, 0, 1) for s in slices]

        # Load U-Net prob map for centre slice — kept in [0,1], not normalised
        centre_stem  = paths[1].stem
        probmap_path = self.probmap_dir / f"{centre_stem}.npy"
        if probmap_path.exists():
            probmap = np.load(probmap_path).astype(np.float32)
        else:
            probmap = np.zeros((SLICE_SIZE, SLICE_SIZE), dtype=np.float32)

        us_tensor   = torch.FloatTensor(np.stack(slices)) * 2 - 1   # (3, 256, 256)
        prob_tensor = torch.FloatTensor(probmap).unsqueeze(0)        # (1, 256, 256)
        combined    = torch.cat([us_tensor, prob_tensor], dim=0)     # (4, 256, 256)

        return {
            "slice":     combined,
            "volume":    vol,
            "depth_pos": torch.FloatTensor([dpos])
        }


# ─────────────────────────────────────────────
# VALIDATION  (unchanged from v6)
# ─────────────────────────────────────────────

def validate(model, val_loader):
    model.eval()
    torch.manual_seed(42)
    np.random.seed(42)

    dices         = []
    empty_preds   = 0
    total_batches = 0
    mean_probs    = []

    with torch.no_grad():
        for b in val_loader:
            s, v, dp = (
                b["slice"].to(DEVICE),
                b["volume"].to(DEVICE),
                b["depth_pos"].to(DEVICE)
            )
            logits = model(s, dp).float()
            probs  = torch.sigmoid(logits)
            pred   = (probs > VAL_THRESHOLD).float()

            total_batches += 1
            if pred.sum().item() == 0:
                empty_preds += 1

            mean_probs.append(probs.mean().item())
            inter = (pred * v).sum()
            d     = (2 * inter / (pred.sum() + v.sum() + 1e-6)).item()
            dices.append(d)

    avg_dice   = float(np.mean(dices))
    avg_prob   = float(np.mean(mean_probs))
    empty_frac = empty_preds / max(total_batches, 1)

    log.info(
        f"  Val diag | mean_prob: {avg_prob:.4f} | "
        f"empty_batches: {empty_preds}/{total_batches} ({empty_frac:.1%})"
    )
    return avg_dice


# ─────────────────────────────────────────────
# TRAINING  (unchanged from v6)
# ─────────────────────────────────────────────

def train():
    if not Path(SPLIT_FILE).exists():
        log.error("Subject split file missing.")
        return

    with open(SPLIT_FILE) as f:
        split = json.load(f)

    precache_context_volumes(MRI_DATA_DIR, CACHE_DIR, VOL_SIZE, FIBROID_LABEL)

    train_ds = FibroidContextDataset(
        FAKE_US_DIR, CACHE_DIR, set(split["train"]), augment=True
    )
    val_ds = FibroidContextDataset(
        FAKE_US_DIR, CACHE_DIR, set(split["val"]), augment=False
    )

    if len(train_ds) == 0:
        log.error("Dataset empty. Check paths and cache.")
        return

    log.info(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        sampler=RandomSampler(train_ds, True, SAMPLES_PER_EPOCH),
        num_workers=4, pin_memory=True
    )

    def seed_worker(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)

    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker
    )

    model     = FibroidReconContext().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5,
        patience=10, min_lr=1e-6, verbose=True
    )

    scaler    = GradScaler(enabled=USE_AMP)
    best_dice = 0.0

    log.info(
        f"[v8b] Model: 4-channel input + dedicated spatial prob map branch"
    )
    log.info(
        f"[v8b] Prob maps: {PROBMAP_DIR}"
    )

    for epoch in range(NUM_EPOCHS):

        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for batch in pbar:
            slices  = batch["slice"].to(DEVICE)
            volumes = batch["volume"].to(DEVICE)
            dpos    = batch["depth_pos"].to(DEVICE)

            optimizer.zero_grad()
            with autocast(enabled=USE_AMP):
                logits = model(slices, dpos)
                loss   = combined_loss(logits, volumes)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(train_loader)
        avg_dice   = validate(model, val_loader)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_dice)

        log.info(
            f"Ep {epoch + 1} | Dice: {avg_dice:.4f} | "
            f"Loss: {avg_loss:.4f} | LR: {current_lr:.2e}"
        )

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "dice": avg_dice},
                f"{CKPT_DIR}/best_model.pth"
            )
            log.info(f"  ★ New Best! Dice={best_dice:.4f}")
        else:
            log.info(f"  No improvement (best so far: {best_dice:.4f})")

    log.info(f"Training complete. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    train()