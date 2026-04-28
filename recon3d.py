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
CACHE_DIR     = "cache/volumes_context_v3"   # [v3] new cache dir — padding changed
SPLIT_FILE    = "data/subject_split.json"

CKPT_DIR      = "checkpoints/recon3d_context_v3"
OUTPUT_DIR    = "output/reconstructions_context_v3"
LOG_FILE      = "logs/recon3d_context_v3.log"

SLICE_SIZE    = 256
VOL_SIZE      = 128
N_SLICES      = 3
BATCH_SIZE    = 8
NUM_EPOCHS    = 100
LR            = 8e-5
FIBROID_LABEL = 3

# [v3] Increased from 40 → 64.
# This is the architecturally correct way to give the model surrounding
# anatomy context — more padding = encoder must look further out to find
# the fibroid. Previously we tried to achieve this via FOCAL_ALPHA, which
# was the wrong tool. Fibroid occupancy in target drops from ~40% to ~25%,
# which is a more realistic training signal.
CROP_PADDING  = 64

# Loss weights
LAMBDA_BCE    = 1.0
LAMBDA_DICE   = 2.0
LAMBDA_FOCAL  = 1.0
FOCAL_GAMMA   = 2.0

# [v3] Restored to 0.95 (was 0.85 in v2).
# The v2 logs showed mean_prob drifting from 0.18 → 0.06 across epochs 13-27.
# The model was under-confident, not over-confident on background. FOCAL_ALPHA=0.85
# was suppressing the fibroid gradient (the (1-p_t)^2 term ate the 85% fibroid
# weight as p_t stayed low). 0.95 restores the 19x fibroid penalty that produced
# best Dice=0.51 in the original runs. Context learning comes from CROP_PADDING
# and the dilated ContextEncoderBlock — not from the loss weighting.
FOCAL_ALPHA   = 0.95

# Early stopping
EARLY_STOP_PATIENCE = 12

# Val threshold — kept at 0.3 from v2 (correct, model is under-confident)
VAL_THRESHOLD = 0.3

SAMPLES_PER_EPOCH = 5000
USE_AMP       = True
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

for d in [CKPT_DIR, OUTPUT_DIR, CACHE_DIR, "logs", "data"]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# PRE-CACHING ENGINE
# ─────────────────────────────────────────────

def precache_context_volumes(mri_data_dir, cache_dir, vol_size, fibroid_label, crop_padding):
    cache_path   = Path(cache_dir)
    subject_dirs = sorted([d for d in Path(mri_data_dir).iterdir() if d.is_dir()])

    log.info(f"Checking context-aware cache (Padding={crop_padding}) in {cache_dir}...")

    count = 0
    for subject_dir in tqdm(subject_dirs, desc="Caching Volumes"):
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

            min_c   = np.maximum(coords.min(axis=0) - crop_padding, 0)
            max_c   = np.minimum(coords.max(axis=0) + crop_padding, np.array(mask.shape))
            cropped = mask[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]
            factors = tuple(vol_size / s for s in cropped.shape)
            resized = zoom(cropped, factors, order=0).astype(np.float32)

            torch.save({
                "volume":     torch.FloatTensor(resized).unsqueeze(0),
                "has_fibroid": True,
                "bbox":       [min_c.tolist(), max_c.tolist()],
                "vol_shape":  list(mask.shape)
            }, str(out_path))
            count += 1
        except Exception as e:
            log.warning(f"Failed {subj_id}: {e}")

    log.info(f"Cache ready: {count} subjects available.")

# ─────────────────────────────────────────────
# MODEL ARCHITECTURE  (unchanged)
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
        self.local_path = ConvBn2D(ic, oc, stride=stride)
        self.context_path = nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(oc),
            nn.LeakyReLU(0.2, inplace=True)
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
            nn.Linear(129, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.4),
            nn.Linear(512, 128 * 2 * 2 * 2),
            nn.LeakyReLU(0.2),
        )

        self.d1 = ConvBn3D(128, 64); self.d2 = ConvBn3D(64, 32)
        self.d3 = ConvBn3D(32, 16);  self.d4 = ConvBn3D(16, 8)
        self.d5 = ConvBn3D(8, 8);    self.d6 = ConvBn3D(8, 8)

        self.up  = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.out = nn.Conv3d(8, 1, 1)

    def forward(self, x, depth_pos):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        e4 = self.e4(e3); e5 = self.e5(e4)
        feat = torch.cat([self.gap(e5).view(x.shape[0], -1), depth_pos], dim=1)
        seed = self.fc(feat).view(-1, 128, 2, 2, 2)
        d = self.d1(self.up(seed)); d = self.d2(self.up(d))
        d = self.d3(self.up(d));    d = self.d4(self.up(d))
        d = self.d5(self.up(d));    d = self.d6(self.up(d))
        return self.out(d)

# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────

def combined_loss(logits, target):
    bce   = F.binary_cross_entropy_with_logits(logits, target)
    sig   = torch.sigmoid(logits)
    inter = (sig * target).sum()
    dice  = 1 - (2 * inter + 1e-6) / (sig.sum() + target.sum() + 1e-6)

    p_t     = sig * target + (1 - sig) * (1 - target)
    alpha_t = FOCAL_ALPHA * target + (1 - FOCAL_ALPHA) * (1 - target)

    # [v3] Clamp focal modulation floor to 0.2.
    #
    # Without the clamp: as mean_prob drifts low (we saw 0.06 by ep 27),
    # (1-p_t)^2 becomes large for background (easy, p≈0.94 → weight=0.003)
    # but the fibroid gradient p_t is also low (p≈0.10 → weight=0.81).
    # The focal term then amplifies the fibroid BCE, but since BCE itself
    # is large for wrong predictions, the combined signal overshoots and
    # pushes the model toward predicting everything as background to minimise
    # the focal penalty on background voxels.
    #
    # The clamp(min=0.2) ensures the focal modulation never drops so low
    # that background voxels get essentially zero gradient — keeping a
    # floor of signal from both classes at all times.
    focal_weight = torch.clamp((1 - p_t) ** FOCAL_GAMMA, min=0.2)
    focal        = (alpha_t * focal_weight * bce).mean()

    return LAMBDA_BCE * bce + LAMBDA_DICE * dice + LAMBDA_FOCAL * focal

# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class FibroidContextDataset(Dataset):
    def __init__(self, fake_us_dir, cache_dir, subject_ids, n_slices=3, augment=False):
        self.augment = augment
        self.samples = []
        all_paths    = sorted(Path(fake_us_dir).glob("*.png"))  # sorted = deterministic
        groups       = defaultdict(list)

        for p in all_paths:
            m = re.search(r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_", p.name)
            if m and m.group(1) in subject_ids:
                groups[f"{m.group(1)}_{m.group(2)}"].append(
                    (int(m.group(3)), p, m.group(1))
                )

        self.cache = {
            s: torch.load(Path(cache_dir) / f"{s}.pt", map_location="cpu")
            for s in subject_ids
            if (Path(cache_dir) / f"{s}.pt").exists()
        }

        for key in groups:
            items = sorted(groups[key], key=lambda x: x[0])
            for i, (idx, path, subj_id) in enumerate(items):
                if subj_id in self.cache and self.cache[subj_id].get("has_fibroid"):
                    depth = idx / max(len(items) - 1, 1)
                    nbrs  = [
                        items[max(0, min(len(items) - 1, i + off))][1]
                        for off in range(-(n_slices // 2), (n_slices // 2) + 1)
                    ]
                    self.samples.append((nbrs, subj_id, depth))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        paths, subj_id, dpos = self.samples[idx]
        vol = self.cache[subj_id]["volume"]  # (1, D, H, W)

        slices = [
            np.array(Image.open(p).convert("L").resize((SLICE_SIZE, SLICE_SIZE))) / 255.0
            for p in paths
        ]

        # Augmentation (training only) — flip applied consistently to both
        # slices and volume so spatial correspondence is preserved
        if self.augment and random.random() > 0.5:
            slices = [np.fliplr(s).copy() for s in slices]
            vol    = torch.flip(vol, dims=[3]).clone()

        if self.augment:
            brightness = random.uniform(0.85, 1.15)
            slices     = [np.clip(s * brightness, 0, 1) for s in slices]

        return {
            "slice":     torch.FloatTensor(np.stack(slices)) * 2 - 1,
            "volume":    vol,
            "depth_pos": torch.FloatTensor([dpos])
        }

# ─────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────

def validate(model, val_loader):
    model.eval()

    # Fixed seed → deterministic val every epoch → comparable Dice numbers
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

            logits = model(s, dp).float()  # .float() for AMP float16 safety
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

    # Diagnostic line — watch mean_prob across epochs.
    # Healthy range: 0.15-0.35. If it drifts below 0.10, the model
    # is losing fibroid confidence again despite the clamp fix.
    log.info(
        f"  Val diag | mean_prob: {avg_prob:.4f} | "
        f"empty_batches: {empty_preds}/{total_batches} ({empty_frac:.1%})"
    )

    return avg_dice

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train():
    if not Path(SPLIT_FILE).exists():
        log.error("Subject split file missing.")
        return

    with open(SPLIT_FILE) as f:
        split = json.load(f)

    # Cache rebuild required — CROP_PADDING changed from 40 → 64
    precache_context_volumes(MRI_DATA_DIR, CACHE_DIR, VOL_SIZE, FIBROID_LABEL, CROP_PADDING)

    train_ds = FibroidContextDataset(
        FAKE_US_DIR, CACHE_DIR, set(split["train"]), augment=True
    )
    val_ds = FibroidContextDataset(
        FAKE_US_DIR, CACHE_DIR, set(split["val"]), augment=False
    )

    if len(train_ds) == 0:
        log.error("Dataset empty! Check your data paths and cache.")
        return

    log.info(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=RandomSampler(train_ds, True, SAMPLES_PER_EPOCH),
        num_workers=4,
        pin_memory=True
    )

    def seed_worker(worker_id):
        np.random.seed(42 + worker_id)
        random.seed(42 + worker_id)

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker
    )

    model     = FibroidReconContext().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # [v3] Patience increased from 5 → 7.
    # In v2, the scheduler fired at epoch 21 right as mean_prob was already
    # drifting down. Halving LR at that moment locked in the bad trajectory.
    # Patience=7 gives the model more time to self-correct before we conclude
    # it has genuinely plateaued. With the focal clamp fix the model should
    # stay more stable, so a real plateau will be easier to identify.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=True
    )

    scaler           = GradScaler(enabled=USE_AMP)
    best_dice        = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):

        # ── Training ──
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

        # ── Validation ──
        avg_dice   = validate(model, val_loader)
        current_lr = optimizer.param_groups[0]["lr"]

        # Step scheduler on val Dice — fires once per epoch, not per batch
        scheduler.step(avg_dice)

        log.info(
            f"Ep {epoch + 1} | Dice: {avg_dice:.4f} | "
            f"Loss: {avg_loss:.4f} | LR: {current_lr:.2e}"
        )

        # ── Checkpoint + early stopping ──
        if avg_dice > best_dice:
            best_dice        = avg_dice
            patience_counter = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "dice": avg_dice},
                f"{CKPT_DIR}/best_model.pth"
            )
            log.info(f"  ★ New Best! Dice={best_dice:.4f}")
        else:
            patience_counter += 1
            log.info(f"  No improvement ({patience_counter}/{EARLY_STOP_PATIENCE})")
            if patience_counter >= EARLY_STOP_PATIENCE:
                log.info(
                    f"Early stopping at epoch {epoch + 1}. "
                    f"Best Dice: {best_dice:.4f}"
                )
                break

    log.info(f"Training complete. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    train()