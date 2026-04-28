"""
recon3d_v7.py  —  3D fibroid reconstruction

Changes from v6
───────────────
1. Weighted oversampling  — subjects with small fibroids (fill < 5%) are
                            sampled 3–5x more often than large fibroid subjects.
                            Prevents large fibroids dominating the loss.

                            Tier 1: fill < 2%  → weight 5.0  (20 subjects)
                            Tier 2: fill 2-5%  → weight 3.0  (57 subjects)
                            Tier 3: fill 5-10% → weight 1.5  (53 subjects)
                            Tier 4: fill > 10% → weight 1.0  (48 subjects)

2. Elastic deformation    — random elastic deformation of 3D target volume
                            during training. Creates artificial shape variety
                            from existing 178 subjects. Sigma=4, alpha=34.

3. Early stopping removed — runs full NUM_EPOCHS=100.

4. All v6 fixes retained  — adaptive padding, per-sample Dice, spaced slice
                            sampling, fixed val seed, ReduceLROnPlateau,
                            VAL_THRESHOLD=0.3, focal weight clamp,
                            FOCAL_ALPHA=0.95, flip+brightness augmentation,
                            AMP float16 safety, warm-start output bias.
"""

import os, re, json, logging, random
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from scipy.ndimage import zoom, map_coordinates, gaussian_filter
from PIL import Image
import nibabel as nib
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FAKE_US_DIR   = "output/translated_us_slices"
MRI_DATA_DIR  = "data/mri_dataset"
CACHE_DIR     = "cache/volumes_context_v6"   # reuse v6 cache — no rebuild needed
SPLIT_FILE    = "data/subject_split.json"
CKPT_DIR      = "checkpoints/recon3d_v7"
OUTPUT_DIR    = "output/reconstructions_v7"
LOG_FILE      = "logs/recon3d_v7.log"

SLICE_SIZE    = 256
VOL_SIZE      = 128
N_SLICES      = 3
BATCH_SIZE    = 8
NUM_EPOCHS    = 100
LR            = 8e-5
FIBROID_LABEL = 3

# Weighted oversampling tiers
WEIGHT_TIER1  = 5.0   # fill < 2%
WEIGHT_TIER2  = 3.0   # fill 2-5%
WEIGHT_TIER3  = 1.5   # fill 5-10%
WEIGHT_TIER4  = 1.0   # fill > 10%

# Elastic deformation params
ELASTIC_SIGMA = 4
ELASTIC_ALPHA = 34
ELASTIC_PROB  = 0.4   # apply to 40% of training samples

SLICE_SPACING = 0.15
VAL_THRESHOLD = 0.3
SAMPLES_PER_EPOCH = 5000
USE_AMP       = True
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# Loss weights
LAMBDA_BCE    = 1.0
LAMBDA_DICE   = 3.0
LAMBDA_FOCAL  = 1.0
FOCAL_GAMMA   = 2.0
FOCAL_ALPHA   = 0.95

for d in [CKPT_DIR, OUTPUT_DIR, "logs"]:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# ELASTIC DEFORMATION
# ─────────────────────────────────────────────

def elastic_deform_3d(volume: np.ndarray, sigma: float, alpha: float) -> np.ndarray:
    """
    Apply random elastic deformation to a 3D binary volume.
    Creates realistic fibroid shape variations from existing subjects.
    """
    shape = volume.shape
    # Random displacement fields
    dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha
    dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha
    dz = gaussian_filter(np.random.randn(*shape), sigma) * alpha

    x, y, z = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]),
        indexing='ij'
    )
    indices = (
        np.clip(x + dx, 0, shape[0] - 1).reshape(-1),
        np.clip(y + dy, 0, shape[1] - 1).reshape(-1),
        np.clip(z + dz, 0, shape[2] - 1).reshape(-1),
    )
    deformed = map_coordinates(volume, indices, order=0, mode='nearest')
    return deformed.reshape(shape).astype(np.float32)


# ─────────────────────────────────────────────
# OVERSAMPLING WEIGHT CALCULATION
# ─────────────────────────────────────────────

def get_subject_weight(fibroid_fill: float) -> float:
    if fibroid_fill < 0.02:
        return WEIGHT_TIER1
    elif fibroid_fill < 0.05:
        return WEIGHT_TIER2
    elif fibroid_fill < 0.10:
        return WEIGHT_TIER3
    else:
        return WEIGHT_TIER4


# ─────────────────────────────────────────────
# MODEL  (unchanged from v6)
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


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────

def combined_loss(logits, target):
    bce  = F.binary_cross_entropy_with_logits(logits, target)
    sig  = torch.sigmoid(logits)
    B    = sig.shape[0]
    sf   = sig.view(B, -1); tf = target.view(B, -1)
    inter    = (sf * tf).sum(dim=1)
    dice_per = 1 - (2 * inter + 1e-6) / (sf.sum(dim=1) + tf.sum(dim=1) + 1e-6)
    dice     = dice_per.mean()
    p_t      = sig * target + (1 - sig) * (1 - target)
    alpha_t  = FOCAL_ALPHA * target + (1 - FOCAL_ALPHA) * (1 - target)
    fw       = torch.clamp((1 - p_t) ** FOCAL_GAMMA, min=0.2)
    focal    = (alpha_t * fw * bce).mean()
    return LAMBDA_BCE * bce + LAMBDA_DICE * dice + LAMBDA_FOCAL * focal


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class FibroidDatasetV7(Dataset):
    def __init__(self, fake_us_dir, cache_dir, subject_ids, augment=False):
        self.augment  = augment
        self.samples  = []
        self.weights  = []   # per-sample weights for WeightedRandomSampler

        all_paths = sorted(Path(fake_us_dir).glob("*.png"))
        groups    = defaultdict(list)

        for p in all_paths:
            m = re.search(
                r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_(\d+)_(fibroid|context)",
                p.name)
            if m:
                sid = m.group(1)
                if sid in subject_ids:
                    groups[f"{sid}_{m.group(2)}"].append(
                        (int(m.group(3)), int(m.group(4)), p, sid))
                continue
            m = re.search(
                r"(UMD_\d+_\d+)_(axial|sagittal|coronal)_(\d+)_(fibroid|context)",
                p.name)
            if m:
                sid = m.group(1)
                if sid in subject_ids:
                    groups[f"{sid}_{m.group(2)}"].append(
                        (int(m.group(3)), None, p, sid))

        # Load cache + compute per-subject weights
        self.cache          = {}
        self.subject_weight = {}
        for s in subject_ids:
            pt = Path(cache_dir) / f"{s}.pt"
            if pt.exists():
                c = torch.load(pt, map_location="cpu")
                self.cache[s] = c
                fill = c.get("fibroid_fill", 0.07)  # default to mean if missing
                self.subject_weight[s] = get_subject_weight(fill)

        # Log weight distribution
        w_counts = defaultdict(int)
        for s, w in self.subject_weight.items():
            w_counts[w] += 1
        log.info(f"Oversampling weights: {dict(sorted(w_counts.items()))}")

        # Build samples + assign per-sample weight
        for key in groups:
            items = sorted(groups[key], key=lambda x: x[0])
            n     = len(items)
            for i, (idx, n_slices_from_fname, path, subj_id) in enumerate(items):
                if subj_id not in self.cache:
                    continue
                if not self.cache[subj_id].get("has_fibroid"):
                    continue
                total       = n_slices_from_fname if n_slices_from_fname is not None else n
                depth       = idx / max(total - 1, 1)
                spacing_idx = max(1, int(n * SLICE_SPACING))
                nbrs        = [
                    items[max(0, min(n - 1, i + off))][2]
                    for off in [-spacing_idx, 0, spacing_idx]
                ]
                self.samples.append((nbrs, subj_id, depth))
                self.weights.append(self.subject_weight.get(subj_id, 1.0))

        log.info(f"Dataset: {len(self.samples)} samples | "
                 f"Weighted sampler will oversample small fibroids")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        paths, subj_id, dpos = self.samples[idx]
        vol = self.cache[subj_id]["volume"].clone()

        slices = [
            np.array(Image.open(p).convert("L").resize((SLICE_SIZE, SLICE_SIZE))) / 255.0
            for p in paths
        ]

        # Flip augmentation
        if self.augment and random.random() > 0.5:
            slices = [np.fliplr(s).copy() for s in slices]
            vol    = torch.flip(vol, dims=[3]).clone()

        # Brightness augmentation
        if self.augment:
            brightness = random.uniform(0.85, 1.15)
            slices     = [np.clip(s * brightness, 0, 1) for s in slices]

        # Elastic deformation on 3D target
        if self.augment and random.random() < ELASTIC_PROB:
            vol_np = vol.squeeze(0).numpy()
            vol_np = elastic_deform_3d(vol_np, ELASTIC_SIGMA, ELASTIC_ALPHA)
            vol    = torch.FloatTensor(vol_np).unsqueeze(0)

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
    torch.manual_seed(42); np.random.seed(42)
    dices = []; empty_preds = 0; total_batches = 0; mean_probs = []

    with torch.no_grad():
        for b in val_loader:
            s  = b["slice"].to(DEVICE)
            v  = b["volume"].to(DEVICE)
            dp = b["depth_pos"].to(DEVICE)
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
    log.info(f"  Val diag | mean_prob: {avg_prob:.4f} | "
             f"empty_batches: {empty_preds}/{total_batches} ({empty_frac:.1%})")
    return avg_dice


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train():
    if not Path(SPLIT_FILE).exists():
        log.error("Subject split file missing."); return

    with open(SPLIT_FILE) as f:
        split = json.load(f)

    train_ds = FibroidDatasetV7(
        FAKE_US_DIR, CACHE_DIR, set(split["train"]), augment=True)
    val_ds = FibroidDatasetV7(
        FAKE_US_DIR, CACHE_DIR, set(split["val"]), augment=False)

    if len(train_ds) == 0:
        log.error("Dataset empty. Check paths and cache."); return

    log.info(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # WeightedRandomSampler — oversample small fibroid subjects
    sampler = WeightedRandomSampler(
        weights     = torch.FloatTensor(train_ds.weights),
        num_samples = SAMPLES_PER_EPOCH,
        replacement = True
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=4, pin_memory=True
    )

    def seed_worker(worker_id):
        np.random.seed(42 + worker_id); random.seed(42 + worker_id)

    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, pin_memory=True, worker_init_fn=seed_worker
    )

    model     = FibroidReconContext().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5,
        patience=10, min_lr=1e-6, verbose=True)
    scaler    = GradScaler(enabled=USE_AMP)
    best_dice = 0.0

    # Log oversampling summary
    fills_by_tier = defaultdict(list)
    for s, w in train_ds.subject_weight.items():
        fill = train_ds.cache[s].get("fibroid_fill", 0)
        fills_by_tier[w].append(fill * 100)
    for w in sorted(fills_by_tier):
        f = fills_by_tier[w]
        log.info(f"  Weight {w:.1f}: {len(f)} subjects | "
                 f"fill {np.mean(f):.2f}% avg")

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

        avg_loss   = epoch_loss / len(train_loader)
        avg_dice   = validate(model, val_loader)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_dice)

        log.info(f"Ep {epoch + 1} | Dice: {avg_dice:.4f} | "
                 f"Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "dice": avg_dice},
                f"{CKPT_DIR}/best_model.pth")
            log.info(f"  ★ New Best! Dice={best_dice:.4f}")
        else:
            log.info(f"  No improvement")

    log.info(f"Training complete. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    train()