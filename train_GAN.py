"""
Phase 2 - MRI → Ultrasound Translation (CycleGAN)
===================================================
Trains a CycleGAN to convert MRI slices into synthetic ultrasound slices.
The translated slices retain their MRI segmentation labels,
giving us paired (synthetic_US, 3D_ground_truth) data for Phase 3.

Folder structure expected:
    output/slices/mri/          ← your 123k MRI PNG slices (Domain A)
    data/ultrasound/images/     ← your 504 real US PNG images (Domain B)

Outputs:
    checkpoints/cyclegan/       ← saved model weights
    output/translated/          ← sample translated images per epoch
    logs/cyclegan_train.log
"""

import os
import itertools
import logging
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.utils as vutils

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MRI_DIR        = "output/slices/mri"       # Domain A — MRI slices
US_DIR         = "data/ultrasound/cropped"  # Domain B — real ultrasound
OUTPUT_DIR     = "output/translated"
CKPT_DIR       = "checkpoints/cyclegan"
LOG_FILE       = "logs/cyclegan_train.log"

IMAGE_SIZE     = 256          # training resolution
BATCH_SIZE     = 4            # safe for 20GB VRAM at 256x256
NUM_EPOCHS     = 200
LR             = 2e-4         # standard CycleGAN learning rate
LAMBDA_CYCLE   = 10.0         # cycle consistency weight
LAMBDA_IDENTITY= 0.5          # identity loss weight
N_RESIDUAL     = 9            # residual blocks in generator (9 for 256x256)
SAVE_EVERY     = 10           # save checkpoint every N epochs
SAMPLE_EVERY   = 5            # save sample images every N epochs
NUM_WORKERS    = 4
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# How many MRI slices to use (None = use all 123k)
# Start with 20000 for faster first training run, then increase
MAX_MRI_SLICES = 20000
# ─────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,   exist_ok=True)
os.makedirs("logs",     exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class UnpairedDataset(Dataset):
    """
    Loads MRI slices (Domain A) and Ultrasound images (Domain B) unpaired.
    CycleGAN does NOT need paired images — it learns the domain mapping.
    """
    def __init__(self, mri_dir, us_dir, image_size=256, max_mri=None):
        self.mri_paths = sorted(Path(mri_dir).glob("*.png"))
        self.us_paths  = sorted(Path(us_dir).glob("*.png"))

        # Also check for jpg ultrasound images
        self.us_paths += sorted(Path(us_dir).glob("*.jpg"))
        self.us_paths += sorted(Path(us_dir).glob("*.jpeg"))

        if max_mri and len(self.mri_paths) > max_mri:
            self.mri_paths = random.sample(self.mri_paths, max_mri)

        log.info(f"Dataset: {len(self.mri_paths)} MRI slices | "
                 f"{len(self.us_paths)} US images")

        if len(self.us_paths) == 0:
            raise ValueError(f"No ultrasound images found in {us_dir}. "
                             f"Check path and file extensions.")

        # Standard CycleGAN augmentation
        self.transform = T.Compose([
            T.Resize((image_size, image_size), T.InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])   # scale to [-1, 1]
        ])

    def __len__(self):
        return max(len(self.mri_paths), len(self.us_paths))

    def __getitem__(self, idx):
        mri_path = self.mri_paths[idx % len(self.mri_paths)]
        us_path  = self.us_paths[idx  % len(self.us_paths)]

        mri_img = Image.open(mri_path).convert("L")   # grayscale
        us_img  = Image.open(us_path).convert("L")    # grayscale

        return {
            "mri": self.transform(mri_img),
            "us":  self.transform(us_img),
            "mri_path": str(mri_path)
        }


# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Core building block of the CycleGAN generator."""
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)   # residual connection


class Generator(nn.Module):
    """
    Generator: MRI → fake Ultrasound (or reverse).
    Architecture: Encoder → ResBlocks → Decoder
    Input/Output: 1-channel grayscale images
    """
    def __init__(self, n_residual=9):
        super().__init__()

        # Encoder — downsample
        encoder = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(1, 64, 7), nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.InstanceNorm2d(256), nn.ReLU(inplace=True),
        ]

        # Residual blocks — transform features
        residual = [ResidualBlock(256) for _ in range(n_residual)]

        # Decoder — upsample back to image
        decoder = [
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 1, 7),
            nn.Tanh()   # output in [-1, 1]
        ]

        self.model = nn.Sequential(*encoder, *residual, *decoder)

    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """
    PatchGAN discriminator — classifies 70x70 patches as real/fake.
    More stable than full-image discriminator.
    """
    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch, normalize=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(1,   64,  normalize=False),
            *block(64,  128),
            *block(128, 256),
            *block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1)   # output: patch scores
        )

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────
# IMAGE BUFFER (stabilizes GAN training)
# ─────────────────────────────────────────────

class ImageBuffer:
    """
    Stores history of 50 generated images.
    Discriminator trains on mix of current + historical fakes
    to prevent mode collapse.
    """
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.buffer   = []

    def push_and_pop(self, images):
        result = []
        for image in images:
            image = image.unsqueeze(0)
            if len(self.buffer) < self.max_size:
                self.buffer.append(image)
                result.append(image)
            else:
                if random.random() > 0.5:
                    idx = random.randint(0, self.max_size - 1)
                    result.append(self.buffer[idx].clone())
                    self.buffer[idx] = image
                else:
                    result.append(image)
        return torch.cat(result)


# ─────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────

criterion_gan      = nn.MSELoss()       # LSGAN — more stable than BCE
criterion_cycle    = nn.L1Loss()        # cycle consistency
criterion_identity = nn.L1Loss()        # identity loss


def gan_loss(pred, target_is_real):
    """LSGAN loss — target is 1.0 for real, 0.0 for fake."""
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return criterion_gan(pred, target)


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────

def train():
    log.info(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Dataset ──
    dataset    = UnpairedDataset(MRI_DIR, US_DIR, IMAGE_SIZE, MAX_MRI_SLICES)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=NUM_WORKERS,
                            pin_memory=True)

    # ── Models ──
    G_mri2us = Generator(N_RESIDUAL).to(DEVICE)   # MRI → fake US
    G_us2mri = Generator(N_RESIDUAL).to(DEVICE)   # US  → fake MRI
    D_mri    = Discriminator().to(DEVICE)          # real vs fake MRI
    D_us     = Discriminator().to(DEVICE)          # real vs fake US

    log.info(f"Generator params: {sum(p.numel() for p in G_mri2us.parameters()):,}")
    log.info(f"Discriminator params: {sum(p.numel() for p in D_mri.parameters()):,}")

    # ── Optimizers ──
    # Generators share optimizer (standard CycleGAN practice)
    opt_G = optim.Adam(
        itertools.chain(G_mri2us.parameters(), G_us2mri.parameters()),
        lr=LR, betas=(0.5, 0.999)
    )
    opt_D_mri = optim.Adam(D_mri.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_D_us  = optim.Adam(D_us.parameters(),  lr=LR, betas=(0.5, 0.999))

    # ── LR Schedulers — keep LR flat for 100 epochs, then decay ──
    def lr_lambda(epoch):
        if epoch < NUM_EPOCHS // 2:
            return 1.0
        return 1.0 - (epoch - NUM_EPOCHS // 2) / (NUM_EPOCHS // 2)

    sched_G     = optim.lr_scheduler.LambdaLR(opt_G,     lr_lambda)
    sched_D_mri = optim.lr_scheduler.LambdaLR(opt_D_mri, lr_lambda)
    sched_D_us  = optim.lr_scheduler.LambdaLR(opt_D_us,  lr_lambda)

    # ── Image buffers ──
    fake_mri_buffer = ImageBuffer()
    fake_us_buffer  = ImageBuffer()

    # ── Resume from checkpoint if available ──
    start_epoch = 0
    ckpt_path = Path(CKPT_DIR) / "latest.pth"
    if ckpt_path.exists():
        log.info(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        G_mri2us.load_state_dict(ckpt["G_mri2us"])
        G_us2mri.load_state_dict(ckpt["G_us2mri"])
        D_mri.load_state_dict(ckpt["D_mri"])
        D_us.load_state_dict(ckpt["D_us"])
        opt_G.load_state_dict(ckpt["opt_G"])
        start_epoch = ckpt["epoch"] + 1
        log.info(f"Resumed from epoch {start_epoch}")

    # ── Training ──
    log.info(f"\n{'='*60}")
    log.info(f"Starting CycleGAN training")
    log.info(f"Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LR}")
    log.info(f"Lambda cycle: {LAMBDA_CYCLE} | Lambda identity: {LAMBDA_IDENTITY}")
    log.info(f"{'='*60}\n")

    for epoch in range(start_epoch, NUM_EPOCHS):
        G_mri2us.train(); G_us2mri.train()
        D_mri.train();    D_us.train()

        epoch_loss_G = 0
        epoch_loss_D = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for batch in pbar:
            real_mri = batch["mri"].to(DEVICE)
            real_us  = batch["us"].to(DEVICE)

            # ══════════════════════════════
            # TRAIN GENERATORS
            # ══════════════════════════════
            opt_G.zero_grad()

            # Identity loss — G_mri2us(US) should return US unchanged
            # Ensures generators don't unnecessarily change color/tone
            loss_id_us  = criterion_identity(G_mri2us(real_us),  real_us)
            loss_id_mri = criterion_identity(G_us2mri(real_mri), real_mri)
            loss_identity = (loss_id_us + loss_id_mri) * LAMBDA_IDENTITY

            # GAN loss — fool the discriminators
            fake_us  = G_mri2us(real_mri)
            fake_mri = G_us2mri(real_us)
            loss_gan_mri2us = gan_loss(D_us(fake_us),   target_is_real=True)
            loss_gan_us2mri = gan_loss(D_mri(fake_mri), target_is_real=True)
            loss_gan = loss_gan_mri2us + loss_gan_us2mri

            # Cycle consistency loss — MRI→US→MRI should recover original
            recov_mri = G_us2mri(fake_us)
            recov_us  = G_mri2us(fake_mri)
            loss_cycle_mri = criterion_cycle(recov_mri, real_mri)
            loss_cycle_us  = criterion_cycle(recov_us,  real_us)
            loss_cycle = (loss_cycle_mri + loss_cycle_us) * LAMBDA_CYCLE

            loss_G = loss_gan + loss_cycle + loss_identity
            loss_G.backward()
            opt_G.step()

            # ══════════════════════════════
            # TRAIN DISCRIMINATORS
            # ══════════════════════════════

            # Discriminator US
            opt_D_us.zero_grad()
            fake_us_buf = fake_us_buffer.push_and_pop(fake_us.detach())
            loss_D_us = (gan_loss(D_us(real_us),      target_is_real=True) +
                         gan_loss(D_us(fake_us_buf),  target_is_real=False)) * 0.5
            loss_D_us.backward()
            opt_D_us.step()

            # Discriminator MRI
            opt_D_mri.zero_grad()
            fake_mri_buf = fake_mri_buffer.push_and_pop(fake_mri.detach())
            loss_D_mri = (gan_loss(D_mri(real_mri),     target_is_real=True) +
                          gan_loss(D_mri(fake_mri_buf), target_is_real=False)) * 0.5
            loss_D_mri.backward()
            opt_D_mri.step()

            loss_D = loss_D_us + loss_D_mri
            epoch_loss_G += loss_G.item()
            epoch_loss_D += loss_D.item()

            pbar.set_postfix({
                "G": f"{loss_G.item():.3f}",
                "D": f"{loss_D.item():.3f}",
                "cyc": f"{loss_cycle.item():.3f}"
            })

        # Update learning rates
        sched_G.step(); sched_D_mri.step(); sched_D_us.step()

        avg_G = epoch_loss_G / len(dataloader)
        avg_D = epoch_loss_D / len(dataloader)
        log.info(f"Epoch {epoch+1}/{NUM_EPOCHS} — "
                 f"G_loss: {avg_G:.4f} | D_loss: {avg_D:.4f} | "
                 f"LR: {sched_G.get_last_lr()[0]:.6f}")

        # ── Save sample images ──
        if (epoch + 1) % SAMPLE_EVERY == 0:
            G_mri2us.eval()
            with torch.no_grad():
                sample_mri  = real_mri[:4]
                sample_fake = G_mri2us(sample_mri)
                # Denormalize from [-1,1] to [0,1]
                comparison = torch.cat([
                    (sample_mri  + 1) / 2,
                    (sample_fake + 1) / 2
                ], dim=0)
                vutils.save_image(
                    comparison,
                    f"{OUTPUT_DIR}/epoch_{epoch+1:04d}_mri_vs_fake_us.png",
                    nrow=4, normalize=False
                )
            log.info(f"  Saved sample images → {OUTPUT_DIR}/")

        # ── Save checkpoint ──
        if (epoch + 1) % SAVE_EVERY == 0:
            ckpt = {
                "epoch":    epoch,
                "G_mri2us": G_mri2us.state_dict(),
                "G_us2mri": G_us2mri.state_dict(),
                "D_mri":    D_mri.state_dict(),
                "D_us":     D_us.state_dict(),
                "opt_G":    opt_G.state_dict(),
            }
            torch.save(ckpt, f"{CKPT_DIR}/epoch_{epoch+1:04d}.pth")
            torch.save(ckpt, f"{CKPT_DIR}/latest.pth")
            log.info(f"  Saved checkpoint → {CKPT_DIR}/epoch_{epoch+1:04d}.pth")

    # ── Save final generator (this is what Phase 3 uses) ──
    torch.save(G_mri2us.state_dict(), f"{CKPT_DIR}/G_mri2us_final.pth")
    log.info(f"\nTraining complete!")
    log.info(f"Final generator saved: {CKPT_DIR}/G_mri2us_final.pth")
    log.info(f"This is your MRI→US translator — use it in Phase 3")


# ─────────────────────────────────────────────
# TRANSLATE ALL MRI SLICES (run after training)
# ─────────────────────────────────────────────

def translate_all_mri_slices(ckpt_path=None):
    """
    After training, run this to convert ALL 123k MRI slices to fake US.
    These translated slices + their seg labels = training data for Phase 3.
    """
    if ckpt_path is None:
        ckpt_path = f"{CKPT_DIR}/G_mri2us_final.pth"

    out_dir = Path("output/translated_us_slices")
    out_dir.mkdir(exist_ok=True)

    G = Generator(N_RESIDUAL).to(DEVICE)
    G.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    G.eval()

    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])

    mri_paths = sorted(Path(MRI_DIR).glob("*.png"))
    log.info(f"Translating {len(mri_paths)} MRI slices to fake US...")

    with torch.no_grad():
        for path in tqdm(mri_paths, desc="Translating"):
            img = Image.open(path).convert("L")
            tensor = transform(img).unsqueeze(0).to(DEVICE)
            fake_us = G(tensor)
            fake_us = (fake_us.squeeze().cpu().numpy() + 1) / 2 * 255
            out_img = Image.fromarray(fake_us.astype(np.uint8))
            out_img.save(out_dir / path.name)

    log.info(f"Done! Translated slices saved to: {out_dir}")
    log.info(f"Segmentation labels are still in: output/slices/seg/")
    log.info(f"(same filenames — just pair them up for Phase 3)")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "translate":
        # Run after training: python3 train_cyclegan.py translate
        translate_all_mri_slices()
    else:
        # Default: train
        train()