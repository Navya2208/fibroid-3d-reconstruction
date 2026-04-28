# # generate_unet_probmaps.py
# import torch
# import numpy as np
# from pathlib import Path
# from PIL import Image
# from torchvision import transforms
# from unet2d import UNet2D

# UNET_CKPT   = "best_model.pth"
# SLICES_DIR  = Path("output/translated_us_slices/")
# PROBMAP_DIR = Path("cache/unet_probmaps/")
# PROBMAP_DIR.mkdir(parents=True, exist_ok=True)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Load frozen U-Net
# unet = UNet2D().to(device)
# unet.load_state_dict(torch.load(UNET_CKPT, map_location=device))
# unet.eval()

# # U-Net expects 320x320 — resize input, then resize output back to 256x256
# preprocess = transforms.Compose([
#     transforms.Resize((320, 320)),
#     transforms.ToTensor(),
# ])

# with torch.no_grad():
#     for png_path in sorted(SLICES_DIR.glob("*.png")):
#         out_path = PROBMAP_DIR / (png_path.stem + ".npy")
#         if out_path.exists():
#             continue  # resume-safe

#         img = Image.open(png_path).convert("RGB")
#         x = preprocess(img).unsqueeze(0).to(device)  # (1,1,320,320)
#         prob = unet(x)                                # (1,1,320,320)

#         # Resize prob map back to 256x256 to match slice resolution
#         prob_256 = torch.nn.functional.interpolate(
#             prob, size=(256, 256), mode="bilinear", align_corners=False
#         )
#         np.save(out_path, prob_256.squeeze().cpu().numpy().astype(np.float16))

# print("Done — prob maps saved to", PROBMAP_DIR)

import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from unet2d import UNet2D

UNET_CKPT   = "best_model.pth" # Ensure this matches your file name
SLICES_DIR  = Path("output/translated_us_slices/")
PROBMAP_DIR = Path("cache/unet_probmaps/")
PROBMAP_DIR.mkdir(parents=True, exist_ok=True)

# --- 1. DEVICE CHECK ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("-" * 30)
print(f"DEVICE STATUS: {device.type.upper()}")
if device.type == 'cuda':
    print(f"GPU MODEL:     {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: Running on CPU. This will be slow!")
print("-" * 30)

# Load frozen U-Net
unet = UNet2D().to(device)
# Use strict=False to avoid minor layer naming issues between Mac/Linux
unet.load_state_dict(torch.load(UNET_CKPT, map_location=device), strict=False)
unet.eval()

# U-Net expects 320x320
preprocess = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    # Normalized to Match Training (Standard ImageNet values)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print(f"Processing slices from: {SLICES_DIR}...")

with torch.no_grad():
    for png_path in sorted(SLICES_DIR.glob("*.png")):
        out_path = PROBMAP_DIR / (png_path.stem + ".npy")
        if out_path.exists():
            continue 

        # .convert("RGB") ensures we have 3 channels (R, G, B)
        img = Image.open(png_path).convert("RGB")
        
        # Preprocess and add batch dimension
        x = preprocess(img).unsqueeze(0).to(device) # Result: (1, 3, 320, 320)
        
        # Generate Probability Map
        prob = unet(x) 

        # Resize prob map back to 256x256 to match slice resolution
        prob_256 = torch.nn.functional.interpolate(
            prob, size=(256, 256), mode="bilinear", align_corners=False
        )
        
        # Save as float16 to save space on the Sony drive
        np.save(out_path, prob_256.squeeze().cpu().numpy().astype(np.float16))

print(f"\n✅ Done! {len(list(PROBMAP_DIR.glob('*.npy')))} prob maps saved to {PROBMAP_DIR}")