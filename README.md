# 3D Fibroid Reconstruction from 2D Ultrasound

A deep learning pipeline that reconstructs a full 3D fibroid 
volume from a single 2D ultrasound image.

## Pipeline
1. `prepare_data.py` — Extract MRI slices from NIfTI volumes
2. `train_GAN.py` — Train CycleGAN for MRI→Ultrasound translation
3. `recon3d.py` — Train 3D reconstruction network
4. `test_eval_v3.py` — Blind test set evaluation

## Results (Version 6, Primary Cohort n=41)
| Metric    | Score  |
|-----------|--------|
| Dice      | 0.6459 |
| IoU       | 0.4973 |
| Precision | 0.6245 |
| Recall    | 0.7458 |

## Requirements
```bash
pip install torch torchvision nibabel scipy pillow tqdm matplotlib opencv-python
```

## Data
MRI data: UMD fibroid dataset (300 subjects, not included)  
Ultrasound: 504 hand-segmented images (not included)

## Hardware
Trained on NVIDIA RTX A4500 (20GB VRAM)
