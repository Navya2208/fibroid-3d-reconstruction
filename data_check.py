import nibabel as nib
import numpy as np

seg = nib.load('data/mri_dataset/UMD_221129_001/UMD_221129_001_seg.nii.gz').get_fdata()

for label in range(5):
    mask = seg == label
    print(f"Label {label}: {mask.sum()} voxels, "
          f"approx volume = {mask.sum() * 0.3 * 0.3 * 8:.1f} mm³")

import matplotlib.pyplot as plt

t2 = nib.load('data/mri_dataset/UMD_221129_001/UMD_221129_001_t2.nii.gz').get_fdata()

# Find where label 4 lives
coords = np.argwhere(seg == 4)
print("Label 4 voxel locations:\n", coords)

# Plot the axial slice where it appears
z_slice = coords[0][2]
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(t2[:,:,z_slice], cmap='gray')
plt.title(f'T2 MRI - axial slice {z_slice}')

plt.subplot(1,2,2)
plt.imshow(seg[:,:,z_slice], cmap='tab10', vmin=0, vmax=4)
plt.colorbar()
plt.title('Segmentation labels')
plt.tight_layout()
plt.savefig('label4_check.png', dpi=100)
print("Saved label4_check.png")

# ADD THIS to the bottom of your existing data_check.py
t2_img = nib.load('data/mri_dataset/UMD_221129_001/UMD_221129_001_t2.nii.gz')
print("Voxel spacing (mm):", t2_img.header.get_zooms())
print("Full volume shape: ", t2_img.shape)