# view_3d_mri.py

import sys
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

if len(sys.argv) < 2:
    print("Usage: python view_3d_mri.py <volume.nii.gz>")
    sys.exit(1)

path = sys.argv[1]
img = nib.load(path).get_fdata()

print(f"[INFO] Loaded volume {path}, shape={img.shape}")

# --- Setup figure ---
fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.25)

# Initial slice (middle)
z = img.shape[2] // 2
slice_img = img[:, :, z]

l = ax.imshow(slice_img.T, cmap="gray", origin="lower")
ax.set_title(f"Slice {z}/{img.shape[2]-1}")

# --- Slider for slice scrolling ---
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slider = Slider(ax_slider, 'Slice', 0, img.shape[2]-1, valinit=z, valstep=1)

def update(val):
    z = int(slider.val)
    l.set_data(img[:, :, z].T)
    ax.set_title(f"Slice {z}/{img.shape[2]-1}")
    fig.canvas.draw_idle()

slider.on_changed(update)

plt.show()