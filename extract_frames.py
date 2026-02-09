import os
import h5py
import pandas as pd
import numpy as np
from PIL import Image

file_path = "SLOStream_5_2024.12.16-21.13.12.8962212_0000.h5"

with h5py.File(file_path, "r") as f:
    def print_tree(name, obj):
        print(name, "->", obj)
    f.visititems(print_tree)


# Extract SLO frames and save as PNG images
out_dir = "slo_frames_png"
os.makedirs(out_dir, exist_ok=True)
with h5py.File(file_path, "r") as f:
    slo = f["SLOSTREAM/sloStream"]

    for i in range(slo.shape[2]): # shape was [512 512 1200] for the one i used, may be different for other files, probably not though
        frame = slo[:, :, i]  # uint16 image

        # save as PNG, int16
        img = Image.fromarray(frame, mode="I;16")
        img.save(os.path.join(out_dir, f"frame_{i:04d}.png"))



# Extract metadata and save as CSV
out_csv = "slo_metadata.csv"
with h5py.File(file_path, "r") as f:
    g = f["SLOSTREAM"]
    df = pd.DataFrame({
        "frame_index": np.arange(g["sloStream"].shape[2]),
        "frame_id": g["frameIDs"][:],
        "timestamp": g["sloTimestamps"][:],
        "laser_power": g["laserPower"][:],
        "lens_diopter": g["lensDiopter"][:],
        "sharpness": g["sharpness"][:],
        "mvp": g["mvp"][:],
        "mvp_sigma": g["mvpSigma"][:],
        "p10": g["percentile10"][:],
        "p90": g["percentile90"][:],
    })

df.to_csv(out_csv, index=False)
print("Saved csv file", out_csv)