import os
import h5py
import numpy as np
import pandas as pd
from PIL import Image

def extract_slo(h5_path, out_frames_dir, out_csv):
    os.makedirs(out_frames_dir, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        slo = f["SLOSTREAM/sloStream"]

        for i in range(slo.shape[2]):
            frame = slo[:, :, i]
            img = Image.fromarray(frame, mode="I;16")
            img.save(os.path.join(out_frames_dir, f"frame_{i:04d}.png"))

        g = f["SLOSTREAM"]
        df = pd.DataFrame({
            "frame_index": np.arange(slo.shape[2]),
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
