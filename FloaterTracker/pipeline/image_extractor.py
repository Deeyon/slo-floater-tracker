from __future__ import annotations
import cv2
import h5py
import numpy as np
import os
import shutil

class ImageExtractor:
    """ImageExtractor - Extracts images from an h5 video stream."""
    def __init__(self, stream: str, out_dir: str) -> None:
        self.stream = stream
        self.out_dir = out_dir

    def extract(self) -> None:
        """Extracts images from the video stream. Note: removes all contents from out_dir before writing."""
        if os.path.exists(self.out_dir):
            shutil.rmtree(self.out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        with h5py.File(self.stream, "r") as f:
            slo = f["SLOSTREAM/sloStream"]

            for i in range(slo.shape[2]): # shape was [512 512 1200] for the one i used, may be different for other files, probably not though
                frame = slo[:, :, i]  # uint16 image

                # save as PNG, int16
                cv2.imwrite(os.path.join(self.out_dir, f"frame_{i:04d}.png"), frame.astype(np.uint16))