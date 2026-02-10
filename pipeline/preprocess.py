import os
import cv2
import numpy as np

def percentile_normalize(img, low=5, high=99):
    p_low, p_high = np.percentile(img, [low, high])
    if p_high <= p_low:
        return img
    return np.clip(
        (img - p_low) * 255 / (p_high - p_low),
        0, 255
    ).astype(np.uint8)

def preprocess_frames(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for fname in sorted(os.listdir(in_dir)):
        path = os.path.join(in_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        img = percentile_normalize(img)
        cv2.imwrite(os.path.join(out_dir, fname), img)
