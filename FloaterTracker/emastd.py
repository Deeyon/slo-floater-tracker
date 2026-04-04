"""
dino_ema_stdmap.py (v3 — Finite History EMA)

Fixes the "Bad Frame" recovery issue:
1. Keeps a raw_window of the last N frames.
2. Re-calculates the EMA *only* from that window every frame.
3. Once a frame drops out of the window, it is GONE. No more haunting.
"""

import argparse
import os
import cv2
import numpy as np
from pathlib import Path

def percentile_to_uint8(img: np.ndarray, lo_pct: float = 2, hi_pct: float = 99.9) -> np.ndarray:
    lo, hi = np.percentile(img, lo_pct), np.percentile(img, hi_pct)
    # Added a tiny epsilon to prevent division by zero on black frames
    diff = hi - lo
    if diff < 1e-7:
        return np.zeros(img.shape, dtype=np.uint8)
    return np.clip((img - lo) / diff * 255, 0, 255).astype(np.uint8)

def process(input_dir: str, output_dir: str, window: int, alpha: float):
    os.makedirs(output_dir, exist_ok=True)

    files = sorted(Path(input_dir).glob("*.npy"))
    if len(files) < 2:
        print(f"Need at least 2 .npy files in {input_dir}")
        return

    print(f"Found {len(files)} files. Using Finite EMA (Window={window}, Alpha={alpha})")

    raw_window = []      # Buffer for the original features
    smoothed_window = [] # Buffer for the resulting EMAs

    for i, fpath in enumerate(files):
        feat = np.load(fpath).astype(np.float32)  # (H, W, C)

        # --- THE WINDOWED EMA LOGIC ---
        # 1. Store the raw frame
        raw_window.append(feat)
        if len(raw_window) > window:
            raw_window.pop(0)

        # 2. Re-calculate the EMA freshly from the window.
        # This ensures that if Frame X was bad, it is purged at Frame X + window.
        curr_ema = raw_window[0].copy()
        for frame in raw_window[1:]:
            curr_ema = alpha * frame + (1.0 - alpha) * curr_ema

        # 3. Store the smoothed result for standard deviation calculation
        smoothed_window.append(curr_ema)
        if len(smoothed_window) > window:
            smoothed_window.pop(0)

        if len(smoothed_window) < 2:
            continue

        # --- THE STD MAP LOGIC (Your exact v7 math) ---
        stack = np.stack(smoothed_window, axis=0)           # (T, H, W, C)
        stack = stack - stack.mean(axis=0, keepdims=True)   # Demean within window
        
        # Variance across the window, mean across channels, then sqrt for magnitude
        mag = np.sqrt((stack.std(axis=0) ** 2).mean(axis=-1))  # (H, W)

        img = percentile_to_uint8(mag)

        # --- CROP & UPSCALE ---
        h, w = img.shape
        ch, cw = h // 2, w // 2
        img = img[ch - 16 : ch + 16, cw - 16 : cw + 16]
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)

        out_name = fpath.stem + "_ema_stdmap.png"
        cv2.imwrite(os.path.join(output_dir, out_name), img)
        
        if (i + 1) % 10 == 0 or i == len(files) - 1:
            print(f"[{i+1}/{len(files)}] {fpath.name} -> {out_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int,   default=8,   help="Hard cutoff for frame history")
    parser.add_argument("--alpha",  type=float, default=0.3, help="Smoothing weight")
    parser.add_argument("--input_dir",  default="results/dino_feat_large_new")
    parser.add_argument("--output_dir", default="results/dino_feat_why")
    args = parser.parse_args()
    
    process(args.input_dir, args.output_dir, args.window, args.alpha)