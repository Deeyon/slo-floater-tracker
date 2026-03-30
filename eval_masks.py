import argparse
import os
import re
import sys

import cv2
import h5py
import numpy as np
import pandas as pd


DEFAULT_BASE_SIZE = 512


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate predicted masks against tracking contours (IoU/Dice)."
    )
    parser.add_argument("--tracking_h5", required=True, help="Path to Tracking_*.h5")
    parser.add_argument("--metadata_csv", required=True, help="Path to metadata CSV from extract.py")
    parser.add_argument("--pred_dir", required=True, help="Directory of predicted mask PNGs")
    parser.add_argument("--out_csv", required=True, help="Output CSV path for per-frame metrics")
    parser.add_argument("--pred_threshold", type=int, default=127, help="Threshold for predicted mask binarization")
    parser.add_argument("--index_offset", type=int, default=0, help="Offset applied to parsed frame index")
    parser.add_argument("--base_size", type=int, default=DEFAULT_BASE_SIZE, help="Base frame size for tracking contours")
    parser.add_argument("--pad_x", type=int, default=None, help="Optional pad-x to shift GT contours")
    parser.add_argument("--pad_y", type=int, default=None, help="Optional pad-y to shift GT contours")
    parser.add_argument("--scale", type=float, default=None, help="Optional uniform scale for GT contours")
    return parser.parse_args()


def parse_frame_index(filename):
    matches = re.findall(r"\d+", filename)
    if not matches:
        return None
    return int(matches[-1])


def load_tracking(tracking_h5):
    with h5py.File(tracking_h5, "r") as f:
        tracking = f["TRACKING/tracking"][:]
        svo = f["TRACKING/svotracks"][:]
        contours_raw = f["TRACKING/contours"][:]

    contours = contours_raw.view(np.int32).reshape(-1, 2)
    tracking_map = {}
    for row in tracking:
        tracking_map[int(row["sloFrameID"])] = (
            int(row["svoStart"]),
            int(row["svoEnd"]),
        )
    return tracking_map, svo, contours


def compute_pad_and_scale(mask_shape, base_size, pad_x, pad_y, scale):
    h, w = mask_shape

    if scale is not None:
        return pad_x or 0, pad_y or 0, float(scale)

    # Auto pad if mask is larger than base size in both dims and symmetric.
    if w >= base_size and h >= base_size and (w - base_size) % 2 == 0 and (h - base_size) % 2 == 0:
        auto_pad_x = (w - base_size) // 2
        auto_pad_y = (h - base_size) // 2
        return pad_x if pad_x is not None else auto_pad_x, pad_y if pad_y is not None else auto_pad_y, 1.0

    # Otherwise, scale to fit.
    auto_scale = min(w / base_size, h / base_size)
    return pad_x or 0, pad_y or 0, auto_scale


def build_gt_mask(frame_id, tracking_map, svo, contours, shape, base_size, pad_x, pad_y, scale):
    if frame_id not in tracking_map:
        return None, "no_tracking"

    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)

    svo_start, svo_end = tracking_map[frame_id]
    if svo_start <= 0 or svo_end <= 0:
        return mask, "no_floaters"

    for svo_ind in range(svo_start, svo_end + 1):
        c0 = int(svo[svo_ind]["contourStart"])
        c1 = int(svo[svo_ind]["contourEnd"])
        pts = contours[c0:c1 + 1].astype(np.float32)

        if scale != 1.0:
            pts *= scale

        pts[:, 0] += pad_x
        pts[:, 1] += pad_y

        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)

    return mask, "ok"


def compute_iou_dice(pred_mask, gt_mask):
    pred = pred_mask > 0
    gt = gt_mask > 0

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        iou = 1.0
    else:
        iou = inter / union

    denom = pred.sum() + gt.sum()
    if denom == 0:
        dice = 1.0
    else:
        dice = 2 * inter / denom

    return iou, dice


def evaluate_masks(
    tracking_h5,
    metadata_csv,
    pred_dir,
    out_csv,
    pred_threshold=127,
    index_offset=0,
    base_size=DEFAULT_BASE_SIZE,
    pad_x=None,
    pad_y=None,
    scale=None,
):
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"pred_dir not found: {pred_dir}")

    metadata = pd.read_csv(metadata_csv)
    if "frame_index" not in metadata.columns or "frame_id" not in metadata.columns:
        raise ValueError("metadata_csv must contain frame_index and frame_id columns")

    frame_index_to_id = dict(zip(metadata["frame_index"].astype(int), metadata["frame_id"].astype(int)))

    tracking_map, svo, contours = load_tracking(tracking_h5)

    pred_files = sorted([
        f for f in os.listdir(pred_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    if not pred_files:
        raise FileNotFoundError("No predicted mask images found.")

    rows = []
    seq_index = 0
    used_seq_fallback = False

    for fname in pred_files:
        pred_path = os.path.join(pred_dir, fname)
        pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred_img is None:
            rows.append({
                "pred_file": fname,
                "frame_index": None,
                "frame_id": None,
                "status": "pred_read_fail",
                "iou": np.nan,
                "dice": np.nan,
                "pred_pixels": np.nan,
                "gt_pixels": np.nan,
            })
            continue

        parsed_index = parse_frame_index(fname)
        if parsed_index is None:
            parsed_index = seq_index
            used_seq_fallback = True
        frame_index = parsed_index + index_offset
        seq_index += 1

        frame_id = frame_index_to_id.get(frame_index)
        if frame_id is None:
            rows.append({
                "pred_file": fname,
                "frame_index": frame_index,
                "frame_id": None,
                "status": "no_metadata",
                "iou": np.nan,
                "dice": np.nan,
                "pred_pixels": np.nan,
                "gt_pixels": np.nan,
            })
            continue

        eff_pad_x, eff_pad_y, eff_scale = compute_pad_and_scale(
            pred_img.shape,
            base_size,
            pad_x,
            pad_y,
            scale,
        )

        gt_mask, status = build_gt_mask(
            frame_id,
            tracking_map,
            svo,
            contours,
            pred_img.shape,
            base_size,
            eff_pad_x,
            eff_pad_y,
            eff_scale,
        )

        if gt_mask is None:
            rows.append({
                "pred_file": fname,
                "frame_index": frame_index,
                "frame_id": frame_id,
                "status": status,
                "iou": np.nan,
                "dice": np.nan,
                "pred_pixels": np.nan,
                "gt_pixels": np.nan,
            })
            continue

        _, pred_mask = cv2.threshold(pred_img, pred_threshold, 255, cv2.THRESH_BINARY)
        iou, dice = compute_iou_dice(pred_mask, gt_mask)

        rows.append({
            "pred_file": fname,
            "frame_index": frame_index,
            "frame_id": frame_id,
            "status": status,
            "iou": iou,
            "dice": dice,
            "pred_pixels": int((pred_mask > 0).sum()),
            "gt_pixels": int((gt_mask > 0).sum()),
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)

    ok = df[df["status"].isin(["ok", "no_floaters"])]
    mean_iou = ok["iou"].mean()
    mean_dice = ok["dice"].mean()

    return {
        "out_csv": out_csv,
        "frames_evaluated": int(len(ok)),
        "frames_total": int(len(df)),
        "mean_iou": float(mean_iou) if pd.notna(mean_iou) else np.nan,
        "mean_dice": float(mean_dice) if pd.notna(mean_dice) else np.nan,
        "used_seq_fallback": used_seq_fallback,
    }


def main():
    args = parse_args()
    try:
        metrics = evaluate_masks(
            tracking_h5=args.tracking_h5,
            metadata_csv=args.metadata_csv,
            pred_dir=args.pred_dir,
            out_csv=args.out_csv,
            pred_threshold=args.pred_threshold,
            index_offset=args.index_offset,
            base_size=args.base_size,
            pad_x=args.pad_x,
            pad_y=args.pad_y,
            scale=args.scale,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        sys.exit(1)

    print(f"Wrote: {metrics['out_csv']}")
    print(f"Frames evaluated: {metrics['frames_evaluated']}/{metrics['frames_total']}")
    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Mean Dice: {metrics['mean_dice']:.4f}")

    if metrics["used_seq_fallback"]:
        print("Note: some filenames had no digits; used sequential indexing.")


if __name__ == "__main__":
    main()
