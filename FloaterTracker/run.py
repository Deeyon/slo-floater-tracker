"""run.py - Entry point for the floater detection pipeline."""
from __future__ import annotations
import argparse
import cv2
from pipeline.config_reader import ConfigReader
from pipeline.image_gatherer import ImageGatherer
from pipeline.image_extractor import ImageExtractor
import os
import pandas as pd
import h5py
import numpy as np
import time

def eval(eval_path, metadata_path):
    time.sleep(2)

    metadata = pd.read_csv(metadata_path)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter("res.mp4", fourcc, 30, (512, 512))

    with h5py.File(eval_path, "r") as f:
        tracking = f["TRACKING/tracking"][:]
        svo = f["TRACKING/svotracks"][:]
        contours_raw = f["TRACKING/contours"][:]
        contours = contours_raw.view(np.int32).reshape(-1, 2)

    # get first frame index in order to find the point in tracking files
    frame_id = metadata["frame_id"][0]
    
    i = 0
    while i < tracking.shape[0] and tracking[i]['sloFrameID'] != frame_id:
        i += 1

    if i == tracking.shape[0]:
        print("Could not find corresponding tracking frame")
        exit()
    dice_scores = []
    iou_scores = []
    for path in sorted(os.listdir("results/output")):
        mask = cv2.imread(f"results/output/{path[:-4]}.png", cv2.IMREAD_GRAYSCALE)
        original = cv2.imread(f"images/frame_{path[:-4]}.png", cv2.IMREAD_GRAYSCALE)

        if mask is None or original is None:
            print("Skipping:", path)
            continue

        p_low, p_high = np.percentile(original, [1, 99])
        img = np.clip((original - p_low) * 255 / (p_high - p_low + 1e-8), 0, 255).astype(np.uint8)
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        mask = (mask > 0).astype(np.uint8) * 255
        contours_predicted, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_color, contours_predicted, -1, (0, 255, 0), 1)

        video.write(img_color)

        h, w = img.shape[:2]

        svo_start = tracking[i]['svoStart']
        svo_end = tracking[i]['svoEnd']

        if tracking[i]['sloFrameID'] == frame_id:
            i += 1

            if svo_start > 0 and svo_end > 0:
                mask_uint8 = np.zeros((h, w), dtype=np.uint8)
                for svo_ind in range(svo_start, svo_end + 1):
                    contour_start = svo[svo_ind]['contourStart']
                    contour_end = svo[svo_ind]['contourEnd']
                    pts = contours[contour_start:contour_end + 1]
                    cv2.fillPoly(mask_uint8, [pts.astype(np.int32)], 255)
            else:
                frame_id += 1
                continue
        else:
            frame_id += 1
            continue

        pred = (mask > 0).astype(np.uint8)
        gt = (mask_uint8 > 0).astype(np.uint8)

        intersection = np.sum(pred * gt)
        union = np.sum((pred + gt) > 0)

        dice = (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)
        iou = intersection / (union + 1e-8)

        dice_scores.append(dice)
        iou_scores.append(iou)

    video.release()

    print("Mean Dice:", np.mean(dice_scores))
    print("Mean IoU:", np.mean(iou_scores))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stream", type=str)
    parser.add_argument("eval", type=str, nargs="?", default=None)
    parser.add_argument("metadata", type=str, nargs="?", default=None)
    parser.add_argument("--config", type=str, default="experiment_config/simple.json")

    args = parser.parse_args()

    extractor = ImageExtractor(args.stream, "images/")
    extractor.extract()

    gatherer = ImageGatherer("images/")
    slo_fs = gatherer.build_file_set()

    pipeline = ConfigReader(args.config).build(slo_fs)
    pipeline.run()

    # eval(args.eval, args.metadata)

if __name__ == "__main__":
    main()