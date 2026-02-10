import os
import h5py
import cv2
import numpy as np
import pandas as pd

def apply_tracking(
    tracking_h5,
    metadata_csv,
    frames_dir,
    out_dir
):
    os.makedirs(out_dir, exist_ok=True)

    metadata = pd.read_csv(metadata_csv)

    with h5py.File(tracking_h5, "r") as f:
        tracking = f["TRACKING/tracking"][:]
        svo = f["TRACKING/svotracks"][:]
        contours_raw = f["TRACKING/contours"][:]
        contours = contours_raw.view(np.int32).reshape(-1, 2)

    frame_id = metadata["frame_id"][0]
    i = 0
    while i < tracking.shape[0] and tracking[i]["sloFrameID"] != frame_id:
        i += 1

    if i == tracking.shape[0]:
        raise RuntimeError("No matching tracking frame")

    for fname in sorted(os.listdir(frames_dir)):
        img = cv2.imread(os.path.join(frames_dir, fname))
        h, w = img.shape[:2]

        if tracking[i]["sloFrameID"] == frame_id:
            svo_start = tracking[i]["svoStart"]
            svo_end = tracking[i]["svoEnd"]

            if svo_start > 0 and svo_end > 0:
                for svo_ind in range(svo_start, svo_end + 1):
                    c0 = svo[svo_ind]["contourStart"]
                    c1 = svo[svo_ind]["contourEnd"]
                    pts = contours[c0:c1 + 1]

                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [pts], 255)

                    cnts, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(img, cnts, -1, (255, 0, 0), 2)

            i += 1

        cv2.imwrite(os.path.join(out_dir, fname), img)
        frame_id += 1
