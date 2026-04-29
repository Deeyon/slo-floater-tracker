import os
import h5py
import pandas as pd
import numpy as np
import cv2

file_path = "FloaterTracker/data/Tracking_2025.03.25-19.36.35.8808640_0000..h5"

with h5py.File(file_path, "r") as f:
    def print_tree(name, obj):
        print(name, "->", obj)
    f.visititems(print_tree)

metadata = pd.read_csv('slo_metadata.csv')

in_dir = "slo_frames_png"
out_dir = "slo_frames_png_tracked"
os.makedirs(out_dir, exist_ok=True)
with h5py.File(file_path, "r") as f:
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

    imgs = sorted(os.listdir(in_dir))
    for img_path in imgs:
        img = cv2.imread(os.path.join(in_dir, img_path))
        p_low, p_high = np.percentile(img, [1, 99])
        img = np.clip((img - p_low) * 255 / (p_high - p_low), 0, 255).astype(np.uint8)
        
        h, w = img.shape[:2]

        svo_start = tracking[i]['svoStart']
        svo_end = tracking[i]['svoEnd']

        if tracking[i]['sloFrameID'] == frame_id:
            i += 1
            # As far as I understand, both 0s means a frame with no floaters
            if svo_start > 0 and svo_end > 0:
                for svo_ind in range(svo_start, svo_end + 1):
                    contour_start = svo[svo_ind]['contourStart']
                    contour_end = svo[svo_ind]['contourEnd']
                    pts = contours[contour_start:contour_end + 1]

                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)

                    mask_uint8 = (mask > 0).astype(np.uint8) * 255

                    contours_draw, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    cv2.drawContours(img, contours_draw, -1, (255, 0, 0), 2)
        
        cv2.imwrite(os.path.join(out_dir, img_path), img)
        frame_id += 1
        