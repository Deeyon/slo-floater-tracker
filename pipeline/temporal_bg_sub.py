import cv2
import numpy as np
import os

'''
Copyright (c) 2014, Boris Nikolov
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

link: https://www.mathworks.com/matlabcentral/fileexchange/50429-temporal-averaging-background-subtraction-using-matlab
I used this code to refer from, but implemented in Python and made some modifications for our specific use case (floaters in eye images).
'''
# frames_dir = "data/preprocessed/frames"
# output_dir = "data/temporal_bg_sub_output"

def temporal_bg_subtraction(frames_dir, output_dir):

    # -------------------- Paths --------------------

    os.makedirs(output_dir, exist_ok=True)

    # -------------------- Parameters --------------------
    thresh = 5          # small for floaters
    alpha = 0.001     # slow background update
    blur_sigma = 1.0

    # -------------------- Load frames --------------------
    frame_files = sorted([
        f for f in os.listdir(frames_dir)
        if f.lower().endswith(".png")
    ])

    # -------------------- Initialize background --------------------
    bg = cv2.imread(os.path.join(frames_dir, frame_files[0]), cv2.IMREAD_GRAYSCALE)
    bg = cv2.GaussianBlur(bg, (5, 5), blur_sigma)
    bg = bg.astype(np.float32)

    # -------------------- Retina mask --------------------
    _, retina_mask = cv2.threshold(bg.astype(np.uint8), 15, 255, cv2.THRESH_BINARY) 
    # _, retina_mask = cv2.threshold(bg.astype(np.uint8), 5, 255, cv2.THRESH_BINARY)
    # retina_mask = cv2.adaptiveThreshold(bg.astype(np.uint8), 255,
    #                                     cv2.ADAPTIVE_THRESH_MEAN_C,
    #                                     cv2.THRESH_BINARY,
    #                                     blockSize=31, C=-10)
    # retina_mask = (bg > 2).astype(np.uint8) * 255


    # clean retina mask
    kernel = np.ones((9, 9), np.uint8)
    retina_mask = cv2.morphologyEx(retina_mask, cv2.MORPH_CLOSE, kernel)

    # -------------------- Process frames --------------------
    for i, fname in enumerate(frame_files[1:], start=1):
        frame = cv2.imread(os.path.join(frames_dir, fname), cv2.IMREAD_GRAYSCALE)
        frame = cv2.GaussianBlur(frame, (5, 5), blur_sigma)
        frame_f = frame.astype(np.float32)

        # DARK-ONLY DIFFERENCE
        diff = bg - frame_f
        diff_vis = np.clip(diff * 10, 0, 255).astype(np.uint8)

        # SMALL THRESHOLD
        fg = (diff > thresh).astype(np.uint8) * 255

        # RETINA MASK
        fg = cv2.bitwise_and(fg, retina_mask)

        # Clean noise (helps a LOT)
        fg = cv2.medianBlur(fg, 5)

        # SLOW BACKGROUND UPDATE
        bg = alpha * frame_f + (1 - alpha) * bg

        # -------------------- Visualization --------------------
        overlay = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        overlay[fg == 255] = [0, 0, 255]  # red floater

        display = np.hstack([
            cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR),
            overlay,
            cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
        ])

        cv2.imshow("Frame | Floater Overlay | Mask", display)
        cv2.imwrite(os.path.join(output_dir, f"mask_{i:04d}.png"), fg)

        if cv2.waitKey(30) & 0xFF == 27:
            break

    cv2.destroyAllWindows()
