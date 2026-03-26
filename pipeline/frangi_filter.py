import os
import cv2
import numpy as np

from skimage.filters import frangi



def remove_vessels_with_frangi(img):
    """
    Detect retinal vessels with Frangi and remove them using multi-step inpainting.

    Args:
        img: uint8 grayscale image

    Returns:
        img_no_vessels : vessel-removed image
        frangi_response : normalized Frangi response for debugging/visualization
        vessel_mask : final binary vessel mask used for inpainting
    """

    # Convert to float for Frangi
    img_f = img.astype(np.float32) / 255.0

    # Compute Frangi vesselness
    fr = frangi(
        img_f,
        sigmas=range(1, 9),
        alpha=0.5,
        beta=0.5,
        gamma=None,
        black_ridges=True
    )

    # Normalize Frangi output to 0-255
    frangi_response = cv2.normalize(fr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Slightly smooth Frangi response to capture faint vessels
    frangi_response_blur = cv2.GaussianBlur(frangi_response, (3,3), 0)

    # Adaptive threshold: top 10% pixels (fainter vessels included)
    thresh_val = max(20, np.percentile(frangi_response_blur, 90))
    _, vessel_mask = cv2.threshold(frangi_response_blur, thresh_val, 255, cv2.THRESH_BINARY)

    # First dilation to expand vessel mask
    kernel = np.ones((3, 3), np.uint8)
    vessel_mask = cv2.dilate(vessel_mask, kernel, iterations=3)

    # First inpaint
    img_no_vessels = cv2.inpaint(img, vessel_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    # Second pass: dilate slightly to catch any leftover thin vessels
    vessel_mask2 = cv2.dilate(vessel_mask, kernel, iterations=2)
    img_no_vessels = cv2.inpaint(img_no_vessels, vessel_mask2, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    return img_no_vessels, frangi_response, vessel_mask

