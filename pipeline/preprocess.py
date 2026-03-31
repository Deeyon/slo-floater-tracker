import time
import os
import cv2
import numpy as np
import json
# Config

FRAME_SIZE = 512
PAD = FRAME_SIZE // 2

MAX_TRANSLATION = FRAME_SIZE // 2
TRANSLATION_ONLY_THRESHOLD = 15

MIN_ALIGN_CONFIDENCE = 0.025
AFFINE_REFINEMENT_MAX_SHIFT = 25 # reduced so ECC runs less often
ECC_CONFIDENCE_THRESHOLD = 0.2 # require strong correlation

MAX_SCALE = 1.07
MAX_SHEAR = 0.08

BLACK_THRESH = 30
BLACK_RATIO = 0.35

DOWNSCALE_FACTOR = 0.5 # Improve speed

# Normalization

def percentile_normalize(img, low=5, high=99):
    p_low, p_high = np.percentile(img, [low, high])
    if p_high <= p_low:
        return img.astype(np.uint8)
    img = (img - p_low) * 255.0 / (p_high - p_low)
    return np.clip(img, 0, 255).astype(np.uint8)

def robust_percentile_normalize(img, low=5, high=99, min_mass=0.01):
    hist = np.bincount(img.flatten(), minlength=256)
    cdf = np.cumsum(hist) / hist.sum()

    # mask out rare intensities / outliers n stuff
    valid = cdf >= min_mass

    if not np.any(valid):
        return img

    # recompute percentiles only over valid mass
    values = np.arange(256)[valid]
    weights = hist[valid]

    expanded = np.repeat(values, weights)

    p_low, p_high = np.percentile(expanded, [low, high])

    if p_high <= p_low:
        return img

    img = (img - p_low) * 255.0 / (p_high - p_low)
    return np.clip(img, 0, 255).astype(np.uint8)

# Remove cellular details
def blur_and_sharpen(img, unsharp_ksize=7, unsharp_strength=1.5):
    # Two cheap passes approximate bilateral's texture suppression + edge preservation:
    # Median filter for fine noise/texture while keeping hard edges, no bleeding
    # Small guided filter that smooths remaining texture while respecting local spatial(?) structure
    smoothed = cv2.medianBlur(img, 7)
    smoothed = cv2.ximgproc.guidedFilter(
        guide=img, src=smoothed, radius=8, eps=200
    )

    blurred_coarse = cv2.GaussianBlur(smoothed, (unsharp_ksize, unsharp_ksize), 0)
    sharpened = cv2.addWeighted(smoothed, 1 + unsharp_strength,
                                blurred_coarse, -unsharp_strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

# Color Quantization
QUANT_LEVELS = 8
def build_quant_lut(levels):
    step = 256 // levels
    lut = np.arange(256, dtype=np.uint8)
    lut = (lut // step) * step + step // 2
    return lut
QUANT_LUT = build_quant_lut(QUANT_LEVELS)
def quantize_image(img):
    return cv2.LUT(img, QUANT_LUT)

# Padding
def pad_image(img, pad=PAD):
    return cv2.copyMakeBorder(
        img,
        pad, pad, pad, pad,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )


# Stabilize frames
def estimate_shift(ref_float, img_float):
    # Downscale for faster phase correlation
    if DOWNSCALE_FACTOR != 1.0:
        ref_small = cv2.resize(
            ref_float, None,
            fx=DOWNSCALE_FACTOR,
            fy=DOWNSCALE_FACTOR,
            interpolation=cv2.INTER_AREA
        )
        img_small = cv2.resize(
            img_float, None,
            fx=DOWNSCALE_FACTOR,
            fy=DOWNSCALE_FACTOR,
            interpolation=cv2.INTER_AREA
        )
    else:
        ref_small = ref_float
        img_small = img_float

    shift, response = cv2.phaseCorrelate(ref_small, img_small)
    dx, dy = shift

    # rescale shift
    dx /= DOWNSCALE_FACTOR
    dy /= DOWNSCALE_FACTOR

    mag = np.sqrt(dx * dx + dy * dy)
    return dx, dy, mag, response


def ecc_refine_affine(ref_float, img_float):
    warp = np.eye(2, 3, dtype=np.float32)

    try:
        _, warp = cv2.findTransformECC(
            ref_float,
            img_float,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5),
            gaussFiltSize=3
        )
        return warp
    except cv2.error:
        return None


def affine_is_reasonable(warp):
    a, b, _ = warp[0]
    c, d, _ = warp[1]

    sx = np.sqrt(a * a + c * c)
    sy = np.sqrt(b * b + d * d)
    shear = abs(a * b + c * d)

    if not (1 / MAX_SCALE < sx < MAX_SCALE):
        return False
    if not (1 / MAX_SCALE < sy < MAX_SCALE):
        return False
    if shear > MAX_SHEAR:
        return False

    return True


def adaptive_align(ref_frame, ref_float, img):
    H, W = img.shape

    img_float = img.astype(np.float32) / 255.0

    # Estimate shift on original (fast, no padding)
    dx, dy, mag, response = estimate_shift(ref_float, img_float)

    # Always pad BEFORE warping so nothing gets cut
    img_p = pad_image(img)
    H_p, W_p = img_p.shape


    # TODO: write x,y shift to json file

    if response < MIN_ALIGN_CONFIDENCE:
        return img_p, img, img_float, True, (0.0, 0.0)
    
    # Apply translation inside padded canvas
    M_trans = np.float32([
        [1, 0, -dx],
        [0, 1, -dy]
    ])

    translated = cv2.warpAffine(
        img_p,
        M_trans,
        (W_p, H_p),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Only refine when motion small AND confidence strong
    if mag < AFFINE_REFINEMENT_MAX_SHIFT and response > ECC_CONFIDENCE_THRESHOLD:
        warp = ecc_refine_affine(ref_float, img_float)
        if warp is not None and affine_is_reasonable(warp):
            refined = cv2.warpAffine(
                translated,
                warp,
                (W_p, H_p),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
            return refined, img, img_float, False

    return translated, img, img_float, False, (dx, dy)


# Reject mostly black frames
def to_uint8(img):
    if img.dtype != np.uint8:
        img = (img / 256).astype(np.uint8)
    return img

CHECK_SIZE = 32
def downscaled_copy(img, size=CHECK_SIZE):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
def is_mostly_black(img):
    return np.mean(img <= BLACK_THRESH) >= BLACK_RATIO

def has_edges(img, edge_thresh=2):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    return np.mean(mag) > edge_thresh
def is_valid_frame(img):
    return (
        np.var(img) > 5 and
        (img.max() - img.min()) > 15 and
        has_edges(img)
    )

# Main preprocessing
def preprocess_frames(in_dir, out_dir):
    startTime = time.time()
    os.makedirs(out_dir, exist_ok=True)
    # Remove stale outputs from previous runs so frame sizes stay consistent.
    for old_name in os.listdir(out_dir):
        if old_name.lower().endswith(".png"):
            old_path = os.path.join(out_dir, old_name)
            if os.path.isfile(old_path):
                os.remove(old_path)
    fnames = sorted(os.listdir(in_dir))

    ref_frame = None
    ref_float = None

    shifts = {}
    for fname in fnames:
        path = os.path.join(in_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if img is None:
            continue
        
        img = to_uint8(img)

        img_small = downscaled_copy(img)
        # img_small = robust_percentile_normalize(img_small)
        if not is_valid_frame(img_small):
            # print("Skipping black frame:", fname)
            continue

        img_small = percentile_normalize(img_small)
        if is_mostly_black(img_small):
            # print("Skipping mostly black frame:", fname)
            continue

        img = percentile_normalize(img)
        img = blur_and_sharpen(img)
        img = quantize_image(img)
        if ref_frame is None:
            padded = pad_image(img)
            ref_frame = img.copy()
            ref_float = ref_frame.astype(np.float32) / 255.0
            aligned = padded

            shifts[fname] = (0.0, 0.0)  # reference frame has no shift
        else:
            aligned, new_ref, new_ref_float, reset, (dx, dy) = adaptive_align(
                ref_frame, ref_float, img
            )
            shifts[fname] = (float(dx), float(dy))
            
            if reset:
                ref_frame = new_ref
                ref_float = new_ref_float

        cv2.imwrite(os.path.join(out_dir, fname), aligned)

    endTime = time.time()
    timeTaken = endTime - startTime
    print("Time taken:", timeTaken, "seconds")

    parent_dir = os.path.dirname(out_dir)
    json_path = os.path.join(parent_dir, "stabilization_shifts.json")

    with open(json_path, "w") as f:
        json.dump(shifts, f, indent=2)

    print("Saved shifts to:", json_path)