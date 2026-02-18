import os
import cv2
import numpy as np

# Config

FRAME_SIZE = 512
PAD = FRAME_SIZE//4

# for huge motion, we just reset the reference frame instead of trying to align
MAX_TRANSLATION = 120 + 40
TRANSLATION_ONLY_THRESHOLD = 15

MIN_ALIGN_CONFIDENCE = 0.05 - 0.025
AFFINE_REFINEMENT_MAX_SHIFT = 40

MAX_SCALE = 1.07
MAX_SHEAR = 0.08

BLACK_THRESH = 10
BLACK_RATIO = 0.3


# Normalization

def percentile_normalize(img, low=5, high=99):
    p_low, p_high = np.percentile(img, [low, high])
    if p_high <= p_low:
        return img.astype(np.uint8)
    img = (img - p_low) * 255.0 / (p_high - p_low)
    return np.clip(img, 0, 255).astype(np.uint8)



# Padding utilities

def pad_image(img, pad=PAD):
    return cv2.copyMakeBorder(
        img,
        pad, pad, pad, pad,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )

def crop_image(img, center, size=FRAME_SIZE): # not used rn
    x, y = center
    h, w = img.shape[:2]
    half = size // 2

    x1 = max(0, x - half)
    y1 = max(0, y - half)
    x2 = min(w, x + half)
    y2 = min(h, y + half)

    return img[y1:y2, x1:x2]



# Stabilize frames

def estimate_shift(ref, img):
    shift, response = cv2.phaseCorrelate(
        np.float32(ref),
        np.float32(img)
    )
    dx, dy = shift
    mag = np.sqrt(dx * dx + dy * dy)
    return dx, dy, mag, response

def ecc_refine_affine(ref, img):
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            ref.astype(np.float32) / 255.0,
            img.astype(np.float32) / 255.0,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6),
            gaussFiltSize=5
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

def adaptive_align(ref, img):
    ref_p = pad_image(ref)
    img_p = pad_image(img)
    H, W = img_p.shape

    dx, dy, mag, response = estimate_shift(ref_p, img_p)

    # lowconfidence -> reset
    if response < MIN_ALIGN_CONFIDENCE:
        return img_p, True

    # apply translation
    M_trans = np.float32([
        [1, 0, -dx],
        [0, 1, -dy]
    ])

    translated = cv2.warpAffine(
        img_p,
        M_trans,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Small motion -> affine refinement
    if mag < AFFINE_REFINEMENT_MAX_SHIFT:
        warp = ecc_refine_affine(ref, img)
        if warp is not None and affine_is_reasonable(warp):
            refined = cv2.warpAffine(
                translated,
                warp,
                (W, H),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
            return refined, False

    return translated, False



# Denoising

def denoising(img):
    img_g = cv2.GaussianBlur(img, (3, 3), 0)

    img_b = cv2.bilateralFilter(
        img_g,
        d=5,
        sigmaColor=20,
        sigmaSpace=20
    )

    low = cv2.GaussianBlur(img_b, (0, 0), sigmaX=1.0)
    high = img_b.astype(np.float32) - low.astype(np.float32)

    img_out = img_b.astype(np.float32) - 0.85 * high
    return np.clip(img_out, 0, 255).astype(np.uint8)



# Reject mostly black frames

def is_mostly_black(img):
    return np.mean(img <= BLACK_THRESH) >= BLACK_RATIO



# Main preprocessing

def preprocess_frames(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fnames = sorted(os.listdir(in_dir))
    # maxcount = len(fnames)
    # count = 0

    ref_frame = None

    for fname in fnames:
        path = os.path.join(in_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if img is None:
            continue

        img = percentile_normalize(img)

        if is_mostly_black(img):
            continue

        if ref_frame is None:
            aligned = pad_image(img)
            ref_frame = img.copy()
        else:
            aligned, reset = adaptive_align(ref_frame, img)
            if reset:
                ref_frame = img.copy()

        aligned = denoising(aligned)

        cv2.imwrite(os.path.join(out_dir, fname), aligned)

        # count += 1
        # if count >= maxcount:
        #     print(f"Preprocessed {count} frames")
        #     break


preprocess_frames(
    "data/extracted/frames",
    "data/preprocessed/frames"
)
