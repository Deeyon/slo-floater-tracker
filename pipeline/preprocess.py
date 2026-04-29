import time
import os
import cv2
import numpy as np
import json


# Config
class Config:
    FRAME_SIZE = 512
    PAD = FRAME_SIZE // 2

    MAX_TRANSLATION = FRAME_SIZE // 2
    TRANSLATION_ONLY_THRESHOLD = 15

    MIN_ALIGN_CONFIDENCE = 0.025
    AFFINE_REFINEMENT_MAX_SHIFT = 25
    ECC_CONFIDENCE_THRESHOLD = 0.2

    MAX_SCALE = 1.07
    MAX_SHEAR = 0.08

    BLACK_THRESH = 30
    BLACK_RATIO = 0.35

    DOWNSCALE_FACTOR = 0.5
    QUANT_LEVELS = 8
    CHECK_SIZE = 32


# Normalizer
class Normalizer:
    @staticmethod
    def percentile_normalize(img, low=5, high=99):
        p_low, p_high = np.percentile(img, [low, high])
        if p_high <= p_low:
            return img.astype(np.uint8)
        img = (img - p_low) * 255.0 / (p_high - p_low)
        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def robust_percentile_normalize(img, low=5, high=99, min_mass=0.01):
        hist = np.bincount(img.flatten(), minlength=256)
        cdf = np.cumsum(hist) / hist.sum()

        # mask out rare intensities / outliers
        valid = cdf >= min_mass
        if not np.any(valid):
            return img

        values = np.arange(256)[valid]
        weights = hist[valid]
        expanded = np.repeat(values, weights)

        p_low, p_high = np.percentile(expanded, [low, high])
        if p_high <= p_low:
            return img

        img = (img - p_low) * 255.0 / (p_high - p_low)
        return np.clip(img, 0, 255).astype(np.uint8)


# ImageProcessor  (blur/sharpen + quantize + pad)
class ImageProcessor:
    def __init__(self, quant_levels: int = Config.QUANT_LEVELS):
        self._quant_lut = self._build_quant_lut(quant_levels)

    # Internal helpers
    @staticmethod
    def _build_quant_lut(levels: int) -> np.ndarray:
        step = 256 // levels
        lut = np.arange(256, dtype=np.uint8)
        lut = (lut // step) * step + step // 2
        return lut

    # Public methods
    def blur_and_sharpen(self, img: np.ndarray,
                          unsharp_ksize: int = 7,
                          unsharp_strength: float = 1.5) -> np.ndarray:
        # Remove cellular details while preserving structural edges.
        smoothed = cv2.medianBlur(img, 7)
        smoothed = cv2.ximgproc.guidedFilter(
            guide=img, src=smoothed, radius=8, eps=200
        )
        blurred_coarse = cv2.GaussianBlur(
            smoothed, (unsharp_ksize, unsharp_ksize), 0
        )
        sharpened = cv2.addWeighted(
            smoothed, 1 + unsharp_strength,
            blurred_coarse, -unsharp_strength,
            0
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def quantize(self, img: np.ndarray) -> np.ndarray:
        return cv2.LUT(img, self._quant_lut)

    @staticmethod
    def pad(img: np.ndarray, pad: int = Config.PAD) -> np.ndarray:
        return cv2.copyMakeBorder(
            img,
            pad, pad, pad, pad,
            borderType=cv2.BORDER_CONSTANT,
            value=0
        )

    @staticmethod
    def to_uint8(img: np.ndarray) -> np.ndarray:
        if img.dtype != np.uint8:
            img = (img / 256).astype(np.uint8)
        return img


# FrameValidator
class FrameValidator:
    def __init__(self,
                 check_size: int = Config.CHECK_SIZE,
                 black_thresh: int = Config.BLACK_THRESH,
                 black_ratio: float = Config.BLACK_RATIO):
        self.check_size = check_size
        self.black_thresh = black_thresh
        self.black_ratio = black_ratio

    def downscaled_copy(self, img: np.ndarray) -> np.ndarray:
        s = self.check_size
        return cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)

    def is_mostly_black(self, img: np.ndarray) -> bool:
        return np.mean(img <= self.black_thresh) >= self.black_ratio

    @staticmethod
    def has_edges(img: np.ndarray, edge_thresh: float = 2.0) -> bool:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return float(np.mean(mag)) > edge_thresh

    def is_valid_frame(self, img: np.ndarray) -> bool:
        return (
            np.var(img) > 5
            and (img.max() - img.min()) > 15
            and self.has_edges(img)
        )


# FrameAligner
class FrameAligner:
    def __init__(self,
                 downscale_factor: float = Config.DOWNSCALE_FACTOR,
                 min_align_confidence: float = Config.MIN_ALIGN_CONFIDENCE,
                 affine_refinement_max_shift: float = Config.AFFINE_REFINEMENT_MAX_SHIFT,
                 ecc_confidence_threshold: float = Config.ECC_CONFIDENCE_THRESHOLD,
                 max_scale: float = Config.MAX_SCALE,
                 max_shear: float = Config.MAX_SHEAR):
        self.downscale_factor = downscale_factor
        self.min_align_confidence = min_align_confidence
        self.affine_refinement_max_shift = affine_refinement_max_shift
        self.ecc_confidence_threshold = ecc_confidence_threshold
        self.max_scale = max_scale
        self.max_shear = max_shear

    # Phase-correlation shift estimate
    def estimate_shift(self,
                       ref_float: np.ndarray,
                       img_float: np.ndarray):
        f = self.downscale_factor
        if f != 1.0:
            ref_small = cv2.resize(ref_float, None, fx=f, fy=f,
                                   interpolation=cv2.INTER_AREA)
            img_small = cv2.resize(img_float, None, fx=f, fy=f,
                                   interpolation=cv2.INTER_AREA)
        else:
            ref_small, img_small = ref_float, img_float

        shift, response = cv2.phaseCorrelate(ref_small, img_small)
        dx, dy = shift[0] / f, shift[1] / f
        mag = float(np.sqrt(dx * dx + dy * dy))
        return dx, dy, mag, response

    # ECC affine refinement
    def ecc_refine_affine(self,
                          ref_float: np.ndarray,
                          img_float: np.ndarray):
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            _, warp = cv2.findTransformECC(
                ref_float, img_float, warp,
                cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5),
                gaussFiltSize=3
            )
            return warp
        except cv2.error:
            return None

    def _affine_is_reasonable(self, warp: np.ndarray) -> bool:
        a, b, _ = warp[0]
        c, d, _ = warp[1]
        sx = np.sqrt(a * a + c * c)
        sy = np.sqrt(b * b + d * d)
        shear = abs(a * b + c * d)
        ms = self.max_scale
        if not (1 / ms < sx < ms):
            return False
        if not (1 / ms < sy < ms):
            return False
        if shear > self.max_shear:
            return False
        return True

    # Main adaptive align
    def adaptive_align(self,
                       ref_frame: np.ndarray,
                       ref_float: np.ndarray,
                       img: np.ndarray,
                       pad_fn):
        # Aligns *img* to *ref_frame*.
        img_float = img.astype(np.float32) / 255.0
        dx, dy, mag, response = self.estimate_shift(ref_float, img_float)

        img_p = pad_fn(img)
        H_p, W_p = img_p.shape

        if response < self.min_align_confidence:
            return img_p, img, img_float, True, (0.0, 0.0)

        # Apply translation inside padded canvas
        M_trans = np.float32([[1, 0, -dx], [0, 1, -dy]])
        translated = cv2.warpAffine(
            img_p, M_trans, (W_p, H_p),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # Only refine when motion is small AND confidence is strong
        if (mag < self.affine_refinement_max_shift
                and response > self.ecc_confidence_threshold):
            warp = self.ecc_refine_affine(ref_float, img_float)
            if warp is not None and self._affine_is_reasonable(warp):
                refined = cv2.warpAffine(
                    translated, warp, (W_p, H_p),
                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
                return refined, img, img_float, False, (dx, dy)

        return translated, img, img_float, False, (dx, dy)


# FramePreprocessor  (main class that runs the whole pipeline)
class FramePreprocessor:
    def __init__(self):
        self.normalizer = Normalizer()
        self.processor = ImageProcessor(Config.QUANT_LEVELS)
        self.validator = FrameValidator()
        self.aligner = FrameAligner()

    def run(self, in_dir: str, out_dir: str) -> None:
        start = time.time()
        os.makedirs(out_dir, exist_ok=True)

        # Remove stale outputs so frame sizes stay consistent
        for old_name in os.listdir(out_dir):
            if old_name.lower().endswith(".png"):
                old_path = os.path.join(out_dir, old_name)
                if os.path.isfile(old_path):
                    os.remove(old_path)

        fnames = sorted(os.listdir(in_dir))

        ref_frame = None
        ref_float = None
        shifts: dict = {}

        for fname in fnames:
            path = os.path.join(in_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue

            img = self.processor.to_uint8(img)

            # Quick validity check on a small thumbnail
            img_small = self.validator.downscaled_copy(img)
            if not self.validator.is_valid_frame(img_small):
                continue

            img_small = self.normalizer.percentile_normalize(img_small)
            if self.validator.is_mostly_black(img_small):
                continue

            # Full preprocessing pipeline
            img = self.normalizer.percentile_normalize(img)
            img = self.processor.blur_and_sharpen(img)
            img = self.processor.quantize(img)

            if ref_frame is None:
                # First valid frame becomes the reference
                padded = self.processor.pad(img)
                ref_frame = img.copy()
                ref_float = ref_frame.astype(np.float32) / 255.0
                aligned = padded
                shifts[fname] = (0.0, 0.0)
            else:
                aligned, new_ref, new_ref_float, reset, (dx, dy) = \
                    self.aligner.adaptive_align(
                        ref_frame, ref_float, img,
                        pad_fn=self.processor.pad
                    )
                shifts[fname] = (float(dx), float(dy))

                if reset:
                    ref_frame = new_ref
                    ref_float = new_ref_float

            cv2.imwrite(os.path.join(out_dir, fname), aligned)

        elapsed = time.time() - start
        print("Time taken:", elapsed, "seconds")

        parent_dir = os.path.dirname(out_dir)
        json_path = os.path.join(parent_dir, "stabilization_shifts.json")
        with open(json_path, "w") as f:
            json.dump(shifts, f, indent=2)
        print("Saved shifts to:", json_path)



def preprocess_frames(in_dir: str, out_dir: str) -> None:
    # Convenience wrapper so that run_pipeline.py doesn't need to know about the internal class
    FramePreprocessor().run(in_dir, out_dir)