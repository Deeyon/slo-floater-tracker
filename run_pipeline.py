import argparse
import os

from eval_masks import evaluate_masks
from pipeline.extract import extract_slo
from pipeline.preprocess import preprocess_frames
from pipeline.tracking import apply_tracking
from pipeline.temporal_bg_sub import temporal_bg_subtraction

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the SLO floater detection pipeline."
    )

    # Input files
    parser.add_argument(
        "--slo_h5",
        type=str,
        default="data/raw/SLOstreamfile.h5",
        help="Path to the SLO stream .h5 file (default: data/raw/SLOstreamfile.h5)",
    )
    parser.add_argument(
        "--tracking_h5",
        type=str,
        default=None,
        help="Path to the Tracking .h5 file. If provided, tracking overlay is applied.",
    )

    # Output directories
    parser.add_argument(
        "--extracted_frames_dir",
        type=str,
        default="data/extracted/frames",
        help="Directory for extracted SLO frames (default: data/extracted/frames)",
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        default="data/extracted/metadata.csv",
        help="Path for extracted metadata CSV (default: data/extracted/metadata.csv)",
    )
    parser.add_argument(
        "--preprocessed_frames_dir",
        type=str,
        default="data/preprocessed/frames",
        help="Directory for preprocessed frames (default: data/preprocessed/frames)",
    )
    parser.add_argument(
        "--bg_sub_output_dir",
        type=str,
        default="data/temporal_bg_sub_output",
        help="Directory for background subtraction masks (default: data/temporal_bg_sub_output)",
    )
    parser.add_argument(
        "--tracked_frames_dir",
        type=str,
        default="data/tracked/frames",
        help="Directory for tracked overlay frames (default: data/tracked/frames)",
    )
    parser.add_argument(
        "--eval_out_csv",
        type=str,
        default="data/eval/mask_metrics.csv",
        help="Path for per-frame mask evaluation metrics (default: data/eval/mask_metrics.csv)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: Extract SLO frames and metadata from .h5
    print(f"[1/3] Extracting frames from {args.slo_h5} ...")
    extract_slo(
        args.slo_h5,
        args.extracted_frames_dir,
        args.metadata_csv,
    )

    # Step 2: Preprocess (normalize, stabilize, denoise)
    print(f"[2/3] Preprocessing frames ...")
    preprocess_frames(
        args.extracted_frames_dir,
        args.preprocessed_frames_dir,
    )

    # Step 3: Temporal background subtraction
    # print(f"[3/3] Running temporal background subtraction ...")
    # temporal_bg_subtraction(
    #     args.preprocessed_frames_dir,
    #     args.bg_sub_output_dir,
    # )

    # Optional: Apply tracking overlay if tracking .h5 is provided
    if args.tracking_h5 is not None:
        print(f"[+] Applying tracking overlay from {args.tracking_h5} ...")
        apply_tracking(
            args.tracking_h5,
            args.metadata_csv,
            args.preprocessed_frames_dir,
            args.tracked_frames_dir,
        )

        print("[+] Evaluating predicted masks ...")
        metrics = evaluate_masks(
            tracking_h5=args.tracking_h5,
            metadata_csv=args.metadata_csv,
            pred_dir=args.bg_sub_output_dir,
            out_csv=args.eval_out_csv,
        )
        print(f"[=] Frames evaluated: {metrics['frames_evaluated']}/{metrics['frames_total']}")
        print(f"[=] Mean IoU: {metrics['mean_iou']:.4f}")
        print(f"[=] Mean Dice: {metrics['mean_dice']:.4f}")
        print(f"[=] Wrote metrics: {metrics['out_csv']}")

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
