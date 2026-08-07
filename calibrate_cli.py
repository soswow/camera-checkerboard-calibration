#!/usr/bin/env python3
"""CLI wrapper for checkerboard camera calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from calibrate import calibrate_from_folder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate camera intrinsics from a folder of checkerboard images. "
            "--cols and --rows are INNER corner counts (squares minus one)."
        )
    )
    parser.add_argument(
        "images",
        type=Path,
        help="Folder with calibration images (e.g. input/set1)",
    )
    parser.add_argument(
        "--cols",
        type=int,
        required=True,
        help="Inner corners along board width (e.g. 6 for 7 squares)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        required=True,
        help="Inner corners along board height (e.g. 9 for 10 squares)",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        required=True,
        help="Physical size of one square (same unit for all images, e.g. 25 for 25mm)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/intrinsics.json"),
        help="Where to write JSON intrinsics (default: output/intrinsics.json)",
    )
    parser.add_argument(
        "--export-ros-yaml",
        type=Path,
        default=None,
        help=(
            "Also write OpenCV/ROS camera_info YAML (K, D, R, P) to this path"
        ),
    )
    parser.add_argument(
        "--camera-name",
        type=str,
        default="camera",
        help="camera_name field for ROS YAML (default: camera)",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional folder for images with detected corners drawn",
    )
    parser.add_argument(
        "--detect-scale",
        type=float,
        default=0.35,
        help="Downscale factor for corner detection on large photos (default: 0.35)",
    )
    parser.add_argument(
        "--model",
        choices=("simple", "full", "k1"),
        default="simple",
        help=(
            "Distortion model: simple=k1,k2 only (default, stabler corners), "
            "full=k1..k3+tangential, k1=radial k1 only"
        ),
    )
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help=(
            "Fit on all detections, drop high-residual / hard close-tilt outliers "
            "while keeping pose diversity, then refit"
        ),
    )
    parser.add_argument(
        "--auto-select-max-keep",
        type=int,
        default=None,
        help="Optional cap on views kept after auto-select (default: keep all inliers)",
    )
    parser.add_argument(
        "--auto-select-error-factor",
        type=float,
        default=1.5,
        help="Reject views with mean error > factor * initial RMS (default: 1.5)",
    )
    parser.add_argument(
        "--auto-select-error-floor",
        type=float,
        default=2.0,
        help="Minimum error threshold in px for outlier rejection (default: 2.0)",
    )
    return parser


def format_report(result) -> str:
    dist = result.distortion_coefficients
    width, height = result.image_size
    # Geometric image center in the same pixel frame as OpenCV cx/cy
    # (origin at top-left, x→right, y→down).
    center_x = width / 2.0
    center_y = height / 2.0
    offset_x = result.cx - center_x
    offset_y = result.cy - center_y

    lines = [
        "Camera calibration complete",
        f"  Images used:     {len(result.used_images)} / "
        f"{len(result.used_images) + len(result.failed_images)}",
        f"  Image size:      {result.image_size[0]} x {result.image_size[1]}",
        f"  Pattern:         {result.pattern_size[0]} x {result.pattern_size[1]} "
        f"inner corners, square={result.square_size}",
        f"  Distortion model:{result.distortion_model}",
        f"  RMS error:       {result.rms_reprojection_error:.4f} px  (Brown–Conrady)",
    ]
    if result.fitzgibbon_rms_reprojection_error is not None:
        lines.append(
            f"  RMS error:       {result.fitzgibbon_rms_reprojection_error:.4f} px  "
            "(Fitzgibbon λ only)"
        )
    if result.initial_rms_reprojection_error is not None:
        lines.append(
            f"  Initial RMS:     {result.initial_rms_reprojection_error:.4f} px "
            "(before auto-select)"
        )
    if result.auto_select_rejected:
        lines.append(
            f"  Auto-select:     dropped {len(result.auto_select_rejected)}, "
            f"kept {len(result.used_images)} "
            f"(threshold {result.auto_select_threshold_px:.2f} px)"
        )
    if result.rotated_images:
        lines.append(
            f"  Auto-rotated:    {len(result.rotated_images)} "
            "(portrait/landscape → common orientation)"
        )
    lines.extend(
        [
            "",
            "Intrinsics (camera matrix K):",
            f"  fx = {result.fx:.4f}",
            f"  fy = {result.fy:.4f}",
            f"  cx = {result.cx:.4f} ({offset_x:+.2f} from center {center_x:.1f})",
            f"  cy = {result.cy:.4f} ({offset_y:+.2f} from center {center_y:.1f})",
            "",
            "Field of view (pinhole, from K):",
            f"  HFOV = {result.hfov_deg:.2f}°",
            f"  VFOV = {result.vfov_deg:.2f}°",
            f"  DFOV = {result.dfov_deg:.2f}°",
            f"  35mm equiv. = {result.focal_length_35mm_equiv:.1f} mm",
            "",
            "Distortion coefficients [k1, k2, p1, p2, k3, ...] (Brown–Conrady):",
            "  " + ", ".join(f"{value:.6f}" for value in dist),
        ]
    )
    if result.fitzgibbon_lambda is not None:
        lines.extend(
            [
                "",
                "Fitzgibbon division model (1-parameter, alongside Brown–Conrady):",
                f"  λ = {result.fitzgibbon_lambda:.8f}",
                f"  RMS (λ only) = {result.fitzgibbon_rms_reprojection_error:.4f} px",
                "  model: x_d = x_u / (1 + λ r_u²)  (normalized camera plane)",
            ]
        )
    if result.auto_select_rejected:
        lines.append("")
        lines.append(f"Auto-select rejected ({len(result.auto_select_rejected)}):")
        for name in result.auto_select_rejected:
            lines.append(f"  - {name}")
    detect_failed = [
        name
        for name in result.failed_images
        if not result.auto_select_rejected or name not in result.auto_select_rejected
    ]
    if detect_failed:
        lines.append("")
        lines.append(f"Failed detection ({len(detect_failed)}):")
        for name in detect_failed:
            lines.append(f"  - {name}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.images.is_dir():
        parser.error(f"Not a directory: {args.images}")
    if args.cols < 2 or args.rows < 2:
        parser.error("--cols and --rows must be at least 2 (inner corners)")
    if args.square_size <= 0:
        parser.error("--square-size must be positive")
    if args.auto_select_max_keep is not None and args.auto_select_max_keep < 3:
        parser.error("--auto-select-max-keep must be at least 3")

    try:
        result = calibrate_from_folder(
            folder=args.images,
            cols=args.cols,
            rows=args.rows,
            square_size=args.square_size,
            detect_scale=args.detect_scale,
            preview_dir=args.preview_dir,
            distortion_model=args.model,
            auto_select=args.auto_select,
            auto_select_max_keep=args.auto_select_max_keep,
            auto_select_error_factor=args.auto_select_error_factor,
            auto_select_error_floor=args.auto_select_error_floor,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    result.save_json(args.output)
    print(format_report(result))
    print(f"\nWrote {args.output}")
    if args.export_ros_yaml is not None:
        result.save_ros_yaml(args.export_ros_yaml, camera_name=args.camera_name)
        print(f"Wrote {args.export_ros_yaml} (ROS/OpenCV YAML)")
    if args.preview_dir is not None:
        print(f"Wrote corner previews to {args.preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
