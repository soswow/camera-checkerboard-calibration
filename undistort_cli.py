#!/usr/bin/env python3
"""CLI wrapper for undistorting images with saved calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from calibrate.undistort import load_calibration, undistort_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Undistort an image or a folder of images using intrinsics.json "
            "from calibrate_cli."
        )
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Image file or folder of images to undistort",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("output/intrinsics.json"),
        help="Path to intrinsics JSON (default: output/intrinsics.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output file (for one image) or output folder (for a folder)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help=(
            "Free-scaling parameter for the new camera matrix: "
            "0=crop black borders (default), 1=keep all pixels"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.calibration.is_file():
        parser.error(f"Calibration file not found: {args.calibration}")
    if not (0.0 <= args.alpha <= 1.0):
        parser.error("--alpha must be between 0 and 1")
    if not args.source.exists():
        parser.error(f"Source not found: {args.source}")

    try:
        calibration = load_calibration(args.calibration)
        result = undistort_path(
            source=args.source,
            calibration=calibration,
            output=args.output,
            alpha=args.alpha,
        )
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Undistorted {len(result.written)} image(s)")
    for path in result.written:
        print(f"  {path}")
    if result.failed:
        print(f"Failed ({len(result.failed)}):")
        for name in result.failed:
            print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
