"""Calibrate focal length using an object of known width at a measured distance."""
import argparse
from src.distance import calibrate_focal_length


def main():
    parser = argparse.ArgumentParser(
        description="Estimate camera focal length in pixels from a calibration measurement"
    )
    parser.add_argument("--distance", type=float, required=True, help="Measured distance in metres")
    parser.add_argument("--width", type=float, required=True, help="Real object width in metres")
    parser.add_argument("--bbox-width", type=float, required=True, help="Object width in image pixels")
    args = parser.parse_args()
    try:
        focal_length = calibrate_focal_length(args.distance, args.width, args.bbox_width)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Estimated focal length: {focal_length:.2f} pixels")
    print("Use this value with main.py --focal-length")


if __name__ == "__main__":
    main()
