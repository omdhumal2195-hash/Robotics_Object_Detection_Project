
"""Run robotics object detection on an image.

Examples:
  python main.py --source samples/traffic_cones_sample.jpg
  python main.py --source samples/traffic_cones_sample.jpg --weights models/best.pt
"""
import argparse
import json
from pathlib import Path

from src.detection import RoboticsDetector


def main():
    parser = argparse.ArgumentParser(description="Detect cones, barriers and stop signs")
    parser.add_argument("--source", required=True, help="Input image path")
    parser.add_argument(
        "--weights",
        default=None,
        help="YOLO weights (.pt or .onnx). Default: models/best.pt if present, else yolov8n.pt",
    )
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence (0-1)")
    parser.add_argument("--focal-length", type=float, default=3161.11,
                        help="Calibrated focal length in pixels")
    parser.add_argument("--output", default="outputs/result.jpg", help="Output image path")
    args = parser.parse_args()

    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    if args.focal_length <= 0:
        parser.error("--focal-length must be positive")
    if not Path(args.source).is_file():
        parser.error(f"Input image not found: {args.source}")

    try:
        detector = RoboticsDetector(
            weights=args.weights,
            confidence=args.confidence,
            focal_length_px=args.focal_length,
        )
        detections, output = detector.predict(args.source, args.output)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Weights: {detector.weights}")
    print("\nDetection results:")
    print(json.dumps(detections, indent=2))
    print(f"\nObjects detected: {len(detections)}")
    print(f"Annotated image saved to: {output}")
    print("*Distance is an estimate; calibrate the camera and object dimensions for meaningful values.")


if __name__ == "__main__":
    main()
