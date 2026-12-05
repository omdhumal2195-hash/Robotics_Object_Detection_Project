"""Measure inference speed (FPS) on available CPU/GPU devices."""
import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO

from .detection import PRETRAINED_WEIGHTS


def benchmark(weights="models/best.pt", image="samples/traffic_cones_sample.jpg", iterations=30):
    weights_path = Path(weights)
    if not weights_path.is_file() and weights not in PRETRAINED_WEIGHTS:
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not Path(image).is_file():
        raise FileNotFoundError(f"Benchmark image not found: {image}")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    model_kwargs = {"task": "detect"} if weights_path.suffix.lower() != ".pt" else {}
    model = YOLO(str(weights), **model_kwargs)
    devices = ["cpu"]
    if torch.cuda.is_available() and weights_path.suffix.lower() == ".pt":
        devices.append("0")

    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path.is_file() else None
    rows = []
    for device in devices:
        model.predict(image, device=device, verbose=False)
        start = time.perf_counter()
        for _ in range(iterations):
            model.predict(image, device=device, verbose=False)
        elapsed = time.perf_counter() - start
        rows.append({
            "weights": str(weights),
            "size_mb": size_mb,
            "device": "GPU" if device == "0" else "CPU",
            "iterations": iterations,
            "total_seconds": round(elapsed, 3),
            "fps": round(iterations / elapsed, 2) if elapsed > 0 else 0.0,
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO inference FPS")
    parser.add_argument("--weights", nargs="+", default=["models/best.pt"])
    parser.add_argument("--image", default="samples/traffic_cones_sample.jpg")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    all_rows = []
    for weight_item in args.weights:
        all_rows.extend(benchmark(weight_item, args.image, args.iterations))
    print(json.dumps(all_rows, indent=2))
