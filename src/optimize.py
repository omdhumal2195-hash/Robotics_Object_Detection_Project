"""Export and optionally quantize a YOLOv8 model for edge/CPU inference.

Supports:
1. ONNX export (`<stem>.onnx`) using ONNX Runtime.
2. Dynamic INT8 weight quantization (`<stem>_int8.onnx`) via onnxruntime.quantization
   (reduces model size without requiring a calibration dataset; CPU speedup depends
   on hardware INT8 instruction support such as AVX-512 VNNI or ARM NEON).
Pruning and static calibration-based INT8 quantization are not implemented here.
"""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


def export_onnx(weights="models/best.pt", imgsz=640, quantize="dynamic", output_dir="models"):
    weights_path = Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if imgsz <= 0:
        raise ValueError("imgsz must be positive")
    if quantize not in {"none", "dynamic"}:
        raise ValueError(f"Unsupported quantize mode: {quantize}")

    has_onnxslim = importlib.util.find_spec("onnxslim") is not None
    model = YOLO(str(weights_path))
    exported = model.export(format="onnx", imgsz=imgsz, simplify=has_onnxslim, opset=12)
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise RuntimeError("ONNX export did not produce a file.")

    models_dir = Path(output_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / f"{weights_path.stem}.onnx"
    if exported_path.resolve() != target.resolve():
        shutil.copy2(exported_path, target)

    pt_size_mb = weights_path.stat().st_size / (1024 * 1024)
    onnx_size_mb = target.stat().st_size / (1024 * 1024)
    result = {
        "source_weights": str(weights_path),
        "source_size_mb": round(pt_size_mb, 2),
        "onnx_path": str(target),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "format": "onnx",
    }

    if quantize == "dynamic":
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError as exc:
            raise ImportError(
                "Dynamic INT8 quantization requires onnxruntime. Install with: pip install onnxruntime"
            ) from exc

        int8_target = models_dir / f"{weights_path.stem}_int8.onnx"
        quantize_dynamic(
            model_input=str(target),
            model_output=str(int8_target),
            weight_type=QuantType.QUInt8,
        )
        int8_size_mb = int8_target.stat().st_size / (1024 * 1024)
        result["quantize"] = "dynamic_uint8"
        result["int8_onnx_path"] = str(int8_target)
        result["int8_size_mb"] = round(int8_size_mb, 2)
    else:
        result["quantize"] = "none"

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX and optional dynamic INT8")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--quantize",
        choices=["none", "dynamic"],
        default="dynamic",
        help="Quantization mode for exported ONNX (default: dynamic)",
    )
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()
    print(json.dumps(export_onnx(args.weights, args.imgsz, args.quantize, args.output_dir), indent=2))
