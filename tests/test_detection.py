"""Unit tests for detection helpers, label rendering, and module validation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.benchmark import benchmark
from src.detection import TARGET_ALIASES, _draw_label, resolve_weights
from src.optimize import export_onnx
from src.train import train


class DetectionAndPipelineTests(unittest.TestCase):
    def test_target_aliases(self):
        self.assertEqual(TARGET_ALIASES["cone"], "cone")
        self.assertEqual(TARGET_ALIASES["traffic_cone"], "cone")
        self.assertEqual(TARGET_ALIASES["barrier"], "barrier")
        self.assertEqual(TARGET_ALIASES["road_barrier"], "barrier")
        self.assertEqual(TARGET_ALIASES["stop_sign"], "stop sign")
        self.assertEqual(TARGET_ALIASES["stop sign"], "stop sign")

    def test_resolve_weights_rejects_missing_path(self):
        with self.assertRaises(FileNotFoundError):
            resolve_weights("nonexistent_dir/missing.pt")

    def test_resolve_weights_accepts_pretrained_name(self):
        self.assertEqual(resolve_weights("yolov8n.pt"), "yolov8n.pt")

    def test_draw_label_clamps_to_image_bounds(self):
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        # Near right and top edges should not raise or clip out of bounds
        _draw_label(img, 115, 2, "Cone 0.99 | 12.3m*", (0, 140, 255))
        self.assertEqual(img.shape, (100, 120, 3))
        self.assertTrue(np.any(img > 0))

    def test_train_rejects_explicit_missing_data_yaml(self):
        with self.assertRaises(FileNotFoundError):
            train(data="does_not_exist/data.yaml")

    def test_train_rejects_empty_dataset_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images/train").mkdir(parents=True)
            (root / "images/val").mkdir(parents=True)
            (root / "labels/train").mkdir(parents=True)
            (root / "labels/val").mkdir(parents=True)
            yaml_path = root / "data.yaml"
            yaml_path.write_text("nc: 3\nnames:\n  0: barrier\n  1: cone\n  2: stop_sign\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                train(data=str(yaml_path))

    def test_optimize_rejects_missing_weights(self):
        with self.assertRaises(FileNotFoundError):
            export_onnx(weights="missing_weights.pt")

    def test_benchmark_rejects_invalid_inputs(self):
        with self.assertRaises(FileNotFoundError):
            benchmark(weights="missing_weights.pt")
        with self.assertRaises(FileNotFoundError):
            benchmark(weights="models/best.pt", image="missing_image.jpg")
        with self.assertRaises(ValueError):
            benchmark(weights="models/best.pt", image="samples/traffic_cones_sample.jpg", iterations=0)


if __name__ == "__main__":
    unittest.main()
