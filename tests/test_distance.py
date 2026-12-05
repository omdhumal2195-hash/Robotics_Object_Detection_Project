"""Unit tests for the pinhole distance formula. No GPU or model weights required."""
import unittest
from src.distance import calibrate_focal_length, estimate_distance, estimate_from_bbox


class DistanceTests(unittest.TestCase):
    def test_known_geometry(self):
        # 0.30 m object, 800 px focal length, 80 px box => 3.0 m
        self.assertAlmostEqual(estimate_distance(80.0, 800.0, 0.30), 3.0)

    def test_from_bbox_uses_width(self):
        distance = estimate_from_bbox(10, 20, 90, 200, 800.0, 0.30)
        self.assertAlmostEqual(distance, 3.0)

    def test_invalid_inputs_return_none(self):
        self.assertIsNone(estimate_distance(0, 800, 0.3))
        self.assertIsNone(estimate_distance(80, 0, 0.3))
        self.assertIsNone(estimate_distance(80, 800, 0))

    def test_calibration_roundtrip(self):
        focal = calibrate_focal_length(distance_m=3.0, real_width_m=0.30, bbox_width_px=80.0)
        self.assertAlmostEqual(focal, 800.0)
        self.assertAlmostEqual(estimate_distance(80.0, focal, 0.30), 3.0)

    def test_calibration_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            calibrate_focal_length(0, 0.3, 80)


if __name__ == "__main__":
    unittest.main()
