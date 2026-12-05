"""Monocular distance estimation using known real-world object width.

Pinhole-camera similar-triangles formula:

    distance_m = (known_width_m * focal_length_px) / bounding_box_width_px

focal_length_px is the camera focal length expressed in pixels:
    f_px = (focal_length_mm / sensor_width_mm) * image_width_px
or from one calibration image:
    f_px = (bbox_width_px * measured_distance_m) / real_width_m

Assumptions and limitations:
- Object real widths below are typical catalog sizes, not measured on-site.
- The object is assumed to face the camera (little yaw/pitch).
- Bounding-box width is used as the projected object width.
- Monocular estimates are approximate; calibrate before robotics use.
"""
from typing import Optional

# Typical real-world widths used when a measured value is not available.
# cone: common 28-inch traffic cone base ~0.30 m
# barrier: short plastic road barrier section ~1.00 m
# stop sign: US 30-inch (0.76 m) octagon width ~0.75 m
DEFAULT_OBJECT_WIDTHS_M = {
    "cone": 0.30,
    "barrier": 1.00,
    "stop sign": 0.75,
}


def estimate_distance(
    bbox_width_px: float,
    focal_length_px: float,
    real_width_m: float,
) -> Optional[float]:
    if bbox_width_px <= 0 or focal_length_px <= 0 or real_width_m <= 0:
        return None
    return (real_width_m * focal_length_px) / bbox_width_px


def estimate_from_bbox(x1, y1, x2, y2, focal_length_px, real_width_m):
    width_px = max(0.0, float(x2) - float(x1))
    return estimate_distance(width_px, focal_length_px, real_width_m)


def calibrate_focal_length(distance_m: float, real_width_m: float, bbox_width_px: float) -> float:
    """Calculate focal length in pixels from one known-distance calibration image."""
    if distance_m <= 0 or real_width_m <= 0 or bbox_width_px <= 0:
        raise ValueError("Calibration values must all be positive.")
    return (bbox_width_px * distance_m) / real_width_m
