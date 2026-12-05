"""YOLO object detection, distance estimation and annotated output."""
from pathlib import Path
import cv2
from ultralytics import YOLO
from .distance import DEFAULT_OBJECT_WIDTHS_M, estimate_from_bbox

# Class aliases accepted from custom datasets / pretrained COCO models.
TARGET_ALIASES = {
    "cone": "cone",
    "traffic cone": "cone",
    "traffic_cone": "cone",
    "barrier": "barrier",
    "road barrier": "barrier",
    "road_barrier": "barrier",
    "stop sign": "stop sign",
    "stop_sign": "stop sign",
    "stopsign": "stop sign",
}

CLASS_COLORS = {
    "cone": (0, 140, 255),
    "barrier": (36, 180, 80),
    "stop sign": (0, 0, 220),
}

CUSTOM_WEIGHT_CANDIDATES = [
    Path("models/best.pt"),
    Path("runs/detect/runs/robotics/yolov8_custom/weights/best.pt"),
    Path("runs/robotics/yolov8_custom/weights/best.pt"),
    Path("runs/robotics/object_detection/weights/best.pt"),
]
PRETRAINED_WEIGHTS = {"yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"}


def resolve_weights(weights=None):
    """Use an explicit path, otherwise the first existing custom checkpoint."""
    if weights:
        path = Path(weights)
        if path.is_file():
            return str(path)
        if path.name in PRETRAINED_WEIGHTS:
            return path.name
        raise FileNotFoundError(f"Weights not found: {weights}")
    for candidate in CUSTOM_WEIGHT_CANDIDATES:
        if candidate.is_file():
            return str(candidate)
    return "yolov8n.pt"


def _draw_label(image, x, y, text, color):
    img_h, img_w = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.5, 1
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
    box_w = text_w + 6
    box_h = text_h + 6

    x1 = max(0, min(x, img_w - box_w - 1))
    x2 = min(img_w - 1, x1 + box_w)
    # Place label above the box if space permits, otherwise inside the top edge.
    y1 = y - box_h - 2 if y - box_h - 2 >= 0 else max(0, y)
    y2 = min(img_h - 1, y1 + box_h)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    cv2.putText(image, text, (x1 + 3, y2 - 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


class RoboticsDetector:
    def __init__(self, weights=None, confidence=0.25,
                 focal_length_px=800.0, object_widths=None, agnostic_nms=True):
        resolved = resolve_weights(weights)
        self.weights = resolved
        model_kwargs = {"task": "detect"} if Path(resolved).suffix.lower() != ".pt" else {}
        self.model = YOLO(resolved, **model_kwargs)
        self.confidence = confidence
        self.focal_length_px = focal_length_px
        self.object_widths = object_widths or DEFAULT_OBJECT_WIDTHS_M
        self.agnostic_nms = agnostic_nms

    def predict(self, image_path, output_path="outputs/result.jpg"):
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image_h, image_w = image.shape[:2]
        image_area = float(image_h * image_w)

        results = self.model.predict(
            image, conf=self.confidence, agnostic_nms=self.agnostic_nms, verbose=False
        )
        result = results[0]
        names = result.names or {}
        detections = []
        seen_model_classes = set()

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                raw_name = str(names.get(cls_id, cls_id)).strip().lower()
                seen_model_classes.add(raw_name)
                name = TARGET_ALIASES.get(raw_name)
                if name is None:
                    continue

                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                box_w = max(0.0, x2 - x1)
                box_h = max(0.0, y2 - y1)
                box_area = box_w * box_h
                # Ignore degenerate boxes and near-full-frame false positives.
                if box_w < 2 or box_h < 2 or box_area > 0.92 * image_area:
                    continue

                confidence = float(box.conf.item())
                real_width = self.object_widths.get(name)
                distance = None
                if real_width is not None:
                    distance = estimate_from_bbox(
                        x1, y1, x2, y2, self.focal_length_px, real_width
                    )

                label = f"{name.title()} {confidence:.2f}"
                if distance is not None:
                    label += f" | {distance:.1f}m*"
                color = CLASS_COLORS.get(name, (0, 200, 255))
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                _draw_label(image, max(0, int(x1)), max(0, int(y1)), label, color)
                detections.append({
                    "class": name,
                    "confidence": round(confidence, 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "distance_m_estimate": round(distance, 2) if distance is not None else None,
                })

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), image):
            raise RuntimeError(f"Could not save output image: {output}")

        if not detections:
            model_classes = seen_model_classes or {str(v).lower() for v in names.values()}
            print("WARNING: No target objects were detected.")
            print("Loaded model classes: " + ", ".join(sorted(model_classes)))
            print(f"Weights used: {self.weights}")
            if Path(self.weights).name in PRETRAINED_WEIGHTS:
                print("COCO-pretrained weights can detect stop signs, but not traffic cones or road barriers.")
                print("Use the custom trained weights, or train with Robotics-Object-Detection-1/data.yaml.")
            else:
                print(f"Try lowering --confidence (current: {self.confidence}) or verify the image contains trained classes.")
        return detections, str(output)
