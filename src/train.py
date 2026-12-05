"""Train YOLOv8 using an annotated dataset in YOLO format."""
import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

DEFAULT_DATA_YAML = "Robotics-Object-Detection-1/data.yaml"
ROBOFLOW_LAYOUT = ("train/images", "valid/images", "train/labels", "valid/labels")
YOLO_LAYOUT = ("images/train", "images/val", "labels/train", "labels/val")


def _dataset_root(data_path: Path) -> Path:
    return data_path.parent


def _existing_layout(root: Path):
    for layout in (ROBOFLOW_LAYOUT, YOLO_LAYOUT):
        folders = [root / part for part in layout]
        if all(path.is_dir() for path in folders):
            return folders
    return None


def _check_label_coverage(data_path: Path, label_dirs):
    """Warn if label files are missing or any configured class has zero training instances."""
    train_labels = list(label_dirs[0].glob("*.txt"))
    val_labels = list(label_dirs[1].glob("*.txt"))
    if not train_labels or not val_labels:
        raise RuntimeError(
            "No YOLO .txt label files found in training/validation label folders."
        )

    config = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    names = config.get("names") or {}
    if isinstance(names, list):
        names = {idx: name for idx, name in enumerate(names)}

    counts = {int(k): 0 for k in names}
    for label_file in train_labels:
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                cls_id = int(float(parts[0]))
                counts[cls_id] = counts.get(cls_id, 0) + 1

    missing_classes = [names[cid] for cid, cnt in counts.items() if cid in names and cnt == 0]
    if missing_classes:
        print(
            "WARNING: The following classes have 0 training labels and will not be learned: "
            + ", ".join(missing_classes)
        )


def train(data=DEFAULT_DATA_YAML, model_name="yolov8n.pt",
          epochs=50, imgsz=640, batch=2, workers=0):
    data_path = Path(data)
    if not data_path.is_file():
        fallback = Path("dataset/data.yaml")
        if data == DEFAULT_DATA_YAML and fallback.is_file():
            data_path = fallback
        else:
            raise FileNotFoundError(f"Dataset config not found: {data}")

    root = _dataset_root(data_path)
    folders = _existing_layout(root)
    if folders is None:
        raise FileNotFoundError(
            "Dataset folders missing. Expected either Roboflow layout "
            "(train/images, valid/images, train/labels, valid/labels) or "
            "YOLO layout (images/train, images/val, labels/train, labels/val)."
        )

    image_dirs, label_dirs = folders[:2], folders[2:]
    train_images = [p for p in image_dirs[0].glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    val_images = [p for p in image_dirs[1].glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if not train_images or not val_images:
        raise RuntimeError(
            "No training/validation images found. Add images and matching YOLO .txt labels. "
            "See dataset/README_DATASET.md. Training has not started."
        )
    _check_label_coverage(data_path, label_dirs)

    model = YOLO(model_name)
    return model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        pretrained=True,
        project="runs/robotics",
        name="yolov8_custom_dataset_v2",
        exist_ok=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a custom YOLOv8 detector")
    parser.add_argument("--data", default="Robotics-Object-Detection-1/data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0, help="Use 0 on Windows to avoid multiprocessing issues")
    args = parser.parse_args()
    train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.workers)
