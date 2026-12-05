
from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "dataset" / "images"
LABEL_DIR = ROOT / "dataset" / "labels"
OUTPUT_DIR = ROOT / "runs" / "dataset_audit"

CLASSES = {
    0: "barrier",
    1: "cone",
    2: "stop_sign"
}

THUMB_W = 320
THUMB_H = 240
PER_SHEET = 60


def audit_split(split):
    image_folder = IMAGE_DIR / split
    label_folder = LABEL_DIR / split

    if not image_folder.exists():
        return

    grouped = {i: [] for i in CLASSES}
    missing_labels = []
    invalid_labels = []

    for img_path in image_folder.iterdir():
        if img_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            continue

        label_path = label_folder / (img_path.stem + ".txt")

        if not label_path.exists():
            missing_labels.append(img_path.name)
            continue

        try:
            with Image.open(img_path) as im:
                width, height = im.size

            found_classes = set()

            for line in label_path.read_text().splitlines():
                parts = line.split()

                if len(parts) != 5:
                    invalid_labels.append(img_path.name)
                    continue

                cls = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])

                if cls not in CLASSES or not (
                    0 <= x <= 1 and 0 <= y <= 1
                    and 0 < w <= 1 and 0 < h <= 1
                    and x - w/2 >= 0 and x + w/2 <= 1
                    and y - h/2 >= 0 and y + h/2 <= 1
                ):
                    invalid_labels.append(img_path.name)
                    continue

                found_classes.add(cls)

            for cls in found_classes:
                grouped[cls].append(img_path)

        except Exception as error:
            print("Error:", img_path.name, error)

    print(f"\n--- {split.upper()} ---")
    print("Images without label:", len(missing_labels))
    print("Invalid label entries:", len(invalid_labels))

    for cls, name in CLASSES.items():
        files = grouped[cls]
        print(f"{name}: {len(files)} images")

        for page in range(math.ceil(len(files) / PER_SHEET)):
            batch = files[
                page * PER_SHEET:(page + 1) * PER_SHEET
            ]

            cols = 3
            rows = math.ceil(len(batch) / cols)

            sheet = Image.new(
                "RGB",
                (cols * THUMB_W, rows * (THUMB_H + 25)),
                "white"
            )
            draw = ImageDraw.Draw(sheet)

            for index, path in enumerate(batch):
                with Image.open(path) as original:
                    im = original.convert("RGB")
                    original_w, original_h = im.size

                    scale = min(
                        (THUMB_W - 10) / original_w,
                        (THUMB_H - 10) / original_h
                    )
                    new_size = (
                        int(original_w * scale),
                        int(original_h * scale)
                    )
                    im = im.resize(new_size)

                label_path = label_folder / (path.stem + ".txt")
                x_offset = (index % cols) * THUMB_W
                y_offset = (index // cols) * (THUMB_H + 25)

                sheet.paste(im, (x_offset, y_offset + 20))

                draw.text(
                    (x_offset + 3, y_offset + 3),
                    path.name[:42],
                    fill="black"
                )

                for line in label_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue

                    box_cls = int(float(parts[0]))
                    if box_cls != cls:
                        continue

                    x, y, w, h = map(float, parts[1:])
                    left = x_offset + (x - w/2) * new_size[0]
                    top = y_offset + 20 + (y - h/2) * new_size[1]
                    right = x_offset + (x + w/2) * new_size[0]
                    bottom = y_offset + 20 + (y + h/2) * new_size[1]

                    draw.rectangle(
                        (left, top, right, bottom),
                        outline="red",
                        width=2
                    )

            out = OUTPUT_DIR / split
            out.mkdir(parents=True, exist_ok=True)

            sheet.save(
                out / f"{name}_page_{page + 1}.jpg",
                quality=90
            )

    print("Audit sheets saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    for split_name in ["train", "val", "test"]:
        audit_split(split_name)

    print("\nDataset audit completed.")
