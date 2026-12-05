
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent
LABEL_DIR = ROOT / "dataset" / "labels"

reasons = {}
examples = []

for split in ["train", "val", "test"]:
    folder = LABEL_DIR / split

    for file in folder.glob("*.txt"):
        for line_no, line in enumerate(
            file.read_text().splitlines(), start=1
        ):
            parts = line.split()
            reason = None

            try:
                if len(parts) != 5:
                    reason = "Wrong number of values"
                else:
                    cls = float(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if not all(map(math.isfinite, [cls, x, y, w, h])):
                        reason = "Non-finite value"
                    elif not cls.is_integer() or int(cls) not in [0, 1, 2]:
                        reason = "Invalid class ID"
                    elif not (0 <= x <= 1 and 0 <= y <= 1):
                        reason = "Center outside image"
                    elif not (0 < w <= 1 and 0 < h <= 1):
                        reason = "Invalid width or height"
                    elif (
                       x - w/2 < -0.00001
                       or x + w/2 > 1.00001
                       or y - h/2 < -0.00001
                       or y + h/2 > 1.00001
                    ):
                        reason = "Bounding box outside image"

            except ValueError:
                reason = "Non-numeric value"

            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1

                if len(examples) < 20:
                    examples.append(
                        (split, file.name, line_no, reason, line)
                    )

print("\n--- INVALID LABEL REASONS ---")
for reason, count in reasons.items():
    print(reason, ":", count)

print("\n--- FIRST 20 INVALID EXAMPLES ---")
for item in examples:
    print(item)
