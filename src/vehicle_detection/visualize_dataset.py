
from pathlib import Path
import random
import cv2

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/ua_detrac/processed"
OUTPUT = ROOT / "runs/vehicle_detection/label_preview"

CLASSES = ["car", "bus", "van", "others"]
SAMPLES = 8


def visualize():
    images_dir = DATASET / "images/train"
    labels_dir = DATASET / "labels/train"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    images = list(images_dir.glob("*.jpg"))
    random.seed(42)
    samples = random.sample(images, min(SAMPLES, len(images)))

    for image_path in samples:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"

        if label_path.exists():
            for line in label_path.read_text().splitlines():
                values = line.split()

                if len(values) != 5:
                    continue

                class_id = int(values[0])
                cx, cy, w, h = map(float, values[1:])

                height, width = image.shape[:2]

                x1 = int((cx - w / 2) * width)
                y1 = int((cy - h / 2) * height)
                x2 = int((cx + w / 2) * width)
                y2 = int((cy + h / 2) * height)

                cv2.rectangle(
                    image, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                if 0 <= class_id < len(CLASSES):
                    cv2.putText(
                        image,
                        CLASSES[class_id],
                        (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

        cv2.imwrite(str(OUTPUT / image_path.name), image)

    print(f"Created {len(samples)} preview images.")
    print(f"Location: {OUTPUT}")


if __name__ == "__main__":
    visualize()
