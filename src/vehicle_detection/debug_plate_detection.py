
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

VEHICLE_MODEL = ROOT / "yolo11n.pt"
PLATE_MODEL = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"

INPUT_DIR = ROOT / "data/vehicle_test"
OUTPUT_DIR = ROOT / "runs/vehicle_detection/plate_debug"

VEHICLE_CLASSES = [2, 3, 5, 7]
MAX_SAMPLES = 20


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    vehicle_model = YOLO(str(VEHICLE_MODEL))
    plate_model = YOLO(str(PLATE_MODEL))

    candidates = []

    print("Collecting vehicle crops...")

    for image_path in sorted(INPUT_DIR.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        results = vehicle_model.predict(
            image,
            imgsz=640,
            conf=0.25,
            classes=VEHICLE_CLASSES,
            verbose=False
        )

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1], x2)
            y2 = min(image.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]

            area = crop.shape[0] * crop.shape[1]
            candidates.append((area, image_path.stem, crop.copy()))

    # Inspect the 20 largest vehicle crops first
    candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = candidates[:MAX_SAMPLES]

    print(f"\nInspecting {len(candidates)} vehicle crops...")

    for index, (area, image_name, crop) in enumerate(candidates):
        height, width = crop.shape[:2]

        result = plate_model.predict(
            crop,
            imgsz=640,
            conf=0.10,
            verbose=False
        )[0]

        annotated = crop.copy()

        print(
            f"\nSample {index}: {image_name} | "
            f"Vehicle crop: {width}x{height}"
        )

        if len(result.boxes) == 0:
            print("  No plate detected.")
        else:
            for plate_index, box in enumerate(result.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])

                box_width = x2 - x1
                box_height = y2 - y1

                print(
                    f"  Plate {plate_index}: "
                    f"confidence={confidence:.3f}, "
                    f"box={box_width}x{box_height}, "
                    f"coordinates=({x1},{y1},{x2},{y2})"
                )

                cv2.rectangle(
                    annotated, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                cv2.putText(
                    annotated,
                    f"Plate {confidence:.2f}",
                    (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1
                )

        output_path = OUTPUT_DIR / f"sample_{index:02d}.jpg"
        cv2.imwrite(str(output_path), annotated)

    print("\nDebug completed!")
    print(f"Annotated crops saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
