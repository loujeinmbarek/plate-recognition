
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

# Pretrained YOLO11n model (COCO)
MODEL_PATH = ROOT / "yolo11n.pt"

# Test images
INPUT_DIR = ROOT / "data/vehicle_test"

# Detection results
OUTPUT_DIR = ROOT / "runs/vehicle_detection/pretrained_coco"

# COCO vehicle class IDs
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading pretrained YOLO11n COCO model...")
    model = YOLO(str(MODEL_PATH))

    images = [
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if not images:
        print(f"No images found in: {INPUT_DIR}")
        return

    print(f"Processing {len(images)} images...")

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        results = model.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        result = results[0]
        vehicle_count = 0

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            label = VEHICLE_CLASSES[class_id]
            text = f"{label} {confidence:.2f}"

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            cv2.putText(
                image, text, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2
            )

            vehicle_count += 1

        output_path = OUTPUT_DIR / image_path.name
        cv2.imwrite(str(output_path), image)

        print(f"{image_path.name}: {vehicle_count} vehicles")

    print("\nDetection completed!")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
