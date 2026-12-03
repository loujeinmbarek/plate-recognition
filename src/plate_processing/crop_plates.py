
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "runs" / "yolo11n_enhanced_augmented-2"
    / "weights" / "best.pt"
)

SPLITS = {
    "train": ROOT / "data" / "augmented_dataset" / "images" / "train",
    "val": ROOT / "data" / "yolo_dataset" / "images" / "val",
    "test": ROOT / "data" / "yolo_dataset" / "images" / "test",
}

OUTPUT_DIR = ROOT / "data" / "plate_crops"

CONFIDENCE = 0.25
IMAGE_SIZE = 640
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def crop_split(model, split, image_dir):
    crops_dir = OUTPUT_DIR / split / "crops"
    annotated_dir = OUTPUT_DIR / split / "annotated"

    crops_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in EXTENSIONS
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    total_crops = 0
    images_with_plates = 0

    print(f"\nProcessing {split}: {len(image_paths)} images...")

    for index, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        results = model.predict(
            source=image,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )

        result = results[0]
        annotated = image.copy()

        if result.boxes is None or len(result.boxes) == 0:
            continue

        image_crop_count = 0
        height, width = image.shape[:2]

        best_box = max(
         result.boxes,
        key=lambda box: float(box.conf[0])
        )

        for box_index, box in enumerate([best_box]):
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = image[y1:y2, x1:x2]

            if plate_crop.size == 0:
                continue

            crop_name = f"{image_path.stem}_plate_{box_index}.jpg"

            cv2.imwrite(
                str(crops_dir / crop_name),
                plate_crop
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"LP {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            image_crop_count += 1
            total_crops += 1

        if image_crop_count > 0:
            images_with_plates += 1

            cv2.imwrite(
                str(annotated_dir / image_path.name),
                annotated
            )

        if index % 100 == 0:
            print(f"Processed {index}/{len(image_paths)}")

    print(f"\n{split.upper()} RESULTS")
    print(f"Images: {len(image_paths)}")
    print(f"Images with detected plates: {images_with_plates}")
    print(f"Total plate crops: {total_crops}")

    return total_crops


def main():
    print("Loading YOLO11n plate detector...")
    model = YOLO(str(MODEL_PATH))

    grand_total = 0

    for split, image_dir in SPLITS.items():
        if not image_dir.exists():
            raise FileNotFoundError(
                f"Dataset split not found: {image_dir}"
            )

        grand_total += crop_split(model, split, image_dir)

    print("\n========== COMPLETE CROPPING RESULTS ==========")
    print(f"Total plate crops: {grand_total}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
