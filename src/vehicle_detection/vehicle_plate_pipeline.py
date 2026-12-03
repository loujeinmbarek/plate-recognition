from pathlib import Path
import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

VEHICLE_MODEL_PATH = ROOT / "yolo11n.pt"
PLATE_MODEL_PATH = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"

INPUT_DIR = Path.home() / "Downloads" / "cars"
OUTPUT_DIR = ROOT / "runs/vehicle_detection/plate_pipeline"
PLATES_DIR = OUTPUT_DIR / "plate_crops"

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Plate detection settings (tuned on the diagnostic runs)
FULL_SIZES = [1280, 1600]   # full-image passes
TILE_SIZE = 1280            # inference size for each tile
TILE_FRAC = 0.6             # each tile covers 60% of width/height (2x2 grid)
CONF = 0.20                 # confidence floor for full-image detections
TILE_CONF = 0.45            # tiles must be more confident (they add false positives)
NMS_IOU = 0.45
CROP_PAD = 0.05             # extra margin on saved crops (helps OCR later)
DRAW_ALL_VEHICLES = True   # gray = detected but no plate linked

def run_plate_model(model, img, size, source, ox=0, oy=0):
    """Run the plate detector; return (x1, y1, x2, y2, conf, source) in
    original-image coordinates (ox, oy = offset of img inside the original)."""
    r = model.predict(img, imgsz=size, conf=CONF, iou=0.5, verbose=False)[0]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy,
                    float(b.conf[0]), source))
    return out


def tile_detections(model, img):
    h, w = img.shape[:2]
    tw, th = int(w * TILE_FRAC), int(h * TILE_FRAC)
    out = []
    for oy in (0, h - th):
        for ox in (0, w - tw):
            tile = img[oy:oy + th, ox:ox + tw]
            out += run_plate_model(model, tile, TILE_SIZE, "tile", ox, oy)
    return out


def detect_plates(model, img):
    dets = []
    for s in FULL_SIZES:
        dets += run_plate_model(model, img, s, f"f{s}")
    dets += tile_detections(model, img)

    # Stricter threshold for tile detections, applied before NMS
    dets = [d for d in dets if d[5] != "tile" or d[4] >= TILE_CONF]
    if not dets:
        return []

    t = torch.tensor([d[:5] for d in dets])
    keep = nms(t[:, :4], t[:, 4], NMS_IOU)
    return [dets[i] for i in keep]


def detect_vehicles(model, img):
    r = model.predict(img, imgsz=640, conf=0.25,
                      classes=list(VEHICLE_CLASSES.keys()), verbose=False)[0]
    out = []
    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append((x1, y1, x2, y2, VEHICLE_CLASSES[int(b.cls[0])]))
    return out


def link_vehicle(plate, vehicles):
    """Index of the smallest vehicle box containing the plate center, or None."""
    cx = (plate[0] + plate[2]) / 2
    cy = (plate[1] + plate[3]) / 2
    best, best_area = None, None
    for i, (x1, y1, x2, y2, _) in enumerate(vehicles):
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            area = (x2 - x1) * (y2 - y1)
            if best is None or area < best_area:
                best, best_area = i, area
    return best


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLATES_DIR.mkdir(parents=True, exist_ok=True)

    for p in (VEHICLE_MODEL_PATH, PLATE_MODEL_PATH):
        if not p.exists():
            raise FileNotFoundError(p)

    print("Loading both YOLO models...")
    vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))
    plate_model = YOLO(str(PLATE_MODEL_PATH))

    images = sorted(p for p in INPUT_DIR.iterdir()
                    if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images found in {INPUT_DIR}")
        return

    total_plates = 0
    total_linked = 0

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        print(f"\nProcessing {image_path.name}...")
        h, w = image.shape[:2]
        annotated = image.copy()

        plates = detect_plates(plate_model, image)
        vehicles = detect_vehicles(vehicle_model, image)

        drawn_vehicles = set()

        for i, plate in enumerate(plates):
            x1, y1, x2, y2, conf, src = plate
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            if x2 <= x1 or y2 <= y1:
                continue

            total_plates += 1
            v_idx = link_vehicle(plate, vehicles)
            if v_idx is not None:
                total_linked += 1
                drawn_vehicles.add(v_idx)

            # Plate box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"plate {conf:.2f}",
                        (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2)

            # Padded crop for saving
            px = int((x2 - x1) * CROP_PAD)
            py = int((y2 - y1) * CROP_PAD)
            crop = image[max(0, y1 - py):min(h, y2 + py),
                         max(0, x1 - px):min(w, x2 + px)]
            cv2.imwrite(str(PLATES_DIR / f"{image_path.stem}_plate_{i}.jpg"),
                        crop)

            print(f"  plate {i}: conf={conf:.2f} source={src} "
                  f"vehicle={'none' if v_idx is None else vehicles[v_idx][4]}")

                # Orange = vehicle with a plate, gray = vehicle without one
        to_draw = range(len(vehicles)) if DRAW_ALL_VEHICLES else drawn_vehicles
        for v_idx in to_draw:
            vx1, vy1, vx2, vy2, name = vehicles[v_idx]
            color = (255, 150, 0) if v_idx in drawn_vehicles else (150, 150, 150)
            cv2.rectangle(annotated, (int(vx1), int(vy1)),
                          (int(vx2), int(vy2)), color, 2)
            cv2.putText(annotated, name, (int(vx1), max(int(vy1) - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(str(OUTPUT_DIR / image_path.name), annotated)
        print(f"  done: {len(plates)} plate(s), {len(vehicles)} vehicle(s) detected")

    print("\n========== PIPELINE SUMMARY ==========")
    print(f"Images processed: {len(images)}")
    print(f"Plates detected: {total_plates}")
    print(f"Plates linked to a vehicle: {total_linked}")
    print(f"Results: {OUTPUT_DIR}")
    print(f"Plate crops: {PLATES_DIR}")


if __name__ == "__main__":
    main()