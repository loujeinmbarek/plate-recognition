from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path.home() / "Downloads" / "cars"
OUT_DIR = ROOT / "runs/diagnostics/plate_diag"
PLATE_MODEL = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]
CONF = 0.05  # low on purpose, so we can see scores of weak detections

OUT_DIR.mkdir(parents=True, exist_ok=True)
vehicle_model = YOLO("yolo11n.pt")
plate_model = YOLO(str(PLATE_MODEL))

def draw(img, boxes, color):
    for (x1, y1, x2, y2, c) in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, f"{c:.2f}", (int(x1), max(15, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def detect_full(img, imgsz):
    r = plate_model.predict(img, imgsz=imgsz, conf=CONF, verbose=False)[0]
    return [(*b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]

def detect_via_vehicles(img, imgsz, pad=0.10):
    h, w = img.shape[:2]
    plates, vboxes = [], []
    rv = vehicle_model.predict(img, imgsz=640, conf=0.25,
                               classes=VEHICLE_CLASSES, verbose=False)[0]
    for b in rv.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        vboxes.append((x1, y1, x2, y2, float(b.conf[0])))
        # padded crop, so a tight vehicle box can't cut off the plate
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        crop = img[cy1:cy2, cx1:cx2]
        rp = plate_model.predict(crop, imgsz=imgsz, conf=CONF, verbose=False)[0]
        for p in rp.boxes:
            a, b_, c, d = p.xyxy[0].tolist()
            plates.append((a + cx1, b_ + cy1, c + cx1, d + cy1, float(p.conf[0])))
    return vboxes, plates

for path in sorted(INPUT_DIR.glob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        continue
    img = cv2.imread(str(path))
    if img is None:
        continue

    vboxes, p_crop = detect_via_vehicles(img, 960)
    p_full960 = detect_full(img, 960)
    p_full1280 = detect_full(img, 1280)

    print(f"\n{path.name}  ({img.shape[1]}x{img.shape[0]})")
    print(f"  vehicles found:        {len(vboxes)}")
    print(f"  via vehicle crops 960: {[round(p[4], 2) for p in p_crop]}")
    print(f"  full image 960:        {[round(p[4], 2) for p in p_full960]}")
    print(f"  full image 1280:       {[round(p[4], 2) for p in p_full1280]}")

    for name, boxes, color in [("crop960", p_crop, (0, 255, 0)),
                               ("full960", p_full960, (255, 0, 0)),
                               ("full1280", p_full1280, (0, 0, 255))]:
        vis = img.copy()
        draw(vis, vboxes, (0, 255, 255))   # yellow = vehicle boxes
        draw(vis, boxes, color)            # colored = plate boxes + conf
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_{name}.jpg"), vis)

print(f"\nDone. Results in: {OUT_DIR}")