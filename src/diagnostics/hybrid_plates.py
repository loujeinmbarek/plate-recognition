from pathlib import Path
import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path.home() / "Downloads" / "cars"
OUT_DIR = ROOT / "runs/diagnostics/hybrid"
PLATE_MODEL = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]
RAW_CONF = 0.10     # collect candidates
FINAL_CONF = 0.25   # keep after merging
NMS_IOU = 0.40

OUT_DIR.mkdir(parents=True, exist_ok=True)
vehicle_model = YOLO("yolo11n.pt")
plate_model = YOLO(str(PLATE_MODEL))

def detect_full(img, imgsz=1280):
    r = plate_model.predict(img, imgsz=imgsz, conf=RAW_CONF, verbose=False)[0]
    return [(*b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]

def detect_via_vehicles(img, imgsz=960, pad=0.10):
    h, w = img.shape[:2]
    out = []
    rv = vehicle_model.predict(img, imgsz=640, conf=0.25,
                               classes=VEHICLE_CLASSES, verbose=False)[0]
    for b in rv.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        crop = img[cy1:cy2, cx1:cx2]
        rp = plate_model.predict(crop, imgsz=imgsz, conf=RAW_CONF, verbose=False)[0]
        for p in rp.boxes:
            a, b_, c, d = p.xyxy[0].tolist()
            out.append((a + cx1, b_ + cy1, c + cx1, d + cy1, float(p.conf[0])))
    return out

def merge(boxes):
    boxes = [b for b in boxes if b[4] >= FINAL_CONF]
    if not boxes:
        return []
    t = torch.tensor(boxes)
    keep = nms(t[:, :4], t[:, 4], NMS_IOU)
    return [boxes[i] for i in keep]

for path in sorted(INPUT_DIR.glob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        continue
    img = cv2.imread(str(path))
    if img is None:
        continue
    final = merge(detect_full(img) + detect_via_vehicles(img))
    print(f"{path.name}: {[round(b[4], 2) for b in final]}")
    vis = img.copy()
    for (x1, y1, x2, y2, c) in final:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f"{c:.2f}", (int(x1), max(15, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(OUT_DIR / f"{path.stem}_hybrid.jpg"), vis)

print(f"\nDone. Results in: {OUT_DIR}")