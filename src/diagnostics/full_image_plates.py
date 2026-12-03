from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path.home() / "Downloads" / "cars"
OUT_DIR = ROOT / "runs/diagnostics/full_image"
PLATE_MODEL = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"
CONF = 0.20
SIZES = [1280, 1600]

OUT_DIR.mkdir(parents=True, exist_ok=True)
model = YOLO(str(PLATE_MODEL))

for path in sorted(INPUT_DIR.glob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        continue
    img = cv2.imread(str(path))
    if img is None:
        continue
    print(f"\n{path.name}")
    for sz in SIZES:
        r = model.predict(img, imgsz=sz, conf=CONF, iou=0.5, verbose=False)[0]
        scores = [round(float(b.conf[0]), 2) for b in r.boxes]
        print(f"  imgsz {sz}: {scores}")
        vis = img.copy()
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{float(b.conf[0]):.2f}", (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_{sz}.jpg"), vis)

print(f"\nDone. Results in: {OUT_DIR}")