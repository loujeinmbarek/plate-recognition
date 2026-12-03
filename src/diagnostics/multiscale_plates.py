from pathlib import Path
import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path.home() / "Downloads" / "cars"
OUT_DIR = ROOT / "runs/diagnostics/multiscale"
PLATE_MODEL = ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt"
CONF = 0.20
NMS_IOU = 0.45
TILE_CONF = 0.45  # tiles must be more confident than full-image detections
TILE_FRAC = 0.6   # each tile covers 60% of width/height (2x2 grid, overlapping)
COLORS = {"f1280": (0, 0, 255), "f1600": (255, 0, 0), "tile": (0, 200, 0)}

OUT_DIR.mkdir(parents=True, exist_ok=True)
model = YOLO(str(PLATE_MODEL))

def run(img, sz, src, ox=0, oy=0):
    r = model.predict(img, imgsz=sz, conf=CONF, iou=0.5, verbose=False)[0]
    return [(*(v + o for v, o in zip(b.xyxy[0].tolist(), (ox, oy, ox, oy))),
             float(b.conf[0]), src) for b in r.boxes]

def tiles(img):
    h, w = img.shape[:2]
    tw, th = int(w * TILE_FRAC), int(h * TILE_FRAC)
    out = []
    for oy in (0, h - th):
        for ox in (0, w - tw):
            out += run(img[oy:oy + th, ox:ox + tw], 1280, "tile", ox, oy)
    return out

def merge(dets):
    dets = [d for d in dets if d[5] != "tile" or d[4] >= TILE_CONF]
    if not dets:
        return []
    t = torch.tensor([d[:5] for d in dets])
    keep = nms(t[:, :4], t[:, 4], NMS_IOU)
    return [dets[i] for i in keep]

for path in sorted(INPUT_DIR.glob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        continue
    img = cv2.imread(str(path))
    if img is None:
        continue
    dets = merge(run(img, 1280, "f1280") + run(img, 1600, "f1600") + tiles(img))
    print(f"{path.name}: {[(round(d[4], 2), d[5]) for d in dets]}")
    vis = img.copy()
    for x1, y1, x2, y2, c, s in dets:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[s], 2)
        cv2.putText(vis, f"{c:.2f}", (int(x1), max(15, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[s], 2)
    cv2.imwrite(str(OUT_DIR / f"{path.stem}_multi.jpg"), vis)

print(f"\nDone. Results in: {OUT_DIR}")