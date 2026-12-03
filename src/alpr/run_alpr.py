from pathlib import Path
import argparse
import csv
import re

import cv2
import torch
from ultralytics import YOLO

from src.vehicle_detection.vehicle_plate_pipeline import (
    detect_plates, detect_vehicles, link_vehicle,
    PLATE_MODEL_PATH, VEHICLE_MODEL_PATH)
from src.ocr.crnn import CRNN, predict
from src.preprocessing.enhance_images import enhance_image

ROOT = Path(__file__).resolve().parents[2]
OCR_MODEL = ROOT / "runs/ocr/crnn_final.pt"
OUT_DIR = ROOT / "runs/alpr"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FORMAT = re.compile(r"^(\d{1,3}) (\d{1,4})$")   # left digits, right digits
FORMAT2 = re.compile(r"^(\d{1,6})$")
CROP_PAD = 0.05

def correct(text):
    """Syntactic correction. Only fixes what is certain, never guesses digits."""
    t = " ".join(text.split())
    if FORMAT.match(t):
        return t
    digits = t.replace(" ", "")
    # 7 digits can only be 3 + 4, so a missing space is safe to restore
    if digits.isdigit() and len(digits) == 7:
        return f"{digits[:3]} {digits[3:]}"
    return t

def merge_plates(plates):
    """Merge plate boxes that overlap by more than 15% of the smaller one."""
    boxes = [list(p) for p in plates]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw <= 0 or ih <= 0:
                    continue
                small = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
                if iw * ih > 0.15 * small:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]),
                                max(a[4], b[4])] + a[5:]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes

def validate(text, conf=1.0):
    """Correct, then check the format. Returns (is_valid, 'left - right')."""
    t = correct(text)
    m = FORMAT.match(t)
    if m:
        return True, f"{m.group(1)} - {m.group(2)}"
    m2 = FORMAT2.match(t)
    if m2 and conf >= 0.80:
        return True, f"{m2.group(1)} (N.T)"
    return False, t

def put_label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
    y0 = max(y - 4, th + 8)
    cv2.rectangle(img, (x, y0 - th - 8), (x + tw + 6, y0), color, -1)
    cv2.putText(img, text, (x + 3, y0 - 5), font, 0.7, (0, 0, 0), 2)


def collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS)
        elif p.exists() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=[str(Path.home() / "Downloads" / "cars")],
                    help="image files or folders")
    args = ap.parse_args()

    files = collect(args.paths)
    if not files:
        raise SystemExit("No images found.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plates").mkdir(exist_ok=True)

    plate_model = YOLO(str(PLATE_MODEL_PATH))
    vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))
    ocr = CRNN().to(DEV)
    ocr.load_state_dict(torch.load(OCR_MODEL, map_location=DEV))
    ocr.eval()

    rows = []
    for path in files:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        out = img.copy()
        plates = merge_plates(detect_plates(plate_model, enhance_image(img)))
        vehicles = detect_vehicles(vehicle_model, img)
        print(f"\n{path.name}: {len(plates)} plate(s)")

        linked = set()
        for i, pl in enumerate(plates):
            x1, y1 = max(0, int(pl[0])), max(0, int(pl[1]))
            x2, y2 = min(w, int(pl[2])), min(h, int(pl[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            px, py = int((x2 - x1) * CROP_PAD), int((y2 - y1) * CROP_PAD)
            crop = img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
            raw, oc = predict(ocr, crop, DEV)
            ok, shown = validate(raw, oc)
            v = link_vehicle(pl, vehicles)
            if v is not None:
                linked.add(v)

            color = (0, 255, 0) if ok else (0, 165, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            put_label(out, shown if ok else f"? {raw}", x1, y1, color)
            cv2.imwrite(str(OUT_DIR / "plates" / f"{path.stem}_plate_{i}.jpg"), crop)
            print(f"  plate {i}: '{shown}'  valid={ok}  det={pl[4]:.2f}  ocr={oc:.2f}")
            rows.append([path.name, i, round(pl[4], 2), raw, shown, ok, round(oc, 2)])

        for v in linked:
            vx1, vy1, vx2, vy2, name = vehicles[v]
            cv2.rectangle(out, (int(vx1), int(vy1)), (int(vx2), int(vy2)), (255, 150, 0), 2)
        cv2.imwrite(str(OUT_DIR / path.name), out)

    with open(OUT_DIR / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "plate", "det_conf", "raw", "formatted", "valid", "ocr_conf"])
        wr.writerows(rows)
    print(f"\nResults: {OUT_DIR}")


if __name__ == "__main__":
    main()