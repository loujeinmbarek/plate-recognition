from pathlib import Path
import csv
import cv2
import easyocr

ROOT = Path(__file__).resolve().parents[2]
CROPS_DIR = ROOT / "runs/vehicle_detection/plate_pipeline/plate_crops"
OUT_CSV = ROOT / "runs/ocr/ocr_baseline.csv"
TARGET_H = 128

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
reader = easyocr.Reader(["en"], gpu=True)  # first run downloads the models


def variants(img):
    """Two preprocessing variants: plain upscale, and gray + CLAHE."""
    h, w = img.shape[:2]
    scale = TARGET_H / h
    big = cv2.resize(img, (int(w * scale), TARGET_H), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return {"upscaled": big, "clahe": clahe}


def read_digits(img):
    # Digits only for the baseline: the Arabic word is ignored for now
    res = reader.readtext(img, allowlist="0123456789", detail=1)
    res = sorted(res, key=lambda r: r[0][0][0])  # left to right
    text = " ".join(r[1] for r in res)
    conf = min((r[2] for r in res), default=0.0)
    return text, conf


rows = []
for path in sorted(CROPS_DIR.glob("*.jpg")):
    img = cv2.imread(str(path))
    if img is None:
        continue
    row = {"crop": path.name}
    for name, v in variants(img).items():
        text, conf = read_digits(v)
        row[name] = text
        row[name + "_conf"] = round(conf, 2)
    rows.append(row)
    print(f"{path.name:40s} upscaled='{row['upscaled']}' ({row['upscaled_conf']})  "
          f"clahe='{row['clahe']}' ({row['clahe_conf']})")

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["crop", "upscaled", "upscaled_conf",
                                      "clahe", "clahe_conf"])
    w.writeheader()
    w.writerows(rows)

print(f"\nSaved: {OUT_CSV}")