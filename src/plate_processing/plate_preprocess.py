from pathlib import Path
import random
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_H = 64

def estimate_skew(gray, max_angle=5):
    """Rotation angle (degrees) that makes text rows sharpest; 0 if no clear gain."""
    h, w = gray.shape
    my, mx = int(h * 0.12), int(w * 0.06)   # cut the plate border
    inner = gray[my:h - my, mx:w - mx]
    if inner.size == 0:
        return 0.0
    blur = cv2.GaussianBlur(inner, (3, 3), 0)
    mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 21, 10)
    ch, cw = mask.shape
    scores = {}
    for a in range(-max_angle, max_angle + 1):
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), float(a), 1.0)
        r = cv2.warpAffine(mask, M, (cw, ch), flags=cv2.INTER_NEAREST)
        scores[a] = float(np.var(r.sum(axis=1)))
    best = max(scores, key=scores.get)
    if scores[best] < scores[0] * 1.05:     # less than 5% gain: leave it alone
        return 0.0
    return float(best)


def preprocess_plate(img, out_h=OUT_H, deskew=True, return_angle=False):
    """BGR or gray plate crop -> gray image of height out_h (aspect kept)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    s = (out_h * 2) / h                                   # upscale first
    gray = cv2.resize(gray, (max(1, int(w * s)), out_h * 2),
                      interpolation=cv2.INTER_CUBIC)

    angle = 0.0
    if deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 1.0:
            hh, ww = gray.shape
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
            gray = cv2.warpAffine(gray, M, (ww, hh), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)

    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    hh, ww = gray.shape
    gray = cv2.resize(gray, (max(1, int(ww * out_h / hh)), out_h),
                      interpolation=cv2.INTER_AREA)
    return (gray, angle) if return_angle else gray


def make_sheet(paths, out_path):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        orig = cv2.resize(img, (max(1, int(w * OUT_H / h)), OUT_H))
        proc, ang = preprocess_plate(img, return_angle=True)
        proc = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
        cv2.putText(proc, f"{ang:+.0f}deg", (2, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        rows.append((orig, proc))
    width = max(max(o.shape[1], p.shape[1]) for o, p in rows) + 10
    tiles = []
    for o, p in rows:
        for im in (o, p):
            pad = np.full((OUT_H, width, 3), 255, np.uint8)
            pad[:, :im.shape[1]] = im
            tiles.append(pad)
        tiles.append(np.full((6, width, 3), 120, np.uint8))  # separator
    cv2.imwrite(str(out_path), np.vstack(tiles))


if __name__ == "__main__":
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = []
    for split in ("test", "val"):
        d = ROOT / "data/plate_crops" / split / "crops"
        print(f"{d}  exists={d.exists()}")
        if d.exists():
            paths += sorted(p for p in d.iterdir()
                            if p.is_file() and p.suffix.lower() in exts)
    print(f"Found {len(paths)} crops")
    if not paths:
        raise SystemExit("No crops found. Send me the output of: "
                         "dir data\\plate_crops\\test | select -First 5")
    random.seed(0)
    sample = random.sample(paths, min(14, len(paths)))
    out = ROOT / "runs/ocr/preprocess_check.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sheet(sample, out)
    print(f"Saved: {out}")