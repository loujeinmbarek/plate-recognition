from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper

from src.plate_processing.plate_preprocess import preprocess_plate

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = Path("C:/Windows/Fonts")
DIGIT_FONTS = [f for f in ["arialbd.ttf", "tahomabd.ttf", "verdanab.ttf",
                           "calibrib.ttf", "segoeuib.ttf", "arial.ttf"]
               if (FONT_DIR / f).exists()]
ARABIC_FONTS = [f for f in ["arial.ttf", "tahoma.ttf", "arialbd.ttf"]
                if (FONT_DIR / f).exists()]
WORD = arabic_reshaper.reshape("تونس")[::-1]      # visual order for left-to-right drawing
SUFFIX = arabic_reshaper.reshape("ن.ت")[::-1]     # suffix of the second plate layout
_cache = {}


def font(name, size):
    key = (name, size)
    if key not in _cache:
        _cache[key] = ImageFont.truetype(str(FONT_DIR / name), size,
                                         layout_engine=ImageFont.Layout.BASIC)
    return _cache[key]


def rand_text(rng):
    left = str(rng.randint(1, 209))
    n = rng.choices([4, 3, 2, 1], [75, 15, 6, 4])[0]
    right = str(rng.randint(10 ** (n - 1), 10 ** n - 1))
    return left, right


def rand_digits_nt(rng):
    """Digits for the second layout: 1 to 5 digits, then the suffix."""
    n = rng.choices([5, 4, 3, 2, 1], [55, 20, 12, 8, 5])[0]
    return str(rng.randint(10 ** (n - 1), 10 ** n - 1))


def _colors(rng):
    if rng.random() < 0.5:   # light text on dark plate
        bg = rng.choice([(15, 15, 15), (25, 35, 70), (40, 40, 40), (20, 25, 45)])
        fg = tuple(rng.randint(220, 255) for _ in range(3))
    else:                    # dark text on light plate
        v = rng.randint(225, 255)
        bg = (v, v, rng.randint(max(0, v - 15), v))
        fg = rng.choice([(10, 10, 10), (20, 20, 40), (30, 30, 30)])
    return bg, fg


def _border(rng, d, W, H, fg):
    if rng.random() < 0.8:
        t, o = rng.randint(2, 4), rng.randint(2, 5)
        d.rectangle([o, o, W - o, H - o], outline=fg, width=t)


def render_plate(rng, left, right):
    """Regular layout: left digits, the word تونس, right digits."""
    H = 110
    W = rng.randint(380, 520)
    bg, fg = _colors(rng)

    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    dname, aname = rng.choice(DIGIT_FONTS), rng.choice(ARABIC_FONTS)
    dh, ah = rng.uniform(0.68, 0.80), rng.uniform(0.38, 0.48)
    margin = int(W * 0.05)

    scale = 1.0
    for _ in range(12):
        fd = font(dname, int(H * dh * scale))
        fa = font(aname, int(H * ah * scale))
        bl, br = d.textbbox((0, 0), left, font=fd), d.textbbox((0, 0), right, font=fd)
        bw = d.textbbox((0, 0), WORD, font=fa)
        lw, rw, ww = bl[2] - bl[0], br[2] - br[0], bw[2] - bw[0]
        gap = W - 2 * margin - lw - rw
        if gap >= ww + int(W * 0.05):
            break
        scale *= 0.92

    cy = H / 2 + rng.uniform(-3, 3)
    d.text((margin - bl[0], cy - (bl[1] + bl[3]) / 2), left, font=fd, fill=fg)
    d.text((W - margin - rw - br[0], cy - (br[1] + br[3]) / 2), right, font=fd, fill=fg)
    gx = margin + lw + (gap - ww) / 2
    d.text((gx - bw[0], cy - (bw[1] + bw[3]) / 2), WORD, font=fa, fill=fg)

    _border(rng, d, W, H, fg)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def render_plate_nt(rng, digits):
    """Second layout: 1-5 digits on the left, the suffix ن.ت on the right."""
    H = 110
    W = rng.randint(380, 520)
    bg, fg = _colors(rng)

    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    dname, aname = rng.choice(DIGIT_FONTS), rng.choice(ARABIC_FONTS)
    dh, ah = rng.uniform(0.68, 0.80), rng.uniform(0.42, 0.55)
    margin = int(W * 0.05)

    scale = 1.0
    for _ in range(12):
        fd = font(dname, int(H * dh * scale))
        fa = font(aname, int(H * ah * scale))
        bd = d.textbbox((0, 0), digits, font=fd)
        bs = d.textbbox((0, 0), SUFFIX, font=fa)
        dw, sw = bd[2] - bd[0], bs[2] - bs[0]
        if dw + sw + 2 * margin + int(W * 0.04) <= W:
            break
        scale *= 0.92

    cy = H / 2 + rng.uniform(-3, 3)
    d.text((margin - bd[0], cy - (bd[1] + bd[3]) / 2), digits, font=fd, fill=fg)
    if rng.random() < 0.5:       # suffix right after the digits
        sx = margin + dw + int(W * rng.uniform(0.03, 0.06))
    else:                        # suffix at the right edge
        sx = W - margin - sw
    sx = min(sx, W - margin - sw)
    d.text((sx - bs[0], cy - (bs[1] + bs[3]) / 2), SUFFIX, font=fa, fill=fg)

    _border(rng, d, W, H, fg)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def augment(rng, img):
    nrng = np.random.default_rng(rng.randint(0, 2 ** 31))
    h, w = img.shape[:2]
    py, px = int(h * 0.08), int(w * 0.05)
    img = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
    h, w = img.shape[:2]

    # perspective + small rotation
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-0.035, 0.035) * w,
                             rng.uniform(-0.07, 0.07) * h] for _ in range(4)])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # small size like real crops
    tw = rng.randint(60, 260)
    img = cv2.resize(img, (tw, max(8, int(h * tw / w))), interpolation=cv2.INTER_AREA)

    # blur
    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    elif rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))

    # brightness / contrast / noise
    img = img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-30, 30)
    img += nrng.normal(0, rng.uniform(0, 10), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # JPEG artifacts
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 95)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


def make_sample(rng, p_nt=0.2, force=None):
    """Returns (augmented BGR plate image, label).
    Label is 'left right' for the regular layout, or 'digits' for the second layout.
    force: None (random, p_nt chance of the second layout), 'regular' or 'nt'."""
    use_nt = (force == "nt") or (force is None and rng.random() < p_nt)
    if use_nt:
        digits = rand_digits_nt(rng)
        return augment(rng, render_plate_nt(rng, digits)), digits
    left, right = rand_text(rng)
    return augment(rng, render_plate(rng, left, right)), f"{left} {right}"


if __name__ == "__main__":
    print("digit fonts:", DIGIT_FONTS)
    print("arabic fonts:", ARABIC_FONTS)
    rng = random.Random(1)
    rows = []
    for i in range(16):
        img, text = make_sample(rng, force="nt" if i % 2 else "regular")
        proc = cv2.cvtColor(preprocess_plate(img), cv2.COLOR_GRAY2BGR)
        rows.append((proc, text))
    width = max(p.shape[1] for p, _ in rows) + 150
    tiles = []
    for p, text in rows:
        c = np.full((64, width, 3), 255, np.uint8)
        c[:, :p.shape[1]] = p
        cv2.putText(c, text, (p.shape[1] + 8, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
        tiles += [c, np.full((4, width, 3), 120, np.uint8)]
    out = ROOT / "runs/ocr/synth_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(tiles))
    print(f"Saved: {out}")