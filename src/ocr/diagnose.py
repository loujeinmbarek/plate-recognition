from pathlib import Path
from collections import Counter, defaultdict
import csv

import cv2
import numpy as np
import torch

from src.ocr.crnn import CRNN, predict
from src.ocr.train_ocr import split_by_plate, PATTERN, LABELS, OUT, ROOT, DEV


def tile(img, line1, line2, w=300, h=90):
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    canvas = np.full((h + 40, w, 3), 255, np.uint8)
    canvas[:im.shape[0], :im.shape[1]] = im
    cv2.putText(canvas, line1, (4, h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(canvas, line2, (4, h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    return canvas


def kind(truth, pred):
    t, p = truth.replace(" ", ""), pred.replace(" ", "")
    if len(p) < len(t):
        return "dropped digit(s)"
    if len(p) > len(t):
        return "extra digit(s)"
    return "wrong digit(s)"


def main():
    files, items = [], []
    with open(LABELS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text = " ".join(r["text"].split())
            if r["status"] != "ok" or not PATTERN.match(text):
                continue
            split, name = r["file"].split("/")
            img = cv2.imread(str(ROOT / "data/plate_crops" / split / "crops" / name))
            if img is not None:
                files.append(r["file"])
                items.append((img, text))
    _, test, _, _ = split_by_plate(items)          # same split as the training run
    file_of = {id(img): fn for (img, _), fn in zip(items, files)}

    model = CRNN().to(DEV)
    model.load_state_dict(torch.load(OUT / "crnn_eval.pt", map_location=DEV))
    model.eval()

    per_plate = defaultdict(lambda: [0, 0])
    errors, tiles = [], []
    for img, truth in test:
        pred, conf = predict(model, img, DEV)
        per_plate[truth][0] += pred == truth
        per_plate[truth][1] += 1
        if pred != truth:
            fn = file_of[id(img)]
            errors.append([fn, truth, pred, round(conf, 2), kind(truth, pred)])
            tiles.append(tile(img, f"{truth}  ->  {pred}", fn))

    n = len(test)
    print(f"Held-out images: {n}   exact: {n - len(errors)}/{n} = {(n - len(errors)) / n:.0%}")
    print("Error types:", dict(Counter(e[4] for e in errors)))
    plates = list(per_plate.values())
    full = sum(c == k for c, k in plates)
    print(f"Plates read correctly in every image: {full}/{len(plates)}   "
          f"mean per-plate accuracy: {sum(c / k for c, k in plates) / len(plates):.0%}")
    print("Plates with mistakes (correct/total images):")
    for t, (c, k) in sorted(per_plate.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        if c < k:
            print(f"  {t:10s} {c}/{k}")

    with open(OUT / "errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "pred", "conf", "kind"])
        w.writerows(errors)

    cols, per_page = 3, 18
    if tiles:
        blank = np.full_like(tiles[0], 255)
        for p in range(0, len(tiles), per_page):
            page = tiles[p:p + per_page]
            page += [blank] * (-len(page) % cols)
            rows = [np.hstack(page[i:i + cols]) for i in range(0, len(page), cols)]
            cv2.imwrite(str(OUT / f"errors_{p // per_page + 1}.jpg"), np.vstack(rows))
    print(f"\nSaved errors.csv and errors_*.jpg in {OUT}")


if __name__ == "__main__":
    main()