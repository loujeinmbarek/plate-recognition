from pathlib import Path
import csv
import json
import random
import re
import sys

import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.ocr.crnn import CRNN, encode, to_tensor, predict
from src.ocr.synth_plates import make_sample, augment
from src.ocr.label_utils import group_texts

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data/ocr_labels/labels.csv"
OUT = ROOT / "runs/ocr"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# regular layout 'left right', or the second layout 'digits' (1-5, no space)
PATTERN = re.compile(r"^(\d{1,3} \d{1,4}|\d{1,5})$")

QUICK = "--quick" in sys.argv          # smoke test: ~1 minute
SKIP_SYNTH = "--skip-synth" in sys.argv
ALL_DATA = "--all" in sys.argv         # final model: train on every labeled plate
NUM_WORKERS = 0                        # 0 = no worker processes (avoids Windows error 1455)
SYN_EPOCHS, SYN_N, SYN_LR = (1, 640, 2e-3) if QUICK else (12, 6000, 2e-3)
FT_EPOCHS, FT_N, FT_LR = (1, 640, 3e-4) if QUICK else (15, 4000, 3e-4)


def load_real():
    items, bad = [], 0
    with open(LABELS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text = " ".join(r["text"].split())
            if r["status"] != "ok" or not PATTERN.match(text):
                bad += r["status"] == "ok"
                continue
            split, name = r["file"].split("/")
            img = cv2.imread(str(ROOT / "data/plate_crops" / split / "crops" / name))
            if img is not None:
                items.append((img, text))
    print(f"Loaded {len(items)} real labeled crops (skipped {bad} malformed labels)")
    return items


def split_by_plate(items, frac=0.2, seed=0):
    """Hold out whole plates: copies and near-duplicates never land in both sets."""
    gid = group_texts([t for _, t in items])
    groups = {}
    for it in items:
        groups.setdefault(gid[it[1]], []).append(it)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    held, n_held = set(), 0
    for k in keys:
        if n_held >= frac * len(items):
            break
        held.add(k)
        n_held += len(groups[k])
    train = [it for k in keys if k not in held for it in groups[k]]
    test = [it for k in held for it in groups[k]]
    return train, test, len(groups), len(held)


class SynthDS(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img, text = make_sample(random.Random())
        return to_tensor(img), text


class MixDS(Dataset):
    def __init__(self, real, n, p_real=0.6):
        self.real, self.n, self.p = real, n, p_real

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random()
        if rng.random() < self.p:
            img, text = rng.choice(self.real)
            if rng.random() < 0.7:
                img = augment(rng, img)
        else:
            img, text = make_sample(rng, p_nt=0.35)
        return to_tensor(img), text


def collate(batch):
    x = torch.stack([b[0] for b in batch])
    tg = [torch.tensor(encode(b[1])) for b in batch]
    return x, torch.cat(tg), torch.tensor([len(t) for t in tg])


def evaluate(model, test):
    ok = l_ok = r_ok = 0
    errs = []
    for img, truth in test:
        pred, conf = predict(model, img, DEV)
        ok += pred == truth
        pl, _, pr = pred.partition(" ")
        tl, _, tr = truth.partition(" ")
        l_ok += pl == tl
        r_ok += pr == tr
        if pred != truth:
            errs.append((truth, pred, round(conf, 2)))
    n = max(1, len(test))
    return ok / n, l_ok / n, r_ok / n, errs


def evaluate_nt_synth(model, n=200):
    """Synthetic-only score for the second layout (fixed seeds, never trained on)."""
    ok, errs = 0, []
    for i in range(n):
        img, truth = make_sample(random.Random(90000 + i), force="nt")
        pred, _ = predict(model, img, DEV)
        ok += pred == truth
        if pred != truth:
            errs.append((truth, pred))
    return ok / n, errs


def train(model, ds, epochs, lr, tag, test, ckpt=None):
    dl = DataLoader(ds, batch_size=64, num_workers=NUM_WORKERS, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, tg, ln in dl:
            x = x.to(DEV)
            lp = model(x).log_softmax(2).permute(1, 0, 2)      # T, B, C
            il = torch.full((x.size(0),), lp.size(0), dtype=torch.long)
            loss = ctc(lp.cpu(), tg, il, ln)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            sched.step()
            tot += loss.item()
        acc, la, ra, _ = evaluate(model, test)
        nt, _ = evaluate_nt_synth(model, 100)
        print(f"[{tag}] epoch {ep + 1}/{epochs}  loss {tot / len(dl):.3f}  "
              f"held-out real: exact {acc:.0%}  left {la:.0%}  right {ra:.0%}  "
              f"| N.T synthetic: {nt:.0%}", flush=True)
        if ckpt:
            torch.save(model.state_dict(), ckpt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    real = load_real()
    train_real, test_real, n_plates, n_held = split_by_plate(real)
    print(f"Plates (merged): {n_plates}   held out: {n_held} plates / {len(test_real)} images   "
          f"train images: {len(train_real)}   device: {DEV}")
    if ALL_DATA:
        train_real = train_real + test_real
        print("MODE --all: training on EVERY labeled plate. The held-out numbers below "
              "are NOT a real accuracy (those plates are in training).")
        final_path = OUT / "crnn_final.pt"
    else:
        final_path = OUT / "crnn_eval.pt"

    model = CRNN().to(DEV)

    if SKIP_SYNTH and (OUT / "crnn_synth.pt").exists():
        model.load_state_dict(torch.load(OUT / "crnn_synth.pt", map_location=DEV))
        print("Loaded crnn_synth.pt, skipping stage 1")
    else:
        print("\n=== Stage 1: pretrain on synthetic plates (both layouts) ===")
        train(model, SynthDS(SYN_N), SYN_EPOCHS, SYN_LR, "synthetic", test_real,
              ckpt=OUT / "crnn_synth.pt")

    print("\n=== Stage 2: fine-tune on real labeled crops (mixed with synthetic) ===")
    train(model, MixDS(train_real, FT_N), FT_EPOCHS, FT_LR, "finetune", test_real,
          ckpt=final_path)

    acc, la, ra, errs = evaluate(model, test_real)
    nt, nt_errs = evaluate_nt_synth(model, 200)
    note = "   (NOT valid in --all mode)" if ALL_DATA else ""
    print(f"\nREGULAR layout, held-out real: exact {acc:.0%}  left {la:.0%}  right {ra:.0%}{note}")
    print(f"N.T layout, synthetic only (no real plates): exact {nt:.0%}")
    print("Regular errors (truth | prediction | confidence):")
    for e in errs[:40]:
        print("  ", e)
    print("N.T errors (truth | prediction), first 10:")
    for e in nt_errs[:10]:
        print("  ", e)
    print(f"\nSaved: {final_path}")


if __name__ == "__main__":
    main()