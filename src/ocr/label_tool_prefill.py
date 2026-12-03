from pathlib import Path
import csv
import re
import tkinter as tk
import cv2
import torch
from PIL import Image, ImageTk

from src.ocr.crnn import CRNN, predict

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ["val", "test", "train"]
CROPS = ROOT / "data/plate_crops"
CSV_PATH = ROOT / "data/ocr_labels/labels.csv"
MODEL = ROOT / "runs/ocr/crnn_final.pt"
PATTERN = re.compile(r"^(\d{1,3} \d{1,4}|\d{1,5})$")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

model = CRNN().to(DEV)
model.load_state_dict(torch.load(MODEL, map_location=DEV))
model.eval()

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
labels = {}
if CSV_PATH.exists():
    with open(CSV_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            labels[r["file"]] = (r["text"], r["status"])

items = []
for split in FOLDERS:
    for p in sorted((CROPS / split / "crops").iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"} or "_aug_" in p.name:
            continue
        items.append((f"{split}/{p.name}", p))
todo = [it for it in items if it[0] not in labels]


def save():
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "status"])
        for k, (t, s) in labels.items():
            w.writerow([k, t, s])


root = tk.Tk()
root.title("Plate labeling (with model guess)")
info = tk.Label(root, font=("Arial", 12))
info.pack(pady=4)
img_label = tk.Label(root)
img_label.pack(padx=10, pady=6)
tk.Label(root, font=("Arial", 10),
         text="Guess is pre-filled and selected. Enter = accept it, or just type the "
              "correct 'left right' to replace it.  Esc = skip,  Ctrl+B = back").pack()
entry = tk.Entry(root, font=("Arial", 28), justify="center", width=14)
entry.pack(pady=8)
msg = tk.Label(root, font=("Arial", 11), fg="red")
msg.pack(pady=2)
state = {"i": 0, "confirm": False, "photo": None}


def show():
    if state["i"] >= len(todo):
        info.config(text="All done! Close this window.")
        img_label.config(image="")
        entry.config(state="disabled")
        return
    key, path = todo[state["i"]]
    im = Image.open(path).convert("RGB")
    scale = min(700 / im.width, 250 / im.height)
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    state["photo"] = ImageTk.PhotoImage(im)
    img_label.config(image=state["photo"])

    bgr = cv2.imread(str(path))
    guess, conf = predict(model, bgr, DEV) if bgr is not None else ("", 0.0)
    done = sum(1 for v in labels.values() if v[1] == "ok")
    info.config(text=f"{state['i'] + 1} / {len(todo)}   {key}   (labeled so far: {done})")
    entry.delete(0, tk.END)
    entry.insert(0, guess)
    entry.select_range(0, tk.END)
    entry.icursor(tk.END)
    msg.config(text=f"model confidence {conf:.2f}" +
               ("  -  LOW, check every digit" if conf < 0.85 else ""))
    state["confirm"] = False
    entry.focus_set()


def on_enter(_=None):
    if state["i"] >= len(todo):
        return
    text = " ".join(entry.get().split())
    if not text:
        return
    if not PATTERN.match(text) and not state["confirm"]:
        msg.config(text="Unusual format (expected 'digits digits'). Press Enter again to keep it.")
        state["confirm"] = True
        return
    labels[todo[state["i"]][0]] = (text, "ok")
    save()
    state["i"] += 1
    show()


def on_skip(_=None):
    if state["i"] >= len(todo):
        return
    labels[todo[state["i"]][0]] = ("", "skip")
    save()
    state["i"] += 1
    show()


def on_back(_=None):
    if state["i"] > 0:
        state["i"] -= 1
        labels.pop(todo[state["i"]][0], None)
        save()
        show()


root.bind("<Return>", on_enter)
root.bind("<Escape>", on_skip)
root.bind("<Control-b>", on_back)
show()
root.mainloop()