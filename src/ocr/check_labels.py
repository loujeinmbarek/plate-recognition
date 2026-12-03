from pathlib import Path
from collections import Counter, defaultdict
import csv
import re

from src.ocr.label_utils import group_texts

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data/ocr_labels/labels.csv"
PATTERN = re.compile(r"^(\d{1,3} \d{1,4}|\d{1,5})$")

with open(LABELS, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r["text"] = " ".join(r["text"].split())

ok = [r for r in rows if r["status"] == "ok"]
bad = [r for r in ok if not PATTERN.match(r["text"])]
good = [r for r in ok if PATTERN.match(r["text"])]
print(f"Rows: {len(rows)}   ok: {len(ok)}   skipped: {len(rows) - len(ok)}   "
      f"malformed: {len(bad)}")

print("\nMALFORMED labels (training ignores them; fix or skip):")
for r in bad:
    print(f"  {r['file']}  '{r['text']}'")

gid = group_texts([r["text"] for r in good])
groups = defaultdict(list)
for r in good:
    groups[gid[r["text"]]].append(r)
print(f"\nDistinct plates (near-duplicates merged): {len(groups)}")

print("\nSUSPICIOUS groups (several spellings that differ by 1 character).")
print("Open the crops and decide which spelling is right:")
review = []
for rs in groups.values():
    counts = Counter(r["text"] for r in rs)
    if len(counts) < 2:
        continue
    print()
    for text, n in counts.most_common():
        files = [r["file"] for r in rs if r["text"] == text]
        shown = ", ".join(files[:6]) + (" ..." if len(files) > 6 else "")
        print(f"  '{text}' x{n}: {shown}")
        review += [[text, n, f] for f in files]

out = ROOT / "runs/ocr/label_review.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "count_in_group", "file"])
    w.writerows(review)
print(f"\nSaved: {out}")