
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
CROPS_DIR = ROOT / "data" / "plate_crops"

for split in ["train", "val", "test"]:
    folder = CROPS_DIR / split / "crops"
    grouped = defaultdict(list)

    for path in folder.glob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        original_name = path.name.rsplit("_plate_", 1)[0]
        grouped[original_name].append(path.name)

    multiple = {
        name: files
        for name, files in grouped.items()
        if len(files) > 1
    }

    print(f"\n{split.upper()}: {len(multiple)} images with multiple crops")

    for name, files in multiple.items():
        print(f"{name}: {files}")
