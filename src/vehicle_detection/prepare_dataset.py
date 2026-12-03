
from pathlib import Path
import xml.etree.ElementTree as ET
import random
import shutil
import os
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/ua_detrac/raw/images"
SEQUENCES = RAW / "sequences"
ANNOTATIONS = RAW / "annotations"
OUTPUT = ROOT / "data/ua_detrac/processed"

CLASSES = {
    "car": 0,
    "bus": 1,
    "van": 2,
    "others": 3,
}

IMAGE_WIDTH = 960
IMAGE_HEIGHT = 540
RANDOM_SEED = 42
VAL_SEQUENCE_COUNT = 6


def prepare_directories():
    for split in ["train", "val", "test"]:
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)


def get_ignored_regions(xml_path):
    regions = []

    for event, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == "ignored_region":
            for box in elem.findall("box"):
                regions.append((
                    float(box.get("left")),
                    float(box.get("top")),
                    float(box.get("width")),
                    float(box.get("height")),
                ))
            elem.clear()
            break

    return regions


def center_is_ignored(cx, cy, regions):
    for left, top, width, height in regions:
        if left <= cx <= left + width and top <= cy <= top + height:
            return True
    return False


def process_sequence(xml_path, split):
    sequence = xml_path.stem
    image_dir = SEQUENCES / sequence

    ignored_regions = get_ignored_regions(xml_path)

    image_output = OUTPUT / "images" / split
    label_output = OUTPUT / "labels" / split

    stats = Counter()
    root = None

    for event, elem in ET.iterparse(xml_path, events=("start", "end")):

        if event == "start" and root is None:
            root = elem

        if event != "end" or elem.tag != "frame":
            continue

        frame_num = int(elem.get("num"))
        image_name = f"img{frame_num:05d}.jpg"
        image_path = image_dir / image_name

        if not image_path.exists():
            stats["missing"] += 1
            root.remove(elem)
            continue

        image_stem = f"{sequence}_{image_path.stem}"
        image_dest = image_output / f"{image_stem}.jpg"
        label_dest = label_output / f"{image_stem}.txt"

        labels = []
        target_list = elem.find("target_list")

        if target_list is not None:
            for target in target_list.findall("target"):

                box = target.find("box")
                attribute = target.find("attribute")

                if box is None or attribute is None:
                    continue

                vehicle_type = attribute.get("vehicle_type")

                if vehicle_type not in CLASSES:
                    continue

                left = float(box.get("left"))
                top = float(box.get("top"))
                width = float(box.get("width"))
                height = float(box.get("height"))

                x1 = max(0.0, left)
                y1 = max(0.0, top)
                x2 = min(float(IMAGE_WIDTH), left + width)
                y2 = min(float(IMAGE_HEIGHT), top + height)

                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                if center_is_ignored(cx, cy, ignored_regions):
                    continue

                normalized = (
                    cx / IMAGE_WIDTH,
                    cy / IMAGE_HEIGHT,
                    (x2 - x1) / IMAGE_WIDTH,
                    (y2 - y1) / IMAGE_HEIGHT,
                )

                class_id = CLASSES[vehicle_type]

                labels.append(
                    f"{class_id} " +
                    " ".join(f"{v:.6f}" for v in normalized)
                )

                stats[vehicle_type] += 1

        if not image_dest.exists():
            try:
                os.link(image_path, image_dest)
            except OSError:
                shutil.copy2(image_path, image_dest)

        label_dest.write_text("\n".join(labels), encoding="utf-8")

        stats["frames"] += 1

        if stats["frames"] % 5000 == 0:
            print(f"{sequence} | {split}: {stats['frames']} frames")

        root.remove(elem)

    return stats


def main():
    prepare_directories()

    train_xml = sorted((ANNOTATIONS / "train").glob("*.xml"))
    test_xml = sorted((ANNOTATIONS / "test").glob("*.xml"))

    random.seed(RANDOM_SEED)

    train_sequences = [p.stem for p in train_xml]

    val_sequences = set(
        random.sample(train_sequences, VAL_SEQUENCE_COUNT)
    )

    totals = {}

    for xml_path in train_xml:
        split = "val" if xml_path.stem in val_sequences else "train"

        print(f"\nProcessing {xml_path.stem} -> {split}")

        stats = process_sequence(xml_path, split)
        totals.setdefault(split, Counter()).update(stats)

    for xml_path in test_xml:
        print(f"\nProcessing {xml_path.stem} -> test")

        stats = process_sequence(xml_path, "test")
        totals.setdefault("test", Counter()).update(stats)

    print("\n========== DATASET SUMMARY ==========")

    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()}")
        for key, value in totals.get(split, {}).items():
            print(f"{key}: {value}")

    print("\nClasses:", CLASSES)
    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
