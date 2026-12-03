
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "ua_detrac"

ANNOTATION_DIRS = [
    DATA_DIR / "raw" / "annotations" / "train",
    DATA_DIR / "raw" / "annotations" / "test",
]


def inspect_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    print(f"\nFile: {xml_path.name}")
    print(f"Root tag: {root.tag}")
    print("First XML elements:")

    for child in list(root)[:5]:
        print(f"  {child.tag}: {child.attrib}")

        for subchild in list(child)[:3]:
            print(f"    {subchild.tag}: {subchild.attrib}")


def main():
    for directory in ANNOTATION_DIRS:
        print(f"\n{'=' * 50}")
        print(f"Directory: {directory}")
        print(f"Exists: {directory.exists()}")

        if not directory.exists():
            continue

        xml_files = list(directory.rglob("*.xml"))
        print(f"XML files found: {len(xml_files)}")

        if xml_files:
            inspect_xml(xml_files[0])


if __name__ == "__main__":
    main()
