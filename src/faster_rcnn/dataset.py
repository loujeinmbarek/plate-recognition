
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "train": (
        ROOT / "data/augmented_dataset/images/train",
        ROOT / "data/augmented_dataset/labels/train",
    ),
    "val": (
        ROOT / "data/yolo_dataset/images/val",
        ROOT / "data/yolo_dataset/labels/val",
    ),
    "test": (
        ROOT / "data/yolo_dataset/images/test",
        ROOT / "data/yolo_dataset/labels/test",
    ),
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class PlateDataset(Dataset):

    def __init__(self, split):

        if split not in DATASETS:
            raise ValueError(f"Unknown split: {split}")

        self.image_dir, self.label_dir = DATASETS[split]

        if not self.image_dir.exists() or not self.label_dir.exists():
            raise FileNotFoundError(f"Dataset folders not found for {split}")

        self.images = sorted([
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")

        # Verify that every image has a corresponding annotation.
        for image_path in self.images:
            label_path = self.label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing annotation: {label_path}"
                )

        print(f"{split.upper()} dataset: {len(self.images)} images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        label_path = self.label_dir / f"{image_path.stem}.txt"

        # Read image and convert BGR to RGB.
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        height, width = image.shape[:2]

        boxes = []
        labels = []

        with open(label_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                values = line.split()

                if len(values) != 5:
                    raise ValueError(
                        f"Invalid annotation: {label_path}, "
                        f"line {line_number}"
                    )

                _, x_center, y_center, box_width, box_height = map(
                    float, values
                )

                # Convert normalized YOLO coordinates to pixel coordinates.
                x_center *= width
                y_center *= height
                box_width *= width
                box_height *= height

                x1 = x_center - box_width / 2
                y1 = y_center - box_height / 2
                x2 = x_center + box_width / 2
                y2 = y_center + box_height / 2

                boxes.append([x1, y1, x2, y2])

                # Faster R-CNN reserves label 0 for background.
                # Our only foreground class, LP, is therefore class 1.
                labels.append(1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        image = torch.from_numpy(image.copy()).permute(2, 0, 1)
        image = image.float() / 255.0

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
            "area": (
                (boxes[:, 2] - boxes[:, 0])
                * (boxes[:, 3] - boxes[:, 1])
            ),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }

        return image, target
