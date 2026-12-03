from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection import MeanAveragePrecision

from src.faster_rcnn.dataset import PlateDataset


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = ROOT / "models" / "faster_rcnn" / "faster_rcnn_final.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1
IOU_THRESHOLD = 0.50


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model():
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes=2
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(DEVICE)


def calculate_precision_recall(predictions, targets):
    detections = []
    total_ground_truths = 0

    for image_index, (prediction, target) in enumerate(
        zip(predictions, targets)
    ):
        gt_boxes = target["boxes"]
        total_ground_truths += len(gt_boxes)

        for box, score in zip(
            prediction["boxes"],
            prediction["scores"]
        ):
            detections.append({
                "image_index": image_index,
                "box": box,
                "score": float(score)
            })

    detections.sort(key=lambda item: item["score"], reverse=True)

    matched = {
        i: set() for i in range(len(targets))
    }

    true_positives = []
    false_positives = []

    for detection in detections:
        image_index = detection["image_index"]
        pred_box = detection["box"]
        gt_boxes = targets[image_index]["boxes"]

        if len(gt_boxes) == 0:
            true_positives.append(0)
            false_positives.append(1)
            continue

        x1 = torch.maximum(pred_box[0], gt_boxes[:, 0])
        y1 = torch.maximum(pred_box[1], gt_boxes[:, 1])
        x2 = torch.minimum(pred_box[2], gt_boxes[:, 2])
        y2 = torch.minimum(pred_box[3], gt_boxes[:, 3])

        intersection = (
            (x2 - x1).clamp(min=0) *
            (y2 - y1).clamp(min=0)
        )

        pred_area = (
            (pred_box[2] - pred_box[0]) *
            (pred_box[3] - pred_box[1])
        )

        gt_area = (
            (gt_boxes[:, 2] - gt_boxes[:, 0]) *
            (gt_boxes[:, 3] - gt_boxes[:, 1])
        )

        union = pred_area + gt_area - intersection
        ious = intersection / union.clamp(min=1e-7)

        for gt_index in torch.argsort(ious, descending=True):
            gt_index = int(gt_index)

            if (
                ious[gt_index] >= IOU_THRESHOLD
                and gt_index not in matched[image_index]
            ):
                matched[image_index].add(gt_index)
                true_positives.append(1)
                false_positives.append(0)
                break
        else:
            true_positives.append(0)
            false_positives.append(1)

    if not detections or total_ground_truths == 0:
        return 0.0, 0.0, 0.0

    tp = torch.tensor(true_positives).cumsum(0).float()
    fp = torch.tensor(false_positives).cumsum(0).float()

    recalls = tp / total_ground_truths
    precisions = tp / (tp + fp).clamp(min=1e-7)

    f1_scores = (
        2 * precisions * recalls /
        (precisions + recalls).clamp(min=1e-7)
    )

    best_index = torch.argmax(f1_scores)

    return (
        precisions[best_index].item(),
        recalls[best_index].item(),
        f1_scores[best_index].item()
    )


def evaluate():
    print("Device:", DEVICE)
    print("Loading validation dataset...")

    dataset = PlateDataset("test")
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    print("Validation images:", len(dataset))

    print("Loading Faster R-CNN checkpoint...")
    model = build_model()
    model.eval()

    metric = MeanAveragePrecision(
    box_format="xyxy",
    iou_type="bbox",
    backend="faster_coco_eval"
)

    all_predictions = []
    all_targets = []

    inference_times = []

    print("Starting validation...")

    with torch.inference_mode():
        for index, (images, targets) in enumerate(loader):

            images = [image.to(DEVICE) for image in images]

            start = time.perf_counter()
            outputs = model(images)
            elapsed = time.perf_counter() - start

            inference_times.append(elapsed / len(images))

            predictions = []

            for output in outputs:
                keep = output["labels"] == 1

                predictions.append({
                    "boxes": output["boxes"][keep].cpu(),
                    "scores": output["scores"][keep].cpu(),
                    "labels": output["labels"][keep].cpu()
                })

            clean_targets = [
                {
                    "boxes": target["boxes"].cpu(),
                    "labels": target["labels"].cpu()
                }
                for target in targets
            ]

            metric.update(predictions, clean_targets)

            all_predictions.extend(predictions)
            all_targets.extend(clean_targets)

            if (index + 1) % 20 == 0:
                print(f"Processed {index + 1}/{len(dataset)} images")

    results = metric.compute()

    precision, recall, f1 = calculate_precision_recall(
        all_predictions,
        all_targets
    )

    print("\n========== FASTER R-CNN VALIDATION RESULTS ==========")
    print(f"mAP@50:       {results['map_50'].item():.4f}")
    print(f"mAP@50-95:    {results['map'].item():.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"Best F1:      {f1:.4f}")
    print(f"Inference:    {sum(inference_times) / len(inference_times) * 1000:.2f} ms/image")
    print("=====================================================")


if __name__ == "__main__":
    evaluate()
