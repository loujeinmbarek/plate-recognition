from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.faster_rcnn.dataset import PlateDataset


ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 10
BATCH_SIZE = 1
LEARNING_RATE = 0.005

CHECKPOINT_DIR = ROOT / "models" / "faster_rcnn"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "faster_rcnn_final.pth"


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model():

    # Load pretrained Faster R-CNN.
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    )

    # Two classes: background (0) and license plate (1).
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes=2,
    )

    return model


def train():

    print("Device:", DEVICE)

    train_dataset = PlateDataset("train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = build_model().to(DEVICE)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=0.0005,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.1,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )

    print("\nStarting Faster R-CNN training...\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for batch_index, (images, targets) in enumerate(train_loader):

            images = [image.to(DEVICE) for image in images]

            targets = [
                {
                    key: value.to(DEVICE)
                    for key, value in target.items()
                }
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):

                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(losses):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch + 1}, "
                    f"batch {batch_index + 1}"
                )

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += losses.item()

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{EPOCHS}] "
                    f"Batch [{batch_index + 1}/{len(train_loader)}] "
                    f"Loss: {losses.item():.4f}",
                    flush=True,
                )

        scheduler.step()

        average_loss = total_loss / len(train_loader)

        print(
            f"\nEpoch [{epoch + 1}/{EPOCHS}] "
            f"Average Loss: {average_loss:.4f}\n",
            flush=True,
        )

        # Save a checkpoint after every epoch.
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "average_loss": average_loss,
            },
            CHECKPOINT_PATH,
        )

    print("Training completed!")
    print("Checkpoint saved to:", CHECKPOINT_PATH)


if __name__ == "__main__":
    train()
