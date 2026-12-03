from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = ROOT / "data/ua_detrac/processed/vehicle_data.yaml"
MODEL = "yolo11n.pt"

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading YOLO11n pretrained model...")
    model = YOLO(MODEL)

    print("\nStarting vehicle detection training...")

    model.train(
        data=str(DATA_YAML),
        epochs=30,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        patience=8,
        pretrained=True,
        optimizer="auto",
        seed=42,
        project=str(ROOT / "runs/vehicle_detection"),
        name="yolo11n_baseline",
        exist_ok=True,
        save=True,
        save_period=5,
        plots=True,
        cache=False,
        close_mosaic=10
    )

    print("\nTraining completed!")
