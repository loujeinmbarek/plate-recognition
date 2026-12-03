
from pathlib import Path
from ultralytics import YOLO
from multiprocessing import freeze_support

ROOT = Path(__file__).resolve().parents[2]

# Original dataset: same images for both models
DATA_YAML = ROOT / "data.yaml"

MODELS = {
    "baseline": ROOT / "runs/yolo11n_baseline-2/weights/best.pt",
    "enhanced_augmented": ROOT / "runs/yolo11n_enhanced_augmented-2/weights/best.pt",
}


def evaluate_models(split):

    for name, model_path in MODELS.items():

        print(f"\n{'=' * 50}")
        print(f"{split.upper()} EVALUATION: {name.upper()}")
        print(f"{'=' * 50}", flush=True)

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = YOLO(str(model_path))

        metrics = model.val(
            data=str(DATA_YAML),
            split=split,
            imgsz=640,
            batch=4,
            device=0,
            workers=0,
            project=str(ROOT / "runs" / f"final_{split}"),
            name=name,
            exist_ok=True,
            plots=True,
        )

        print(f"\n{name.upper()} {split.upper()} RESULTS")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall:    {metrics.box.mr:.4f}")
        print(f"mAP50:     {metrics.box.map50:.4f}")
        print(f"mAP50-95:  {metrics.box.map:.4f}")


if __name__ == "__main__":
    freeze_support()

evaluate_models("test")