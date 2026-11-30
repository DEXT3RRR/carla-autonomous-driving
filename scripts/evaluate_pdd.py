
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cnn import SteeringCNN


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    splits = ROOT / "data" / "pdd_splits"
    train = pd.read_csv(splits / "train.csv")
    test = pd.read_csv(splits / "test.csv")

    # Check that entire scenarios are held out.
    overlap = set(train["scenario"]) & set(test["scenario"])
    if overlap:
        raise RuntimeError("Train/test scenario leakage detected!")

    model = SteeringCNN().to(device)
    model.load_state_dict(
        torch.load(
            ROOT / "models" / "steering_cnn_pdd.pth",
            map_location=device,
            weights_only=True
        )
    )
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((66, 200)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    predictions = []

    print("Device:", device)
    print("Testing", len(test), "unseen images...")

    with torch.inference_mode():
        for path in test["image"]:
            with Image.open(ROOT / path) as img:
                image = preprocess(img.convert("RGB"))

            image = image.unsqueeze(0).to(device)
            predictions.append(model(image).item())

    y = test["steering"].to_numpy(dtype=float)
    pred = np.asarray(predictions)

    # Reference baselines.
    zero = np.zeros_like(y)
    train_mean = np.full_like(
        y, train["steering"].mean()
    )

    def metrics(name, prediction):
        error = prediction - y
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error ** 2))
        print(
            f"{name:22s} "
            f"MAE={mae:.5f}  RMSE={rmse:.5f}"
        )

    print("\nOVERALL RESULTS")
    print("-" * 55)
    metrics("CNN", pred)
    metrics("Zero steering", zero)
    metrics("Training-mean steering", train_mean)

    print("\nERROR BY STEERING MAGNITUDE")
    print("-" * 55)

    categories = [
        ("Straight (<0.05)", np.abs(y) < 0.05),
        ("Moderate (0.05-0.2)",
         (np.abs(y) >= 0.05) & (np.abs(y) < 0.2)),
        ("Sharp (>=0.2)", np.abs(y) >= 0.2)
    ]

    for name, mask in categories:
        if not mask.any():
            continue

        cnn_mae = np.mean(np.abs(pred[mask] - y[mask]))
        zero_mae = np.mean(np.abs(y[mask]))

        print(
            f"{name:22s} "
            f"N={mask.sum():4d} "
            f"CNN MAE={cnn_mae:.5f} "
            f"Zero MAE={zero_mae:.5f}"
        )

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    test["predicted_steering"] = pred
    test["absolute_error"] = np.abs(pred - y)

    test.to_csv(
        results / "pdd_test_predictions.csv",
        index=False
    )

    print("\nSaved results/pdd_test_predictions.csv")


if __name__ == "__main__":
    main()
