
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.navigation_cnn import NavigationCNN

WAYPOINT_COLUMNS = [
    "target_x",
    "target_y",
    "next_target_x",
    "next_target_y",
]


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    splits_dir = ROOT / "data/pdd_splits"
    train_df = pd.read_csv(splits_dir / "train.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    # Verify scenario-level separation.
    overlap = set(train_df.scenario) & set(test_df.scenario)
    if overlap:
        raise RuntimeError("Train/test scenario overlap detected.")

    checkpoint = torch.load(
        ROOT / "models/navigation_cnn_pdd.pth",
        map_location=device,
        weights_only=True,
    )

    model = NavigationCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = np.array(
        checkpoint["waypoint_mean"], dtype=np.float32
    )
    std = np.array(
        checkpoint["waypoint_std"], dtype=np.float32
    )

    preprocess = transforms.Compose([
        transforms.Resize((66, 200)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    predictions = []

    print("Device:", device)
    print("Evaluating", len(test_df), "test images...")

    with torch.inference_mode():
        for _, row in test_df.iterrows():
            with Image.open(ROOT / row["image"]) as img:
                image = preprocess(img.convert("RGB"))

            waypoints = row[WAYPOINT_COLUMNS].to_numpy(
                dtype=np.float32
            )
            waypoints = (waypoints - mean) / std

            image = image.unsqueeze(0).to(device)
            waypoints = torch.tensor(
                waypoints, dtype=torch.float32
            ).unsqueeze(0).to(device)

            prediction = model(image, waypoints).item()
            predictions.append(prediction)

    actual = test_df.steering.to_numpy(dtype=np.float32)
    predicted = np.array(predictions, dtype=np.float32)

    def score(name, values):
        errors = values - actual
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        print(f"{name:22} MAE={mae:.5f} RMSE={rmse:.5f}")

    print("\nOVERALL TEST RESULTS")
    print("-" * 55)

    score("Navigation CNN", predicted)
    score("Zero steering", np.zeros_like(actual))
    score(
        "Training-mean steering",
        np.full_like(actual, train_df.steering.mean()),
    )

    print("\nERROR BY STEERING MAGNITUDE")
    print("-" * 55)

    for name, mask in [
        ("Straight", np.abs(actual) < 0.05),
        (
            "Moderate",
            (np.abs(actual) >= 0.05)
            & (np.abs(actual) < 0.2),
        ),
        ("Sharp", np.abs(actual) >= 0.2),
    ]:
        if not mask.any():
            continue

        mae = np.abs(predicted[mask] - actual[mask]).mean()
        print(
            f"{name:10} N={mask.sum():4d} "
            f"Navigation CNN MAE={mae:.5f}"
        )

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    test_df["predicted_steering"] = predicted
    test_df["absolute_error"] = np.abs(predicted - actual)
    test_df.to_csv(
        results / "navigation_test_predictions.csv",
        index=False,
    )

    print("\nSaved results/navigation_test_predictions.csv")


if __name__ == "__main__":
    main()
