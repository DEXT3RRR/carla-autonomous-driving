
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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

    # Load our best trained CNN.
    model = SteeringCNN().to(device)
    model.load_state_dict(
        torch.load(
            ROOT / "models" / "steering_cnn.pth",
            map_location=device,
            weights_only=True
        )
    )
    model.eval()

    # This run was never used during training or validation.
    run_dir = ROOT / "data" / "run_006"
    data = pd.read_csv(run_dir / "driving_data.csv")

    preprocess = transforms.Compose([
        transforms.Resize((66, 200)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    predictions = []
    actual = data["steering"].to_numpy(dtype=float)

    print(f"Evaluating {len(data)} unseen images...")

    with torch.no_grad():
        for image_path in data["image"]:
            image = Image.open(
                run_dir / image_path
            ).convert("RGB")

            tensor = preprocess(image)
            tensor = tensor.unsqueeze(0).to(device)

            prediction = model(tensor).item()
            predictions.append(prediction)

    predictions = np.array(predictions)

    mae = np.mean(np.abs(predictions - actual))
    rmse = np.sqrt(np.mean((predictions - actual) ** 2))

    # Simple reference: always predict straight steering.
    baseline_mae = np.mean(np.abs(actual))

    print("\nTEST RESULTS")
    print("-" * 35)
    print(f"Samples: {len(actual)}")
    print(f"CNN MAE: {mae:.5f}")
    print(f"CNN RMSE: {rmse:.5f}")
    print(f"Zero-steering baseline MAE: {baseline_mae:.5f}")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    # Save predictions for later analysis.
    data["predicted_steering"] = predictions
    data["absolute_error"] = np.abs(predictions - actual)
    data.to_csv(
        results / "test_predictions.csv",
        index=False
    )

    # Plot actual versus predicted steering.
    plt.figure(figsize=(11, 5))
    plt.plot(actual, label="BasicAgent steering")
    plt.plot(
        predictions,
        label="CNN predicted steering",
        alpha=0.8
    )
    plt.xlabel("Test image index")
    plt.ylabel("Normalized steering command")
    plt.title("CNN vs. BasicAgent — Unseen Route")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        results / "steering_comparison.png",
        dpi=160
    )
    plt.close()

    print("\nSaved:")
    print("results/test_predictions.csv")
    print("results/steering_comparison.png")


if __name__ == "__main__":
    main()

