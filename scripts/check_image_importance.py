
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

COLUMNS = [
    "target_x", "target_y",
    "next_target_x", "next_target_y"
]

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    checkpoint = torch.load(
        ROOT / "models/navigation_cnn_pdd.pth",
        map_location=device,
        weights_only=True
    )

    model = NavigationCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = np.array(checkpoint["waypoint_mean"], dtype=np.float32)
    std = np.array(checkpoint["waypoint_std"], dtype=np.float32)

    df = pd.read_csv(ROOT / "data/pdd_splits/test.csv")

    transform = transforms.Compose([
        transforms.Resize((66, 200)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])

    normal_predictions = []
    blank_predictions = []
    labels = []

    with torch.inference_mode():
        for _, row in df.iterrows():
            with Image.open(ROOT / row["image"]) as img:
                image = transform(img.convert("RGB"))

            image = image.unsqueeze(0).to(device)
            blank_image = torch.zeros_like(image)

            waypoint = row[COLUMNS].to_numpy(dtype=np.float32)
            waypoint = (waypoint - mean) / std
            waypoint = torch.tensor(
                waypoint, dtype=torch.float32
            ).unsqueeze(0).to(device)

            normal_predictions.append(
                model(image, waypoint).item()
            )
            blank_predictions.append(
                model(blank_image, waypoint).item()
            )
            labels.append(float(row["steering"]))

    labels = np.array(labels)
    normal = np.array(normal_predictions)
    blank = np.array(blank_predictions)

    print("\nIMAGE IMPORTANCE RESULTS")
    print("-" * 40)
    print(
        "Normal images MAE:",
        round(np.mean(np.abs(normal - labels)), 5)
    )
    print(
        "Blank images MAE:",
        round(np.mean(np.abs(blank - labels)), 5)
    )

    print(
        "Mean prediction change:",
        round(np.mean(np.abs(normal - blank)), 5)
    )

if __name__ == "__main__":
    main()
