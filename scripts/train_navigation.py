
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.navigation_cnn import NavigationCNN

COLUMNS = [
    "target_x", "target_y",
    "next_target_x", "next_target_y"
]


class NavigationDataset(Dataset):
    def __init__(self, csv_path, mean, std):
        self.data = pd.read_csv(csv_path)
        self.mean = mean
        self.std = std

        self.transform = transforms.Compose([
            transforms.Resize((66, 200)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(ROOT / row["image"]) as img:
            image = self.transform(img.convert("RGB"))

        waypoints = row[COLUMNS].to_numpy(dtype=np.float32)
        waypoints = (waypoints - self.mean) / self.std

        steering = np.float32(row["steering"])

        return (
            image,
            torch.from_numpy(waypoints.astype(np.float32)),
            torch.tensor(steering),
        )


def evaluate(model, loader, device):
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0

    with torch.inference_mode():
        for images, waypoints, targets in loader:
            images = images.to(device)
            waypoints = waypoints.to(device)
            targets = targets.to(device)

            predictions = model(images, waypoints)
            errors = predictions - targets

            squared_error += errors.square().sum().item()
            absolute_error += errors.abs().sum().item()
            count += len(targets)

    return squared_error / count, absolute_error / count


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    split_dir = ROOT / "data/pdd_splits"
    train_frame = pd.read_csv(split_dir / "train.csv")
    val_frame = pd.read_csv(split_dir / "val.csv")

    # Normalize using training data only.
    train_waypoints = train_frame[COLUMNS].to_numpy(dtype=np.float32)
    mean = train_waypoints.mean(axis=0)
    std = train_waypoints.std(axis=0)
    std = np.maximum(std, 1e-6)

    train_data = NavigationDataset(
        split_dir / "train.csv", mean, std
    )
    val_data = NavigationDataset(
        split_dir / "val.csv", mean, std
    )

    train_loader = DataLoader(
        train_data, batch_size=64, shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=64, shuffle=False,
        num_workers=0
    )

    model = NavigationCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    checkpoint = ROOT / "models/navigation_cnn_pdd.pth"
    history_path = ROOT / "results/navigation_history.csv"
    history_path.parent.mkdir(exist_ok=True)

    print("Device:", device)
    print("Training samples:", len(train_data))
    print("Validation samples:", len(val_data))

    baseline = float(
        np.abs(
            val_frame["steering"].to_numpy()
            - train_frame["steering"].mean()
        ).mean()
    )
    print(f"Validation mean-steering baseline MAE: {baseline:.5f}")

    best_mae = float("inf")
    history = []

    for epoch in range(1, 21):
        model.train()
        total_loss = 0.0

        for images, waypoints, targets in train_loader:
            images = images.to(device)
            waypoints = waypoints.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(images, waypoints)
            loss = loss_fn(predictions, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)

        train_mse = total_loss / len(train_data)
        val_mse, val_mae = evaluate(model, val_loader, device)

        history.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_mae": val_mae,
        })

        print(
            f"Epoch {epoch:02d}/20 | "
            f"Train MSE: {train_mse:.5f} | "
            f"Val MSE: {val_mse:.5f} | "
            f"Val MAE: {val_mae:.5f}",
            flush=True,
        )

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({
                "model_state_dict": model.state_dict(),
                "waypoint_mean": mean.tolist(),
                "waypoint_std": std.tolist(),
                "waypoint_columns": COLUMNS,
                "epoch": epoch,
            }, checkpoint)

    pd.DataFrame(history).to_csv(history_path, index=False)

    print("\nTraining complete!")
    print(f"Best validation MAE: {best_mae:.5f}")
    print(f"Saved model: {checkpoint}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()
