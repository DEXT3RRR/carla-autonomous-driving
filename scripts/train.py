
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cnn import SteeringCNN


class DrivingDataset(Dataset):
    def __init__(self, runs):
        self.samples = []

        for run in runs:
            run_dir = ROOT / "data" / run
            df = pd.read_csv(run_dir / "driving_data.csv")

            for _, row in df.iterrows():
                self.samples.append((
                    run_dir / row["image"],
                    float(row["steering"])
                ))

        self.transform = transforms.Compose([
            transforms.Resize((66, 200)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, steering = self.samples[index]

        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        return image, torch.tensor(
            steering, dtype=torch.float32
        )


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Training on:", device)

    train_data = DrivingDataset(["run_003", "run_004"])
    val_data = DrivingDataset(["run_005"])

    train_loader = DataLoader(
        train_data, batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        val_data, batch_size=32, shuffle=False
    )

    print("Training samples:", len(train_data))
    print("Validation samples:", len(val_data))

    model = SteeringCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")

    for epoch in range(15):
        model.train()
        total_train_loss = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(images)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * len(images)

        avg_train = total_train_loss / len(train_data)

        model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)

                predictions = model(images)
                loss = criterion(predictions, targets)

                total_val_loss += loss.item() * len(images)

        avg_val = total_val_loss / len(val_data)

        train_losses.append(avg_train)
        val_losses.append(avg_val)

        print(
            f"Epoch {epoch + 1:02d}/15 | "
            f"Train MSE: {avg_train:.5f} | "
            f"Val MSE: {avg_val:.5f}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val

            torch.save(
                model.state_dict(),
                ROOT / "models" / "steering_cnn.pth"
            )

    # Save training curve.
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training MSE")
    plt.plot(val_losses, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("CARLA Steering CNN Training")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "training_loss.png", dpi=150
    )

    print("Best validation MSE:", best_val_loss)
    print("Model saved to models/steering_cnn.pth")


if __name__ == "__main__":
    main()
