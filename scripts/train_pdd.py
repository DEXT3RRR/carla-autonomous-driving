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


class PDDDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

        self.transform = transforms.Compose([
            transforms.Resize((66, 200)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = ROOT / row["image"]
        steering = float(row["steering"])

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image, torch.tensor(steering, dtype=torch.float32)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_abs_error = 0.0
    total_count = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            predictions = model(images)

            loss = criterion(predictions, targets)

            total_loss += loss.item() * len(images)
            total_abs_error += torch.abs(predictions - targets).sum().item()
            total_count += len(images)

    avg_loss = total_loss / total_count
    avg_mae = total_abs_error / total_count

    return avg_loss, avg_mae


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Training on:", device)

    splits_dir = ROOT / "data" / "pdd_splits"

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"

    train_data = PDDDataset(train_csv)
    val_data = PDDDataset(val_csv)

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_data,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    print("Training samples:", len(train_data))
    print("Validation samples:", len(val_data))

    model = SteeringCNN().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []
    val_maes = []

    best_val_mae = float("inf")

    models_dir = ROOT / "models"
    results_dir = ROOT / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    epochs = 15

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(images)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * len(images)

        avg_train_loss = running_train_loss / len(train_data)

        avg_val_loss, avg_val_mae = evaluate(
            model, val_loader, criterion, device
        )

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_maes.append(avg_val_mae)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train MSE: {avg_train_loss:.5f} | "
            f"Val MSE: {avg_val_loss:.5f} | "
            f"Val MAE: {avg_val_mae:.5f}"
        )

        if avg_val_mae < best_val_mae:
            best_val_mae = avg_val_mae
            torch.save(
                model.state_dict(),
                models_dir / "steering_cnn_pdd.pth"
            )

    # Save training history
    history = pd.DataFrame({
        "epoch": list(range(1, epochs + 1)),
        "train_mse": train_losses,
        "val_mse": val_losses,
        "val_mae": val_maes
    })
    history.to_csv(results_dir / "pdd_training_history.csv", index=False)

    # Plot losses
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training MSE")
    plt.plot(val_losses, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("PDD CNN Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "pdd_training_loss.png", dpi=150)
    plt.close()

    # Plot validation MAE
    plt.figure(figsize=(8, 5))
    plt.plot(val_maes, label="Validation MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("PDD CNN Validation MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "pdd_validation_mae.png", dpi=150)
    plt.close()

    print("\nTraining complete.")
    print("Best validation MAE:", best_val_mae)
    print("Saved model to: models/steering_cnn_pdd.pth")
    print("Saved plots to: results/")


if __name__ == "__main__":
    main()