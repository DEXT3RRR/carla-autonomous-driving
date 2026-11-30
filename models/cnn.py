
import torch
import torch.nn as nn


class SteeringCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.Flatten()
        )

        # Determine flattened feature size automatically.
        with torch.no_grad():
            sample = torch.zeros(1, 3, 66, 200)
            feature_size = self.features(sample).shape[1]

        self.regressor = nn.Sequential(
            nn.Linear(feature_size, 100),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x).squeeze(-1)
