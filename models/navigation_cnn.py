
import torch
import torch.nn as nn


class NavigationCNN(nn.Module):
    """
    Navigation-aware CNN for CARLA steering prediction.

    Inputs:
        image: Tensor of shape (batch, 3, 66, 200)
        waypoints: Tensor of shape (batch, 4)

    Output:
        steering: Tensor of shape (batch,)
                  values between -1 and 1
    """

    def __init__(self):
        super().__init__()

        # CNN extracts visual features from camera images.
        self.cnn = nn.Sequential(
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

        # After the convolution layers, the feature map
        # has shape (batch, 64, 1, 18).
        self.image_encoder = nn.Sequential(
            nn.Linear(64 * 1 * 18, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Process the two navigation waypoints:
        # [target_x, target_y, next_target_x, next_target_y]
        self.waypoint_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),

            nn.Linear(32, 32),
            nn.ReLU()
        )

        # Combine visual and navigation features
        # to predict the steering command.
        self.head = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, image, waypoints):
        visual_features = self.cnn(image)
        visual_features = self.image_encoder(visual_features)

        navigation_features = self.waypoint_encoder(waypoints)

        combined_features = torch.cat(
            [visual_features, navigation_features],
            dim=1
        )

        steering = self.head(combined_features)

        return steering.squeeze(1)
