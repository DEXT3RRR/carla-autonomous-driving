
import io
import sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.navigation_cnn import NavigationCNN

app = Flask(__name__)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

CHECKPOINT = ROOT / "models" / "navigation_cnn_pdd.pth"

# Load our trained model once when the server starts.
checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model = NavigationCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

WAYPOINT_MEAN = np.array(
    checkpoint["waypoint_mean"], dtype=np.float32
)
WAYPOINT_STD = np.array(
    checkpoint["waypoint_std"], dtype=np.float32
)

preprocess = transforms.Compose([
    transforms.Resize((66, 200)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3)
])


@app.get("/health")
def health():
    return jsonify({
        "status": "ready",
        "device": str(DEVICE),
        "model": "NavigationCNN"
    })


@app.post("/predict")
def predict():
    try:
        if "image" not in request.files:
            return jsonify({
                "error": "Missing image"
            }), 400

        waypoint_values = request.form.get("waypoints")
        if waypoint_values is None:
            return jsonify({
                "error": "Missing waypoints"
            }), 400

        import json
        waypoints = np.array(
            json.loads(waypoint_values),
            dtype=np.float32
        )

        if waypoints.shape != (4,):
            return jsonify({
                "error": "Expected four waypoint coordinates"
            }), 400

        if not np.isfinite(waypoints).all():
            return jsonify({
                "error": "Non-finite waypoint coordinates"
            }), 400

        image_bytes = request.files["image"].read()
        with Image.open(io.BytesIO(image_bytes)) as img:
            image_tensor = preprocess(
                img.convert("RGB")
            )

        normalized_waypoints = (
            waypoints - WAYPOINT_MEAN
        ) / WAYPOINT_STD

        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        waypoint_tensor = torch.tensor(
            normalized_waypoints,
            dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            steering = model(
                image_tensor, waypoint_tensor
            ).item()

        steering = float(np.clip(steering, -1.0, 1.0))

        return jsonify({
            "steering": steering
        })

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    print("Loading navigation-aware CNN...")
    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)
    print("Starting inference server on localhost:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=False
    )
