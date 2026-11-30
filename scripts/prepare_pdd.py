
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "PDD"
OUTPUT = ROOT / "data" / "pdd_splits"

rows = []
missing_labels = 0
invalid_labels = 0

print("Preparing PDD expert-steering dataset...")

for metrics_path in sorted(DATASET.rglob("metric_info.json")):
    scenario = metrics_path.parent.parent
    images_dir = scenario / "images"

    if not images_dir.is_dir():
        continue

    with open(metrics_path) as file:
        info = json.load(file)

    scenario_id = str(scenario.relative_to(DATASET))
    driver_id = scenario.relative_to(DATASET).parts[0]

    for image_path in sorted(images_dir.glob("*.jpg")):
        step = image_path.stem

        record = info.get(str(int(step) * 5))

        if record is None or "expert_control_steer" not in record:
            missing_labels += 1
            continue

        steering = float(record["expert_control_steer"])

        if not math.isfinite(steering):
            invalid_labels += 1
            continue

        # CARLA expects steering commands within [-1, 1].
        steering = max(-1.0, min(1.0, steering))

        target = record.get("target_point")
        next_target = record.get("target_point_next")

        if (
            not isinstance(target, (list, tuple))
            or not isinstance(next_target, (list, tuple))
            or len(target) < 2
            or len(next_target) < 2
        ):
            continue

        rows.append({
            "image": str(image_path.relative_to(ROOT)),
            "steering": steering,
            "speed": float(record.get("speed", 0)),
            "step": int(step),
            "driver": driver_id,
            "scenario": scenario_id,
            "target_x": float(target[0]),
            "target_y": float(target[1]),
            "next_target_x": float(next_target[0]),
            "next_target_y": float(next_target[1])
        })

if not rows:
    raise RuntimeError("No valid image/expert-steering pairs found.")

df = pd.DataFrame(rows)
df = df.drop_duplicates(subset=["image"])
df = df.sort_values(["scenario", "step"]).reset_index(drop=True)

print("\nDATASET SUMMARY")
print("-" * 45)
print("Valid image-label pairs:", len(df))
print("Scenarios:", df.scenario.nunique())
print("Drivers:", df.driver.nunique())
print("Missing expert labels:", missing_labels)
print("Invalid expert labels:", invalid_labels)

s = df["steering"]

print("\nSTEERING DISTRIBUTION")
print(f"Straight: {(s.abs() < 0.05).mean():.1%}")
print(
    f"Moderate: {((s.abs() >= 0.05) & (s.abs() < 0.2)).mean():.1%}"
)
print(f"Sharp: {(s.abs() >= 0.2).mean():.1%}")
print(f"Range: {s.min():.4f} to {s.max():.4f}")

# Keep entire scenarios in separate splits.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, remaining_idx = next(
    splitter.split(df, groups=df["scenario"])
)

train_df = df.iloc[train_idx]
remaining_df = df.iloc[remaining_idx]

splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    splitter2.split(
        remaining_df,
        groups=remaining_df["scenario"]
    )
)

val_df = remaining_df.iloc[val_idx]
test_df = remaining_df.iloc[test_idx]

OUTPUT.mkdir(parents=True, exist_ok=True)

for name, subset in [
    ("train", train_df),
    ("val", val_df),
    ("test", test_df)
]:
    subset.to_csv(OUTPUT / f"{name}.csv", index=False)

    print(
        f"{name.upper()}: "
        f"{len(subset)} images | "
        f"{subset.scenario.nunique()} scenarios"
    )

print("\nSaved new manifests to:", OUTPUT)
