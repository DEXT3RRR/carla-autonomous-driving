
import argparse
import json
import queue
import struct
import urllib.request

import carla
from agents.navigation.basic_agent import BasicAgent


SERVER = "http://127.0.0.1:5000"

# Approximate 5th-95th percentile ranges from PDD training data.
# Used for diagnostics only, not for modifying predictions.
PDD_RANGES = [
    (9.07, 51.84),     # target_x
    (-6.55, 7.19),     # target_y
    (13.18, 101.08),   # next_target_x
    (-25.49, 18.82),   # next_target_y
]


def image_to_bmp(image):
    """Convert CARLA BGRA camera data into a BMP image."""

    pixels = bytes(image.raw_data)
    width = image.width
    height = image.height

    header = struct.pack(
        "<2sIHHI",
        b"BM",
        54 + len(pixels),
        0,
        0,
        54,
    )

    dib = struct.pack(
        "<IiiHHIIiiII",
        40,
        width,
        -height,
        1,
        32,
        0,
        len(pixels),
        2835,
        2835,
        0,
        0,
    )

    return header + dib + pixels


def interpolate_location(a, b, fraction):
    """Find a point between two CARLA locations."""

    return carla.Location(
        x=a.x + (b.x - a.x) * fraction,
        y=a.y + (b.y - a.y) * fraction,
        z=a.z + (b.z - a.z) * fraction,
    )


def get_route_waypoints(
    agent,
    vehicle,
    first_distance=25.0,
    second_distance=50.0,
):
    """
    Select points at distances along the planned route.

    Return vehicle-relative coordinates:
        [forward_1, right_1, forward_2, right_2]

    These are approximations of PDD navigation inputs.
    """

    plan = list(agent._local_planner.get_plan())

    if not plan:
        return None

    transform = vehicle.get_transform()

    origin = transform.location
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()

    route_locations = [origin]

    for waypoint, _ in plan:
        route_locations.append(waypoint.transform.location)

    target_distances = [first_distance, second_distance]
    selected = []

    traveled = 0.0
    previous = route_locations[0]

    for current in route_locations[1:]:
        segment_length = previous.distance(current)

        if segment_length < 1e-6:
            previous = current
            continue

        new_distance = traveled + segment_length

        while (
            len(selected) < 2
            and target_distances[len(selected)] <= new_distance
        ):
            target_distance = target_distances[len(selected)]

            fraction = (
                target_distance - traveled
            ) / segment_length

            fraction = max(0.0, min(1.0, fraction))

            selected.append(
                interpolate_location(previous, current, fraction)
            )

        traveled = new_distance
        previous = current

        if len(selected) == 2:
            break

    if len(selected) != 2:
        return None

    result = []

    for position in selected:
        delta = position - origin

        local_x = (
            delta.x * forward.x
            + delta.y * forward.y
            + delta.z * forward.z
        )

        local_y = (
            delta.x * right.x
            + delta.y * right.y
            + delta.z * right.z
        )

        result.extend([float(local_x), float(local_y)])

    return result


def check_waypoints(waypoints):
    """Report coordinates outside PDD's central training ranges."""

    names = [
        "target_x",
        "target_y",
        "next_target_x",
        "next_target_y",
    ]

    warnings = []

    for name, value, bounds in zip(
        names, waypoints, PDD_RANGES
    ):
        low, high = bounds

        if not low <= value <= high:
            warnings.append(
                f"{name}={value:.2f} "
                f"(PDD 5-95%: {low:.2f} to {high:.2f})"
            )

    return warnings


def predict(image, waypoints):
    """Send camera image and waypoints to the local CNN server."""

    boundary = "carla-shadow-boundary"
    image_bytes = image_to_bmp(image)

    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="waypoints"\r\n'
        "\r\n"
        f"{json.dumps(waypoints)}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; '
        'name="image"; filename="camera.bmp"\r\n'
        "Content-Type: image/bmp\r\n"
        "\r\n"
    ).encode()

    body += image_bytes
    body += f"\r\n--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        SERVER + "/predict",
        data=body,
        headers={
            "Content-Type":
                f"multipart/form-data; boundary={boundary}"
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request, timeout=15
    ) as response:
        result = json.load(response)

    return float(result["steering"])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--interval", type=int, default=10)

    parser.add_argument(
        "--first-distance",
        type=float,
        default=25.0
    )

    parser.add_argument(
        "--second-distance",
        type=float,
        default=50.0
    )

    args = parser.parse_args()

    if (
        args.first_distance <= 0
        or args.second_distance <= args.first_distance
        or args.interval <= 0
    ):
        parser.error(
            "Distances must be positive and increasing; "
            "interval must be positive."
        )

    with urllib.request.urlopen(
        SERVER + "/health", timeout=10
    ) as response:
        print(
            "Inference server:",
            response.read().decode(),
            flush=True,
        )

    client = carla.Client("localhost", 2000)
    client.set_timeout(30)

    world = client.get_world()
    original_settings = world.get_settings()

    vehicle = None
    camera = None
    collision_sensor = None

    images = queue.Queue()
    collisions = []
    prediction_count = 0

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05

        world.apply_settings(settings)

        spawns = world.get_map().get_spawn_points()

        blueprint = world.get_blueprint_library().find(
            "vehicle.tesla.model3"
        )

        vehicle = world.spawn_actor(blueprint, spawns[0])

        world.tick()

        camera_bp = world.get_blueprint_library().find(
            "sensor.camera.rgb"
        )

        camera_bp.set_attribute("image_size_x", "320")
        camera_bp.set_attribute("image_size_y", "180")
        camera_bp.set_attribute("fov", "90")

        camera = world.spawn_actor(
            camera_bp,
            carla.Transform(
                carla.Location(x=1.5, z=2.0)
            ),
            attach_to=vehicle,
        )

        camera.listen(images.put)

        collision_bp = world.get_blueprint_library().find(
            "sensor.other.collision"
        )

        collision_sensor = world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=vehicle,
        )

        collision_sensor.listen(
            lambda event: collisions.append(event.frame)
        )

        agent = BasicAgent(vehicle, target_speed=20)

        destination = max(
            spawns,
            key=lambda point: point.location.distance(
                spawns[0].location
            ),
        )

        agent.set_destination(destination.location)

        spectator = world.get_spectator()

        print("\nStarting shadow driving...")
        print("Controller: BasicAgent ONLY")
        print("CNN: Observation mode")
        print(
            "Lookahead distances:",
            args.first_distance,
            "and",
            args.second_distance,
            "meters\n",
            flush=True,
        )

        for tick in range(args.ticks):
            frame_id = world.tick()

            while True:
                image = images.get(timeout=20)

                if image.frame == frame_id:
                    break

                if image.frame > frame_id:
                    raise RuntimeError(
                        "Camera frame synchronization failed."
                    )

            if collisions:
                print("Collision detected. Stopping.")
                break

            control = agent.run_step()
            speed = vehicle.get_velocity().length() * 3.6

            if tick % args.interval == 0:
                waypoints = get_route_waypoints(
                    agent,
                    vehicle,
                    args.first_distance,
                    args.second_distance,
                )

                if waypoints is None:
                    print(
                        f"Tick {tick:04d}: "
                        "Insufficient route waypoints.",
                        flush=True,
                    )
                else:
                    warnings = check_waypoints(waypoints)

                    cnn_steer = predict(image, waypoints)
                    prediction_count += 1

                    difference = abs(
                        cnn_steer - control.steer
                    )

                    print(
                        f"Tick {tick:04d} | "
                        f"Speed {speed:5.1f} km/h | "
                        f"BasicAgent {control.steer:+.3f} | "
                        f"CNN {cnn_steer:+.3f} | "
                        f"Diff {difference:.3f}",
                        flush=True,
                    )

                    print(
                        "  Waypoints:",
                        [round(x, 2) for x in waypoints],
                        flush=True,
                    )

                    if warnings:
                        print(
                            "  Outside PDD central range:",
                            flush=True,
                        )
                        for warning in warnings:
                            print("   -", warning, flush=True)
                    else:
                        print(
                            "  Waypoints within PDD central ranges",
                            flush=True,
                        )

            # The CNN NEVER controls the car in this test.
            vehicle.apply_control(control)

            transform = vehicle.get_transform()

            spectator.set_transform(
                carla.Transform(
                    transform.location
                    - 8 * transform.get_forward_vector()
                    + carla.Location(z=4),
                    carla.Rotation(
                        pitch=-15,
                        yaw=transform.rotation.yaw,
                    ),
                )
            )

            if agent.done():
                print("Destination reached.")
                break

        print(
            "\nShadow drive finished.",
            prediction_count,
            "CNN predictions received.",
            flush=True,
        )

    finally:
        for sensor in [camera, collision_sensor]:
            if sensor is not None:
                sensor.stop()
                sensor.destroy()

        if vehicle is not None:
            vehicle.destroy()

        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
