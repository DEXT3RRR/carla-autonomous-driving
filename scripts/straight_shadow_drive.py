
import argparse
import json
import math
import queue
import struct
import urllib.request

import carla
from agents.navigation.basic_agent import BasicAgent


SERVER = "http://127.0.0.1:5000"

PDD_RANGES = [
    (9.07, 51.84),
    (-6.55, 7.19),
    (13.18, 101.08),
    (-25.49, 18.82),
]


def angle_difference(a, b):
    return abs((a - b + 180) % 360 - 180)


def find_straight_roads(world):
    """Find spawn points with approximately 80m of straight road."""
    carla_map = world.get_map()
    spawn_points = carla_map.get_spawn_points()
    candidates = []

    for index, spawn in enumerate(spawn_points):
        waypoint = carla_map.get_waypoint(
            spawn.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )

        if waypoint is None or waypoint.is_junction:
            continue

        initial_yaw = waypoint.transform.rotation.yaw
        current = waypoint
        valid = True

        for _ in range(40):
            next_points = current.next(2.0)

            if len(next_points) != 1:
                valid = False
                break

            current = next_points[0]

            if current.is_junction:
                valid = False
                break

            yaw = current.transform.rotation.yaw

            if angle_difference(initial_yaw, yaw) > 5.0:
                valid = False
                break

        if valid:
            candidates.append((index, spawn, current))

    return candidates


def image_to_bmp(image):
    pixels = bytes(image.raw_data)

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
        image.width,
        -image.height,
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


def local_waypoints(vehicle, carla_map):
    """
    Select lane waypoints approximately 25m and 50m ahead.
    Returns vehicle-relative coordinates:
    [forward1, right1, forward2, right2].
    """
    transform = vehicle.get_transform()
    current = carla_map.get_waypoint(
        transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if current is None:
        return None

    chosen = []

    for _ in range(25):
        next_points = current.next(2.0)

        if len(next_points) != 1:
            return None

        current = next_points[0]

        if _ == 11:
            chosen.append(current.transform.location)

        if _ == 24:
            chosen.append(current.transform.location)

    origin = transform.location
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()

    values = []

    for location in chosen:
        delta = location - origin

        x = (
            delta.x * forward.x
            + delta.y * forward.y
            + delta.z * forward.z
        )

        y = (
            delta.x * right.x
            + delta.y * right.y
            + delta.z * right.z
        )

        values.extend([float(x), float(y)])

    return values


def predict(image, waypoints):
    boundary = "carla-straight-boundary"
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
    args = parser.parse_args()

    if args.ticks <= 0 or args.interval <= 0:
        parser.error("Ticks and interval must be positive.")

    with urllib.request.urlopen(
        SERVER + "/health",
        timeout=10
    ) as response:
        print(
            "Inference server:",
            response.read().decode(),
            flush=True
        )

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)

    world = client.get_world()
    carla_map = world.get_map()
    original_settings = world.get_settings()

    vehicle = None
    camera = None
    collision_sensor = None

    image_queue = queue.Queue()
    collisions = []
    differences = []

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        print("\nSearching for a straight road...", flush=True)
        candidates = find_straight_roads(world)

        print(
            f"Found {len(candidates)} candidate spawn points.",
            flush=True
        )

        if not candidates:
            raise RuntimeError(
                "No sufficiently straight spawn points found."
            )

        blueprint = world.get_blueprint_library().find(
            "vehicle.tesla.model3"
        )

        spawn_index = None
        destination = None

        for index, spawn, end_waypoint in candidates:
            vehicle = world.try_spawn_actor(blueprint, spawn)

            if vehicle is not None:
                spawn_index = index
                destination = end_waypoint.transform.location
                break

        if vehicle is None:
            raise RuntimeError(
                "All candidate spawn points are occupied."
            )

        print("Selected spawn index:", spawn_index, flush=True)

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
            attach_to=vehicle
        )

        camera.listen(image_queue.put)

        collision_bp = world.get_blueprint_library().find(
            "sensor.other.collision"
        )

        collision_sensor = world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=vehicle
        )

        collision_sensor.listen(
            lambda event: collisions.append(event.frame)
        )

        agent = BasicAgent(vehicle, target_speed=15)
        agent.set_destination(destination)

        spectator = world.get_spectator()

        print("\nStarting straight-road shadow test.")
        print("BasicAgent drives; CNN only predicts.\n", flush=True)

        for tick in range(args.ticks):
            frame_id = world.tick()

            while True:
                image = image_queue.get(timeout=20.0)

                if image.frame == frame_id:
                    break

                if image.frame > frame_id:
                    raise RuntimeError(
                        "Camera synchronization error."
                    )

            if collisions:
                print("Collision detected; stopping.", flush=True)
                break

            control = agent.run_step()

            if tick % args.interval == 0:
                waypoints = local_waypoints(
                    vehicle, carla_map
                )

                if waypoints is None:
                    print(
                        f"Tick {tick:04d}: "
                        "No unambiguous forward lane.",
                        flush=True
                    )
                else:
                    cnn = predict(image, waypoints)
                    diff = abs(cnn - control.steer)
                    differences.append(diff)

                    outside = [
                        i for i, (value, bounds)
                        in enumerate(zip(waypoints, PDD_RANGES))
                        if not bounds[0] <= value <= bounds[1]
                    ]

                    print(
                        f"Tick {tick:04d} | "
                        f"BasicAgent {control.steer:+.3f} | "
                        f"CNN {cnn:+.3f} | "
                        f"Diff {diff:.3f} | "
                        f"Waypoints "
                        f"{[round(v, 2) for v in waypoints]} | "
                        f"Outside ranges: {len(outside)}",
                        flush=True
                    )

            # Only BasicAgent controls the Tesla.
            vehicle.apply_control(control)

            transform = vehicle.get_transform()

            spectator.set_transform(
                carla.Transform(
                    transform.location
                    - 8 * transform.get_forward_vector()
                    + carla.Location(z=4),
                    carla.Rotation(
                        pitch=-15,
                        yaw=transform.rotation.yaw
                    )
                )
            )

            if agent.done():
                print("Destination reached.", flush=True)
                break

        if differences:
            mean_diff = sum(differences) / len(differences)

            print("\nTEST COMPLETE", flush=True)
            print("Predictions:", len(differences))
            print(
                f"Mean steering difference: {mean_diff:.4f}",
                flush=True
            )
        else:
            print(
                "Test ended without valid CNN predictions.",
                flush=True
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
