
import argparse
import json
import queue
import struct
import urllib.request

import carla
from agents.navigation.basic_agent import BasicAgent


SERVER = "http://127.0.0.1:5000"

# Conservative limits for our first CNN-controlled test.
TARGET_SPEED = 10.0
MAX_STEERING = 0.25
MAX_LANE_OFFSET = 1.0
MAX_SPEED = 18.0


def find_straight_roads(world):
    """Find spawn points with approximately 80m of straight road."""

    carla_map = world.get_map()
    candidates = []

    for index, spawn in enumerate(carla_map.get_spawn_points()):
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
            difference = abs(
                (yaw - initial_yaw + 180) % 360 - 180
            )

            if difference > 5.0:
                valid = False
                break

        if valid:
            candidates.append((index, spawn, current))

    return candidates


def get_waypoints(vehicle, carla_map):
    """Return two future lane points in vehicle coordinates."""

    transform = vehicle.get_transform()

    current = carla_map.get_waypoint(
        transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if current is None:
        return None

    selected = []

    for step in range(25):
        next_points = current.next(2.0)

        if len(next_points) != 1:
            return None

        current = next_points[0]

        if step in (11, 24):
            selected.append(current.transform.location)

    origin = transform.location
    forward = transform.get_forward_vector()
    right = transform.get_right_vector()

    values = []

    for location in selected:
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


def get_lane_offset(vehicle, carla_map):
    """
    Measure signed distance from the nearest lane center.

    Returns:
        (offset, road_id, lane_id)
    """

    location = vehicle.get_location()

    waypoint = carla_map.get_waypoint(
        location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if waypoint is None:
        return None

    center = waypoint.transform.location
    right = waypoint.transform.get_right_vector()

    delta = location - center

    offset = (
        delta.x * right.x
        + delta.y * right.y
    )

    return float(offset), waypoint.road_id, waypoint.lane_id


def image_to_bmp(image):
    """Convert CARLA BGRA image bytes to BMP."""

    pixels = bytes(image.raw_data)

    header = struct.pack(
        "<2sIHHI",
        b"BM",
        54 + len(pixels),
        0,
        0,
        54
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
        0
    )

    return header + dib + pixels


def predict_steering(image, waypoints):
    """Request steering from the trained macOS CNN."""

    boundary = "carla-cnn-drive-boundary"
    image_bytes = image_to_bmp(image)

    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; '
        'name="waypoints"\r\n\r\n'
        f"{json.dumps(waypoints)}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; '
        'name="image"; filename="camera.bmp"\r\n'
        "Content-Type: image/bmp\r\n\r\n"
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
        method="POST"
    )

    with urllib.request.urlopen(
        request, timeout=15
    ) as response:
        result = json.load(response)

    return float(result["steering"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()

    if args.ticks <= 0 or args.interval <= 0:
        parser.error("Ticks and interval must be positive.")

    # Verify model server connectivity.
    with urllib.request.urlopen(
        SERVER + "/health",
        timeout=10
    ) as response:
        print(
            "CNN server:",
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

    predictions_count = 0
    offsets = []
    applied_steering = 0.0

    status = "tick_limit"

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        print("\nFinding straight road...", flush=True)

        candidates = find_straight_roads(world)

        if not candidates:
            raise RuntimeError("No straight road found.")

        blueprint = world.get_blueprint_library().find(
            "vehicle.tesla.model3"
        )

        destination = None
        spawn_index = None

        # Prefer the same spawn point used in our successful test.
        candidates.sort(
            key=lambda item: 0 if item[0] == 10 else 1
        )

        for index, spawn, end_waypoint in candidates:
            vehicle = world.try_spawn_actor(blueprint, spawn)

            if vehicle is not None:
                spawn_index = index
                destination = end_waypoint.transform.location
                break

        if vehicle is None:
            raise RuntimeError("Could not spawn Tesla.")

        print("Spawn index:", spawn_index, flush=True)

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

        # BasicAgent controls speed and braking.
        agent = BasicAgent(
            vehicle,
            target_speed=TARGET_SPEED
        )
        agent.set_destination(destination)

        initial_lane = get_lane_offset(vehicle, carla_map)

        if initial_lane is None:
            raise RuntimeError("Could not identify starting lane.")

        starting_road = initial_lane[1]
        starting_lane = initial_lane[2]

        spectator = world.get_spectator()

        print("\nCNN-CONTROLLED DRIVING TEST")
        print("-" * 45)
        print("Steering: CNN (limited to +/-0.25)")
        print("Throttle/brake: BasicAgent")
        print("Target speed: 10 km/h")
        print("Maximum lane-center offset: 1.0 m")
        print("Maximum duration:", args.ticks * 0.05, "simulated seconds")
        print("-" * 45, flush=True)

        for tick in range(args.ticks):
            frame_id = world.tick()

            while True:
                image = image_queue.get(timeout=20.0)

                if image.frame == frame_id:
                    break

                if image.frame > frame_id:
                    raise RuntimeError(
                        "Camera frame synchronization failed."
                    )

            if collisions:
                status = "collision"
                print("STOP: Collision detected.", flush=True)
                break

            lane_state = get_lane_offset(
                vehicle, carla_map
            )

            if lane_state is None:
                status = "lane_unknown"
                print("STOP: Unable to identify lane.", flush=True)
                break

            lane_offset, road_id, lane_id = lane_state

            if road_id != starting_road or lane_id != starting_lane:
                status = "lane_changed"
                print(
                    "STOP: Vehicle left its starting lane.",
                    flush=True
                )
                break

            offsets.append(abs(lane_offset))

            if abs(lane_offset) > MAX_LANE_OFFSET:
                status = "lane_deviation"
                print(
                    "STOP: Lane offset exceeded 1 meter.",
                    flush=True
                )
                break

            speed = vehicle.get_velocity().length() * 3.6

            if speed > MAX_SPEED:
                status = "overspeed"
                print("STOP: Speed exceeded limit.", flush=True)
                break

            basic_control = agent.run_step()

            if tick % args.interval == 0:
                waypoints = get_waypoints(
                    vehicle, carla_map
                )

                if waypoints is None:
                    status = "no_waypoints"
                    print(
                        "STOP: Navigation waypoints unavailable.",
                        flush=True
                    )
                    break

                raw_prediction = predict_steering(
                    image, waypoints
                )

                # Limit how aggressively the CNN can steer.
                applied_steering = max(
                    -MAX_STEERING,
                    min(MAX_STEERING, raw_prediction)
                )

                predictions_count += 1

                print(
                    f"Tick {tick:04d} | "
                    f"Speed {speed:5.1f} km/h | "
                    f"Lane offset {lane_offset:+.3f} m | "
                    f"BasicAgent {basic_control.steer:+.3f} | "
                    f"CNN {raw_prediction:+.3f} | "
                    f"Applied {applied_steering:+.3f}",
                    flush=True
                )

            # CNN controls steering.
            # BasicAgent provides throttle and braking.
            control = carla.VehicleControl(
                throttle=basic_control.throttle,
                steer=applied_steering,
                brake=basic_control.brake,
                hand_brake=False,
                reverse=False
            )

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
                status = "destination_reached"
                print("Destination reached!", flush=True)
                break

        print("\nTEST RESULTS")
        print("-" * 45)
        print("Status:", status)
        print("CNN predictions:", predictions_count)

        if offsets:
            print(
                "Maximum lane-center offset:",
                round(max(offsets), 3),
                "meters"
            )
            print(
                "Average lane-center offset:",
                round(sum(offsets) / len(offsets), 3),
                "meters"
            )

    finally:
        # Stop the Tesla before cleanup.
        if vehicle is not None and vehicle.is_alive:
            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    steer=0.0,
                    brake=1.0
                )
            )

        for sensor in [camera, collision_sensor]:
            if sensor is not None:
                sensor.stop()
                sensor.destroy()

        if vehicle is not None:
            vehicle.destroy()

        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
