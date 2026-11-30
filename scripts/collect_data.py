
import argparse
import csv
import json
import queue
from pathlib import Path

import carla
from agents.navigation.basic_agent import BasicAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--run", default="run_003")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--destination-index", type=int, default=-1)
    args = parser.parse_args()

    output = Path("data") / args.run
    images_dir = output / "images"

    if (output / "driving_data.csv").exists():
        raise RuntimeError(
            f"{output} already contains data. Choose a new --run name."
        )

    images_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()

    original_settings = world.get_settings()
    image_queue = queue.Queue()
    collisions = []
    rows = []
    actors = []

    status = "incomplete"
    completed_ticks = 0

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        spawns = world.get_map().get_spawn_points()

        if not 0 <= args.start_index < len(spawns):
            raise ValueError("Invalid start-index")

        start = spawns[args.start_index]

        if args.destination_index == -1:
            destination = max(
                spawns,
                key=lambda p: p.location.distance(start.location)
            )
            destination_index = spawns.index(destination)
        else:
            if not 0 <= args.destination_index < len(spawns):
                raise ValueError("Invalid destination-index")
            destination_index = args.destination_index
            destination = spawns[destination_index]

        blueprint = world.get_blueprint_library().find(
            "vehicle.tesla.model3"
        )

        vehicle = world.spawn_actor(blueprint, start)
        actors.append(vehicle)
        world.tick()

        # RGB camera
        camera_bp = world.get_blueprint_library().find(
            "sensor.camera.rgb"
        )
        camera_bp.set_attribute("image_size_x", "320")
        camera_bp.set_attribute("image_size_y", "180")
        camera_bp.set_attribute("fov", "90")

        camera = world.spawn_actor(
            camera_bp,
            carla.Transform(carla.Location(x=1.5, z=2.0)),
            attach_to=vehicle
        )
        actors.append(camera)
        camera.listen(image_queue.put)

        # Collision sensor
        collision_bp = world.get_blueprint_library().find(
            "sensor.other.collision"
        )
        collision_sensor = world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=vehicle
        )
        actors.append(collision_sensor)

        def on_collision(event):
            collisions.append({
                "frame": event.frame,
                "other_actor": event.other_actor.type_id
            })

        collision_sensor.listen(on_collision)

        agent = BasicAgent(vehicle, target_speed=30)
        agent.set_destination(destination.location)

        spectator = world.get_spectator()

        print(f"Starting run: {args.run}")
        print(f"Start index: {args.start_index}")
        print(f"Destination index: {destination_index}")
        print("Collecting synchronized camera and steering data...")

        for tick in range(args.ticks):
            frame_id = world.tick()
            completed_ticks = tick + 1

            # Match camera observation to the current simulation frame.
            while True:
                image = image_queue.get(timeout=30.0)
                if image.frame == frame_id:
                    break
                if image.frame > frame_id:
                    raise RuntimeError("Camera frame synchronization failed")

            if collisions:
                status = "collision"
                print("Collision detected. Ending run.")
                break

            # Calculate the driving action from the current world state.
            control = agent.run_step()

            speed = 3.6 * vehicle.get_velocity().length()
            location = vehicle.get_location()

            # Keep fewer samples during long stationary periods.
            stopped = speed < 1.0
            sample_interval = (
                args.interval * 10 if stopped else args.interval
            )

            if tick % sample_interval == 0:
                filename = f"frame_{tick:06d}.png"
                image.save_to_disk(str(images_dir / filename))

                rows.append({
                    "image": f"images/{filename}",
                    "steering": float(control.steer),
                    "throttle": float(control.throttle),
                    "brake": float(control.brake),
                    "speed_kmh": float(speed),
                    "x": float(location.x),
                    "y": float(location.y),
                    "frame": image.frame,
                    "tick": tick
                })

            # Apply the expert's command for the next simulation step.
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

            if tick % 100 == 0:
                print(
                    f"Tick {tick} | "
                    f"Images: {len(rows)} | "
                    f"Speed: {speed:.1f} km/h"
                )

            if agent.done():
                status = "completed"
                print("Destination reached successfully!")
                break
        else:
            status = "tick_limit"

    except Exception as error:
        status = "error"
        print(f"Collection error: {error}")
        raise

    finally:
        # Stop sensors before destroying actors.
        for actor in actors:
            if actor.type_id.startswith("sensor."):
                actor.stop()

        for actor in reversed(actors):
            if actor.is_alive:
                actor.destroy()

        world.apply_settings(original_settings)

        if rows:
            csv_path = output / "driving_data.csv"
            with open(csv_path, "w", newline="") as file:
                writer = csv.DictWriter(
                    file, fieldnames=rows[0].keys()
                )
                writer.writeheader()
                writer.writerows(rows)

        metadata = {
            "run": args.run,
            "start_index": args.start_index,
            "destination_index": (
                destination_index
                if "destination_index" in locals() else None
            ),
            "status": status,
            "ticks": completed_ticks,
            "images_saved": len(rows),
            "collisions": collisions,
            "camera_resolution": [320, 180],
            "fixed_delta_seconds": 0.05
        }

        with open(output / "metadata.json", "w") as file:
            json.dump(metadata, file, indent=2)

        print(f"Run status: {status}")
        print(f"Images saved: {len(rows)}")
        print(f"Output: {output}")


if __name__ == "__main__":
    main()
