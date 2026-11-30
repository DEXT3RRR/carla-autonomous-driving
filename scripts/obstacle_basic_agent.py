"""Reproducible low-speed BasicAgent obstacle test for CARLA 0.9.16.

Launch with the existing Wine CARLA Python wrapper:
  ../carla-mac-os/scripts/carla-python scripts/obstacle_basic_agent.py --spawn 10

The test places an unoccupied, hand-braked vehicle along the ego lane
~28 m ahead, then measures whether BasicAgent brakes before contact.
No neural-network server is needed.
"""
import argparse
import math

import carla
from agents.navigation.basic_agent import BasicAgent


def straight_point(carla_map, start, distance):
    """Follow one lane forward in 2 m steps; fail rather than guessing at forks."""
    waypoint = carla_map.get_waypoint(
        start.location, project_to_road=True, lane_type=carla.LaneType.Driving
    )
    if waypoint is None:
        raise RuntimeError("Start is not on a driving lane")
    original_yaw = waypoint.transform.rotation.yaw
    current = waypoint
    steps = int(round(distance / 2.0))
    for _ in range(steps):
        next_points = current.next(2.0)
        if len(next_points) != 1 or next_points[0].is_junction:
            raise RuntimeError("Obstacle route encounters junction or branch")
        current = next_points[0]
        angle = (current.transform.rotation.yaw - original_yaw + 180) % 360 - 180
        if abs(angle) > 8:
            raise RuntimeError("Obstacle route curves too much for first experiment")
    return current


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spawn", type=int, default=10)
    p.add_argument("--distance", type=float, default=28.0)
    p.add_argument("--ticks", type=int, default=300)
    p.add_argument("--speed", type=float, default=15.0)
    args = p.parse_args()
    if args.distance < 16 or args.ticks < 1 or args.speed <= 0:
        p.error("Use distance >= 16 meters, positive ticks and speed")

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(30)
    world = client.get_world()
    carla_map = world.get_map()
    spawns = carla_map.get_spawn_points()
    if args.spawn < 0 or args.spawn >= len(spawns):
        p.error(f"Spawn index must be between 0 and {len(spawns)-1}")

    original_settings = world.get_settings()
    actors = []
    collisions = []
    result = "tick_limit"
    closest = float("inf")
    final_speed = 0.0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        obstacle_wp = straight_point(carla_map, spawns[args.spawn], args.distance)
        # Continue the SAME lane beyond the obstacle so the agent must respond
        # to the vehicle ahead, not a destination that ends before the hazard.
        destination_wp = straight_point(carla_map, spawns[args.spawn], args.distance + 35)

        blueprints = world.get_blueprint_library()
        ego_bp = blueprints.find("vehicle.tesla.model3")
        obstacle_bp = blueprints.find("vehicle.audi.tt")
        ego = world.try_spawn_actor(ego_bp, spawns[args.spawn])
        if ego is None:
            raise RuntimeError("Ego spawn blocked; restart the simulator or choose spawn")
        actors.append(ego)

        obstacle_tf = obstacle_wp.transform
        obstacle_tf.location.z += 0.4
        obstacle = world.try_spawn_actor(obstacle_bp, obstacle_tf)
        if obstacle is None:
            raise RuntimeError("Obstacle spawn blocked; choose another spawn/distance")
        actors.append(obstacle)
        obstacle.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))

        sensor_bp = blueprints.find("sensor.other.collision")
        collision_sensor = world.spawn_actor(
            sensor_bp, carla.Transform(), attach_to=ego
        )
        actors.append(collision_sensor)
        collision_sensor.listen(lambda event: collisions.append(event.other_actor.type_id))

        world.tick()
        agent = BasicAgent(ego, target_speed=args.speed)
        agent.set_destination(destination_wp.transform.location)
        spectator = world.get_spectator()

        print(f"Map: {carla_map.name} | spawn index: {args.spawn}")
        print(f"Stopped obstacle: {obstacle.type_id}, ~{args.distance:.1f}m ahead")
        print("Agent: CARLA BasicAgent; no ML server required")
        for tick in range(args.ticks):
            world.tick()
            if collisions:
                result = "collision"
                print(f"Collision detected: {collisions[-1]}")
                break
            ego_location = ego.get_location()
            obstacle_location = obstacle.get_location()
            center_distance = ego_location.distance(obstacle_location)
            # Approximate clearance using both vehicles' bounding box extents.
            clearance = max(
                0.0,
                center_distance - ego.bounding_box.extent.x - obstacle.bounding_box.extent.x
            )
            closest = min(closest, clearance)
            speed = ego.get_velocity().length() * 3.6
            final_speed = speed
            control = agent.run_step()

            # Keep the first test bounded if hazard logic fails.
            if clearance < 2.0 and speed > 1.0:
                result = "emergency_test_stop"
                print("Safety stop: less than 2m clearance while moving")
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
                break

            ego.apply_control(control)
            transform = ego.get_transform()
            spectator.set_transform(carla.Transform(
                transform.location - transform.get_forward_vector() * 8
                + carla.Location(z=4),
                carla.Rotation(pitch=-15, yaw=transform.rotation.yaw)
            ))
            if tick % 10 == 0:
                print(
                    f"Tick {tick:04d} | speed {speed:5.1f} km/h | "
                    f"approx clearance {clearance:5.1f}m | "
                    f"throttle {control.throttle:.2f} | brake {control.brake:.2f}"
                )
            if clearance < 10 and speed < 0.5 and tick > 20:
                result = "stopped_for_obstacle"
                print("Vehicle stopped near obstacle.")
                break
            if agent.done():
                result = "reached_destination"
                break

        print(f"RESULT: {result} | minimum approximate clearance {closest:.2f}m "
              f"| final speed {final_speed:.1f} km/h")
    finally:
        if actors:
            for actor in actors:
                if actor.type_id.startswith("sensor.") and actor.is_alive:
                    actor.stop()
            for actor in reversed(actors):
                if actor.is_alive:
                    actor.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
