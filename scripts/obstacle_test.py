"""
Repeatable stopped-vehicle scenario for CARLA 0.9.16.

Modes:
  basic : spawn ego + obstacle; let BasicAgent drive; log braking/distance.
  spawn : spawn only the obstacle and keep it alive while another
          controller (e.g. the ONNX policy) runs in a second terminal.

Use the Wine CARLA Python executable from ../carla-mac-os/scripts/carla-python.
No Flask or ML packages required for this script.
"""
import argparse
import math
import time

import carla
from agents.navigation.basic_agent import BasicAgent
from agents.navigation.local_planner import RoadOption


def forward_lane_points(carla_map, start_transform, meters, step=2.0):
    """Follow the spawn's driving lane; refuse forks or junctions."""
    waypoint = carla_map.get_waypoint(
        start_transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if waypoint is None:
        raise RuntimeError("No driving-lane waypoint at requested spawn.")
    points = {0: waypoint}
    distance = 0.0
    initial_yaw = waypoint.transform.rotation.yaw
    spawn_yaw = start_transform.rotation.yaw
    yaw_error = abs((spawn_yaw - initial_yaw + 180.0) % 360.0 - 180.0)
    if yaw_error > 8.0:
        raise RuntimeError(
            "Spawn heading differs from selected driving lane by {:.1f} degrees. "
            "Select another spawn.".format(yaw_error)
        )
    while distance < meters:
        options = waypoint.next(step)
        if len(options) != 1:
            raise RuntimeError(
                "Lane branches or ends before the requested distance; "
                "try spawn 10 or a shorter distance."
            )
        waypoint = options[0]
        yaw_error = abs((waypoint.transform.rotation.yaw - initial_yaw
                         + 180.0) % 360.0 - 180.0)
        if yaw_error > 5.0:
            raise RuntimeError(
                "Route curves {:.1f} degrees before obstacle test ends. "
                "Use a confirmed straight-road spawn.".format(yaw_error)
            )
        if waypoint.is_junction:
            raise RuntimeError(
                "Selected lane enters a junction. Choose another spawn/distance."
            )
        distance += step
        points[round(distance)] = waypoint
    return points


def spawn_stopped_vehicle(world, blueprint_library, waypoint):
    blueprint = blueprint_library.find("vehicle.audi.a2")
    if blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", "stationary_obstacle")

    pose = waypoint.transform
    pose = carla.Transform(
        carla.Location(
            x=pose.location.x, y=pose.location.y, z=pose.location.z + 0.5
        ),
        pose.rotation,
    )
    obstacle = world.try_spawn_actor(blueprint, pose)
    if obstacle is None:
        raise RuntimeError(
            "Could not spawn obstacle at lane position. "
            "Remove other scenario vehicles or restart the simulator."
        )
    obstacle.set_autopilot(False)
    obstacle.apply_control(carla.VehicleControl(
        throttle=0.0, brake=1.0, hand_brake=True
    ))
    obstacle.set_simulate_physics(False)
    return obstacle


def distance_m(a, b):
    la, lb = a.get_location(), b.get_location()
    return math.sqrt(
        (la.x - lb.x) ** 2 + (la.y - lb.y) ** 2 + (la.z - lb.z) ** 2
    )


def run_basic(world, carla_map, spawn_transform, route_points, obstacle, args):
    original = world.get_settings()
    ego = None
    collision_sensor = None
    collisions = []
    status = "tick_limit"
    minimum_gap = float("inf")
    stopped_ticks = 0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        ego_bp = world.get_blueprint_library().find("vehicle.tesla.model3")
        ego = world.try_spawn_actor(ego_bp, spawn_transform)
        if ego is None:
            raise RuntimeError("Tesla spawn is occupied. Restart CARLA.")

        collision_bp = world.get_blueprint_library().find(
            "sensor.other.collision"
        )
        collision_sensor = world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=ego
        )
        collision_sensor.listen(
            lambda event: collisions.append(
                (event.frame, event.other_actor.type_id)
            )
        )

        agent = BasicAgent(ego, target_speed=args.speed)
        # Follow exactly the lane we used to place the obstacle.
        # set_destination can choose a different route through the map.
        ordered = [route_points[m] for m in sorted(route_points)]
        plan = [(wp, RoadOption.LANEFOLLOW) for wp in ordered[1:]]
        agent.set_global_plan(
            plan, stop_waypoint_creation=True, clean_queue=True
        )
        print(
            "Forced straight-lane plan: {} waypoints; road={} lane={}.".format(
                len(plan), ordered[0].road_id, ordered[0].lane_id
            ),
            flush=True,
        )
        spectator = world.get_spectator()

        print(
            "BASICAGENT OBSTACLE TEST | "
            "ego_spawn={} | obstacle={}m | target_speed={}km/h".format(
                args.spawn, args.distance, args.speed
            ),
            flush=True,
        )
        print(
            "Metric 'gap' is center-to-center distance, NOT bumper clearance.",
            flush=True,
        )

        for tick in range(args.ticks):
            world.tick()
            if collisions:
                status = "collision"
                print("COLLISION:", collisions[-1], flush=True)
                break

            control = agent.run_step()
            # Stop safely on any unexpected sharp turn.
            if abs(control.steer) > 0.35:
                status = "unsafe_steering_route_mismatch"
                print(
                    "STOP: unexpected steering {:+.3f} at tick {:04d}.".format(
                        control.steer, tick
                    ),
                    flush=True,
                )
                ego.apply_control(carla.VehicleControl(
                    throttle=0.0, steer=0.0, brake=1.0
                ))
                break
            ego.apply_control(control)

            speed = 3.6 * ego.get_velocity().length()
            gap = distance_m(ego, obstacle)
            minimum_gap = min(minimum_gap, gap)

            if tick % args.log_every == 0:
                print(
                    "Tick {:04d} | speed {:5.1f} km/h | gap {:6.2f} m | "
                    "throttle {:.3f} brake {:.3f} steer {:+.3f}".format(
                        tick, speed, gap, control.throttle,
                        control.brake, control.steer
                    ),
                    flush=True,
                )

            tr = ego.get_transform()
            fw = tr.get_forward_vector()
            spectator.set_transform(carla.Transform(
                tr.location - fw * 8 + carla.Location(z=4),
                carla.Rotation(pitch=-15, yaw=tr.rotation.yaw),
            ))

            # Count stationary frames only after approaching the obstacle.
            if speed < 0.5 and gap < max(15.0, args.distance * 0.6):
                stopped_ticks += 1
            else:
                stopped_ticks = 0

            if stopped_ticks >= 30:
                status = "stopped_near_obstacle"
                break

            if agent.done():
                status = "destination_reached"
                break

        print(
            "FINISHED | status={} | min center-gap={:.2f}m | collisions={}".format(
                status, minimum_gap, len(collisions)
            ),
            flush=True,
        )
    finally:
        if ego is not None and ego.is_alive:
            ego.apply_control(carla.VehicleControl(brake=1.0))
        if collision_sensor is not None:
            collision_sensor.stop()
            collision_sensor.destroy()
        if ego is not None:
            ego.destroy()
        world.apply_settings(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("basic", "spawn"), default="basic")
    parser.add_argument("--spawn", type=int, default=10)
    parser.add_argument("--distance", type=int, default=30,
                        help="Obstacle distance along lane (meters)")
    parser.add_argument("--speed", type=float, default=15.0,
                        help="BasicAgent target speed in km/h")
    parser.add_argument("--ticks", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    if args.distance < 12 or args.distance % 2 != 0:
        parser.error("--distance must be an even number >= 12")
    if args.speed <= 0 or args.ticks < 1 or args.log_every < 1:
        parser.error("--speed, --ticks and --log-every must be positive")

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    carla_map = world.get_map()
    spawns = carla_map.get_spawn_points()
    if not 0 <= args.spawn < len(spawns):
        parser.error("Invalid --spawn index for current map")

    distance_to_destination = max(80, args.distance + 40)
    points = forward_lane_points(
        carla_map, spawns[args.spawn], distance_to_destination
    )
    obstacle = None
    try:
        obstacle = spawn_stopped_vehicle(
            world, world.get_blueprint_library(), points[args.distance]
        )
        loc = obstacle.get_location()
        print(
            "Spawned stopped vehicle: {} at ({:.1f}, {:.1f}, {:.1f}).".format(
                obstacle.type_id, loc.x, loc.y, loc.z
            ),
            flush=True,
        )

        if args.mode == "spawn":
            print(
                "Obstacle is active. Start the ONNX driving client in another "
                "terminal with --spawn {}. Press Ctrl+C here ONLY when the "
                "ONNX run is complete.".format(args.spawn),
                flush=True,
            )
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nRemoving obstacle...", flush=True)
        else:
            run_basic(
                world, carla_map, spawns[args.spawn],
                points, obstacle, args
            )
    finally:
        if obstacle is not None:
            obstacle.destroy()


if __name__ == "__main__":
    main()
