"""
Showcase: CARLA BasicAgent performs a preplanned overtake of a stopped car.

This is NOT stock BasicAgent automatic obstacle avoidance. It is a map-aware
extension using BasicAgent's waypoint follower and 0.9.16 lane-change planner.
The route is prevalidated using privileged CARLA map and actor information.
Only use on a simulator map with a clear, same-direction adjacent driving lane.

Run using Wine-compatible ../carla-mac-os/scripts/carla-python:
  ../carla-mac-os/scripts/carla-python scripts/overtake_demo.py
  ../carla-mac-os/scripts/carla-python scripts/overtake_demo.py --spawn 10
"""
import argparse
import math

import carla
from agents.navigation.basic_agent import BasicAgent
from agents.navigation.local_planner import RoadOption

from obstacle_test import forward_lane_points, spawn_stopped_vehicle


OBSTACLE_METERS = 38
ROUTE_METERS = 120
STOP_DISTANCE = 14.0


def yaw_difference(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def valid_same_direction(wp, origin):
    if wp is None or wp.lane_type != carla.LaneType.Driving or wp.is_junction:
        return False
    if wp.road_id != origin.road_id or wp.lane_id * origin.lane_id <= 0:
        return False
    return yaw_difference(
        wp.transform.rotation.yaw, origin.transform.rotation.yaw
    ) < 8.0


def build_plan(carla_map, start):
    """Find a legal, same-direction adjacent lane for an out-and-back pass.

    The first change is before the Audi, and the return occurs well after it.
    Fail closed when the map does not support the maneuver.
    """
    points = forward_lane_points(carla_map, start, ROUTE_METERS)
    origin = points[0]
    for direction in ("left", "right"):
        first = BasicAgent._generate_lane_change_path(
            origin, direction=direction, distance_same_lane=8,
            lane_change_distance=14, distance_other_lane=34,
            check=True, step_distance=2,
        )
        if not first:
            continue
        return_direction = "right" if direction == "left" else "left"
        second = BasicAgent._generate_lane_change_path(
            first[-1][0], direction=return_direction,
            distance_same_lane=4, lane_change_distance=14,
            distance_other_lane=40, check=True, step_distance=2,
        )
        if not second:
            continue

        # Two verified, legal lane changes should end back on the origin lane.
        route = first + second[1:]
        if not all(valid_same_direction(wp, origin) for wp, _ in route):
            continue
        if first[-1][0].lane_id == origin.lane_id:
            continue
        if second[-1][0].lane_id != origin.lane_id:
            continue

        # Validate that the actual lane-change locations permit the changes.
        out_change = next(
            (wp for wp, opt in first
             if opt in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)),
            None,
        )
        return_change = next(
            (wp for wp, opt in second
             if opt in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)),
            None,
        )
        if out_change is None or return_change is None:
            continue

        # Ensure initial route passes the obstacle longitudinally in the
        # adjacent lane and doesn't re-enter until sufficiently past it.
        original = origin.transform.location
        forward = origin.transform.get_forward_vector()
        def along(wp):
            delta = wp.transform.location - original
            return delta.x * forward.x + delta.y * forward.y
        if along(first[-1][0]) < OBSTACLE_METERS + 12:
            continue
        if along(return_change) < OBSTACLE_METERS + 15:
            continue

        return route, points[OBSTACLE_METERS], direction
    return None


def scene_clear(world, route, obstacle_wp):
    """Reject existing vehicles in the intended 2-lane demo corridor."""
    locations = [wp.transform.location for wp, _ in route]
    locations.append(obstacle_wp.transform.location)
    for vehicle in world.get_actors().filter("vehicle.*"):
        if not vehicle.is_alive:
            continue
        location = vehicle.get_location()
        if min(location.distance(point) for point in locations) < 10.0:
            return False, vehicle.type_id
    return True, None


def select_scenario(world, carla_map, desired_spawn):
    spawns = carla_map.get_spawn_points()
    if desired_spawn is not None:
        if not 0 <= desired_spawn < len(spawns):
            raise ValueError("Invalid spawn index: {}".format(desired_spawn))
        candidate_indices = [desired_spawn]
    else:
        # Prefer the existing test location, but only if overtaking is legal.
        candidate_indices = ([10] if len(spawns) > 10 else [])
        candidate_indices += [
            i for i in range(len(spawns)) if i not in candidate_indices
        ]

    for i in candidate_indices:
        try:
            scenario = build_plan(carla_map, spawns[i])
            if scenario is None:
                continue
            route, obstacle_wp, side = scenario
            clear, cause = scene_clear(world, route, obstacle_wp)
            if not clear:
                print("Skipping spawn {}: traffic actor {}".format(i, cause))
                continue
            return i, spawns[i], route, obstacle_wp, side
        except RuntimeError:
            continue
    raise RuntimeError(
        "No supported straight road with a legal, clear same-direction "
        "adjacent lane. Try a different CARLA town or clear existing vehicles. "
        "This demo will not overtake via sidewalk or opposing traffic."
    )


def run(world, start, route, obstacle_wp, direction, spawn_index, args):
    original_settings = world.get_settings()
    ego = obstacle = sensor = None
    collisions = []
    status = "tick_limit"
    passed = False
    returned = False
    stationary = 0
    min_center_gap = float("inf")
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        # Obstacle is spawned only after a legal maneuver has been verified.
        obstacle = spawn_stopped_vehicle(
            world, world.get_blueprint_library(), obstacle_wp
        )
        ego_bp = world.get_blueprint_library().find("vehicle.tesla.model3")
        ego = world.try_spawn_actor(ego_bp, start)
        if ego is None:
            raise RuntimeError("Could not spawn Tesla at chosen start.")

        collision_bp = world.get_blueprint_library().find(
            "sensor.other.collision"
        )
        sensor = world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=ego
        )
        sensor.listen(
            lambda event: collisions.append(
                (event.frame, event.other_actor.type_id)
            )
        )

        agent = BasicAgent(ego, target_speed=args.speed)
        agent.set_global_plan(
            route, stop_waypoint_creation=True, clean_queue=True
        )
        start_wp = world.get_map().get_waypoint(start.location)
        original_road, original_lane = start_wp.road_id, start_wp.lane_id
        spectator = world.get_spectator()

        print(
            "OVERTAKING DEMO: spawn={} speed={} km/h | "
            "passing to {} lane | {} planned waypoints".format(
                spawn_index, args.speed, direction, len(route)
            ), flush=True
        )
        print(
            "This is a preplanned map-aware BasicAgent extension, "
            "not stock automatic overtaking.", flush=True
        )
        print("Obstacle at {:.1f}m | expect OUT -> PASS -> RETURN".format(
            OBSTACLE_METERS
        ), flush=True)

        ego_start = start.location
        fwd = start.get_forward_vector()
        last_state = None
        for tick in range(args.ticks):
            world.tick()
            if collisions:
                status = "collision"
                print("COLLISION:", collisions[-1], flush=True)
                break

            pose = ego.get_transform()
            delta = pose.location - ego_start
            progress = delta.x * fwd.x + delta.y * fwd.y
            speed = 3.6 * ego.get_velocity().length()
            center_gap = ego.get_location().distance(obstacle.get_location())
            min_center_gap = min(min_center_gap, center_gap)

            driving_wp = world.get_map().get_waypoint(
                ego.get_location(), project_to_road=False,
                lane_type=carla.LaneType.Driving
            )
            if driving_wp is None:
                status = "left_driving_lane"
                ego.apply_control(carla.VehicleControl(brake=1.0))
                break

            if progress >= OBSTACLE_METERS + 10:
                passed = True
            if (passed and driving_wp.road_id == original_road
                    and driving_wp.lane_id == original_lane):
                returned = True

            state = (
                "RETURNED" if returned else
                "PASSING" if passed else
                "CHANGE_OUT" if driving_wp.lane_id != original_lane else
                "APPROACH"
            )
            if state != last_state:
                print("STATE {} at tick {:04d} ({:.1f}m)".format(
                    state, tick, progress
                ), flush=True)
                last_state = state

            control = agent.run_step()
            ego.apply_control(control)

            # A stalled vehicle in the obstacle corridor is not a success.
            if speed < 0.5 and progress > 4.0:
                stationary += 1
            else:
                stationary = 0
            if stationary > 120:
                status = "blocked_or_stalled"
                break

            if tick % args.log_every == 0:
                print(
                    "Tick {:04d} | state {:10s} | along {:6.1f}m | "
                    "speed {:5.1f}km/h | center gap {:5.1f}m | "
                    "brake {:.2f} steer {:+.2f}".format(
                        tick, state, progress, speed, center_gap,
                        control.brake, control.steer
                    ), flush=True
                )

            spectator.set_transform(carla.Transform(
                pose.location - fwd * 9 + carla.Location(z=6),
                carla.Rotation(pitch=-20, yaw=pose.rotation.yaw)
            ))

            if agent.done():
                status = (
                    "successful_overtake_and_return"
                    if returned and not collisions
                    else "route_ended_without_verified_return"
                )
                break

        print(
            "FINISHED | status={} | passed={} | returned={} | "
            "collisions={} | min center gap={:.2f}m".format(
                status, passed, returned, len(collisions), min_center_gap
            ), flush=True
        )
    finally:
        if ego is not None and ego.is_alive:
            ego.apply_control(carla.VehicleControl(throttle=0, brake=1))
        if sensor is not None:
            sensor.stop()
            sensor.destroy()
        if ego is not None:
            ego.destroy()
        if obstacle is not None:
            obstacle.destroy()
        world.apply_settings(original_settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spawn", type=int, default=None,
                        help="Force a spawn; default auto-selects suitable road")
    parser.add_argument("--speed", type=float, default=18.0)
    parser.add_argument("--ticks", type=int, default=850)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    if args.speed <= 0 or args.ticks <= 0 or args.log_every <= 0:
        parser.error("--speed, --ticks and --log-every must be positive")

    client = carla.Client("localhost", 2000)
    client.set_timeout(30)
    world = client.get_world()
    carla_map = world.get_map()
    print("Searching for a straight, legal two-lane overtaking route...", flush=True)
    index, start, route, obstacle_wp, side = select_scenario(
        world, carla_map, args.spawn
    )
    run(world, start, route, obstacle_wp, side, index, args)


if __name__ == "__main__":
    main()
