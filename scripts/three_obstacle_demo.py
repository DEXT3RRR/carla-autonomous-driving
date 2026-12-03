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

from obstacle_test import spawn_stopped_vehicle


OBSTACLE_METERS = 28
OBSTACLE_POSITIONS = (22, 28, 34)
ROUTE_METERS = 62
STOP_DISTANCE = 10.0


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


def build_plan(carla_map, start, allow_marking_cross=False):
    """Build a 2m-spaced route using adjacent, parallel lane centers.

    The old two-call _generate_lane_change_path strategy often failed when
    asking for the return from the END of a long outbound maneuver. This
    version tests the entire corridor before accepting a starting location.
    """
    origin = carla_map.get_waypoint(
        start.location, project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if origin is None or origin.is_junction:
        return None, "not_driving_lane"
    if yaw_difference(
        start.rotation.yaw, origin.transform.rotation.yaw
    ) > 8.0:
        return None, "spawn_heading_mismatch"

    # Validate a compact 60-meter corridor instead of 90m in Town10HD.
    original = {0: origin}
    current = origin
    for meters in range(2, 62, 2):
        choices = current.next(2.0)
        if len(choices) != 1:
            return None, "lane_branches_or_ends"
        current = choices[0]
        if (current.is_junction or current.road_id != origin.road_id
                or current.lane_id != origin.lane_id
                or yaw_difference(current.transform.rotation.yaw,
                                  origin.transform.rotation.yaw) > 12):
            return None, "road_changes_before_return"
        original[meters] = current

    reasons = []
    for direction in ("left", "right"):
        adjacent = {}
        valid = True
        for meters in range(8, 42, 2):
            wp = original[meters]
            side = (wp.get_left_lane() if direction == "left"
                    else wp.get_right_lane())
            if (not valid_same_direction(side, origin)
                    or side.road_id != wp.road_id
                    or side.lane_id == wp.lane_id
                    or side.transform.location.distance(
                        wp.transform.location
                    ) > 5.5
                    or side.transform.location.distance(
                        wp.transform.location
                    ) < 2.5):
                valid = False
                break
            adjacent[meters] = side
        if not valid:
            reasons.append("no_continuous_parallel_lane")
            continue

        # Strict mode respects map markings at both crossings.
        if not allow_marking_cross:
            mark_out = str(original[8].lane_change)
            mark_return = str(adjacent[40].lane_change)
            correct_out = ("Left" if direction == "left" else "Right")
            correct_return = ("Right" if direction == "left" else "Left")
            if (mark_out not in (correct_out, "Both")
                    or mark_return not in (correct_return, "Both")):
                reasons.append("lane_change_marking_disallowed")
                continue

        road_option = (RoadOption.CHANGELANELEFT
                       if direction == "left"
                       else RoadOption.CHANGELANERIGHT)
        return_option = (RoadOption.CHANGELANERIGHT
                         if direction == "left"
                         else RoadOption.CHANGELANELEFT)
        plan = []
        for meters in range(2, 62, 2):
            if meters < 8 or meters >= 42:
                wp = original[meters]
                option = (return_option if meters == 42
                          else RoadOption.LANEFOLLOW)
            else:
                wp = adjacent[meters]
                option = (road_option if meters == 8
                          else RoadOption.LANEFOLLOW)
            plan.append((wp, option))

        return (plan, [original[m] for m in OBSTACLE_POSITIONS], direction), "ok"

    return None, (reasons[0] if reasons
                  else "no_continuous_parallel_lane")


def scene_clear(world, route, obstacle_wps):
    """Reject existing vehicles in the intended 2-lane demo corridor."""
    locations = [wp.transform.location for wp, _ in route]
    locations.extend(wp.transform.location for wp in obstacle_wps)
    for vehicle in world.get_actors().filter("vehicle.*"):
        if not vehicle.is_alive:
            continue
        location = vehicle.get_location()
        if min(location.distance(point) for point in locations) < 10.0:
            return False, vehicle.type_id
    return True, None


def select_scenario(world, carla_map, desired_spawn, allow_marking_cross):
    spawns = carla_map.get_spawn_points()
    if desired_spawn is not None:
        if not 0 <= desired_spawn < len(spawns):
            raise ValueError("Invalid spawn index: {}".format(desired_spawn))
        candidate_indices = [desired_spawn]
    else:
        candidate_indices = ([10] if len(spawns) > 10 else [])
        candidate_indices += [
            i for i in range(len(spawns)) if i not in candidate_indices
        ]

    rejected = {}
    for i in candidate_indices:
        try:
            scenario, reason = build_plan(
                carla_map, spawns[i], allow_marking_cross
            )
            if scenario is None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            route, obstacle_wps, side = scenario
            clear, cause = scene_clear(world, route, obstacle_wps)
            if not clear:
                rejected["traffic_actor"] = rejected.get("traffic_actor", 0) + 1
                continue
            print("Selected spawn {} from {} map spawns".format(
                i, len(spawns)
            ), flush=True)
            return i, spawns[i], route, obstacle_wps, side
        except RuntimeError as exc:
            reason = "map_runtime_error"
            rejected[reason] = rejected.get(reason, 0) + 1

    print("SCENARIO DIAGNOSTICS:", rejected, flush=True)
    raise RuntimeError(
        "No supported clear, same-direction passing route in this town. "
        "The rejection counts above identify the reason. If Town10HD lacks "
        "a suitable corridor, try --town Town04 --allow-marking-cross "
        "(loading a town resets the current simulated world). "
        "Sidewalk and opposing-traffic overtaking remain disallowed."
    )


def run(world, start, route, obstacle_wps, direction, spawn_index, args):
    original_settings = world.get_settings()
    ego = sensor = None
    obstacles = []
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

        # Three non-overlapping parked cars in the original lane.
        for wp in obstacle_wps:
            obstacles.append(spawn_stopped_vehicle(
                world, world.get_blueprint_library(), wp
            ))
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
        print("Three vehicles at {} meters | expect OUT -> PASS ALL -> RETURN".format(
            OBSTACLE_POSITIONS
        ), flush=True)

        ego_start = start.location
        fwd = start.get_forward_vector()
        last_state = None
        camera_pos = None
        camera_yaw = start.rotation.yaw
        fixed_view = None
        if args.camera == "overview":
            center_wp = route[len(route) // 2][0]
            center = center_wp.transform.location
            fixed_view = carla.Transform(
                center + carla.Location(z=55.0),
                carla.Rotation(pitch=-82, yaw=start.rotation.yaw),
            )
            spectator.set_transform(fixed_view)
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
            center_gap = min(ego.get_location().distance(v.get_location()) for v in obstacles)
            min_center_gap = min(min_center_gap, center_gap)

            driving_wp = world.get_map().get_waypoint(
                ego.get_location(), project_to_road=False,
                lane_type=carla.LaneType.Driving
            )
            if driving_wp is None:
                status = "left_driving_lane"
                ego.apply_control(carla.VehicleControl(brake=1.0))
                break

            if progress >= OBSTACLE_POSITIONS[-1] + 10:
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

            if args.camera == "smooth":
                # Follow the road's initial heading rather than vehicle
                # steering yaw; low-pass position to prevent camera jumps.
                target = pose.location - fwd * 10 + carla.Location(z=6)
                if camera_pos is None:
                    camera_pos = target
                else:
                    alpha = 0.075
                    camera_pos = carla.Location(
                        x=camera_pos.x + alpha * (target.x - camera_pos.x),
                        y=camera_pos.y + alpha * (target.y - camera_pos.y),
                        z=camera_pos.z + alpha * (target.z - camera_pos.z),
                    )
                spectator.set_transform(carla.Transform(
                    camera_pos,
                    carla.Rotation(pitch=-20, yaw=camera_yaw),
                ))
            elif args.camera == "follow":
                spectator.set_transform(carla.Transform(
                    pose.location - fwd * 9 + carla.Location(z=6),
                    carla.Rotation(pitch=-20, yaw=pose.rotation.yaw),
                ))
            # overview is fixed to the world and never moves.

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
        for obstacle in reversed(obstacles):
            obstacle.destroy()
        world.apply_settings(original_settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--town", choices=("Town10HD_Opt", "Town04"), default=None,
                        help="Optionally load a different map (resets world actors)")
    parser.add_argument("--spawn", type=int, default=None,
                        help="Force a spawn; default auto-selects suitable road")
    parser.add_argument("--allow-marking-cross", action="store_true",
                        help="Controlled simulation only: disregard lane marking permissions")
    parser.add_argument("--camera", choices=("smooth", "overview", "follow"),
                        default="smooth")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--ticks", type=int, default=850)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    if args.speed <= 0 or args.ticks <= 0 or args.log_every <= 0:
        parser.error("--speed, --ticks and --log-every must be positive")

    client = carla.Client("localhost", 2000)
    client.set_timeout(120)
    world = client.get_world()
    if args.town and world.get_map().name.split("/")[-1] != args.town:
        print("Loading {} (this resets the current simulation world)...".format(args.town), flush=True)
        world = client.load_world(args.town)
    carla_map = world.get_map()
    print(
        "Searching for a straight, same-direction two-lane corridor...",
        flush=True,
    )
    index, start, route, obstacle_wps, side = select_scenario(
        world, carla_map, args.spawn, args.allow_marking_cross
    )
    if args.allow_marking_cross:
        print('SHOWCASE MODE: lane markings may be crossed; this is not legal lane-change validation.', flush=True)
    run(world, start, route, obstacle_wps, side, index, args)


if __name__ == "__main__":
    main()
