"""Alternating obstacle showcase for CARLA 0.9.16.

Preplanned reference controller, NOT learned collision avoidance.
Right lane -> left around car 1 -> right around car 2 -> left around car 3
-> right to finish. Moving ambient traffic is optional and placed far away.

Run:
 ../carla-mac-os/scripts/carla-python scripts/zigzag_traffic_demo.py --town Town04
 ../carla-mac-os/scripts/carla-python scripts/zigzag_traffic_demo.py --town Town04 --traffic 6
Loading a different town resets the simulation world.
"""
import argparse
from collections import Counter

import carla
from agents.navigation.basic_agent import BasicAgent
from agents.navigation.local_planner import RoadOption


END = 198
OBSTACLES = (32, 72, 112)
TRANSITIONS = (12, 64, 112, 170)


def angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def plan_for(map_, spawn):
    first = map_.get_waypoint(
        spawn.location, project_to_road=True,
        lane_type=carla.LaneType.Driving
    )
    if (first is None or first.is_junction or
            angle(first.transform.rotation.yaw, spawn.rotation.yaw) > 10):
        return None, "invalid_start"
    right = {0: first}
    previous = first
    for d in range(2, END + 2, 2):
        successors = previous.next(2)
        if len(successors) != 1:
            return None, "road_branches"
        previous = successors[0]
        if (previous.is_junction or previous.lane_id != first.lane_id
                or previous.road_id != first.road_id
                or angle(previous.transform.rotation.yaw,
                         first.transform.rotation.yaw) > 18):
            return None, "road_ends_or_curves"
        right[d] = previous

    left = {}
    for d, waypoint in right.items():
        neighbor = waypoint.get_left_lane()
        if (neighbor is None
                or neighbor.lane_type != carla.LaneType.Driving
                or neighbor.is_junction
                or neighbor.road_id != waypoint.road_id
                or neighbor.lane_id * waypoint.lane_id <= 0
                or angle(neighbor.transform.rotation.yaw,
                         waypoint.transform.rotation.yaw) > 10):
            return None, "no_parallel_same_direction_left_lane"
        separation = waypoint.transform.location.distance(
            neighbor.transform.location)
        if not 2.5 <= separation <= 5.8:
            return None, "lane_width_invalid"
        left[d] = neighbor

    route = []
    for d in range(2, END + 2, 2):
        in_left = 12 <= d < 64 or 112 <= d < 170
        wp = left[d] if in_left else right[d]
        turn = RoadOption.LANEFOLLOW
        if d in (12, 112):
            turn = RoadOption.CHANGELANELEFT
        elif d in (64, 170):
            turn = RoadOption.CHANGELANERIGHT
        route.append((wp, turn))
    return (route, (right[32], left[72], right[112]), right, left), "ok"


def select_route(world, index):
    m = world.get_map()
    spawns = m.get_spawn_points()
    if index is not None:
        if not 0 <= index < len(spawns):
            raise ValueError("Invalid spawn index")
        candidates = [(index, spawns[index])]
    else:
        candidates = list(enumerate(spawns))
        for waypoint in m.generate_waypoints(15):
            if waypoint.is_junction:
                continue
            t = waypoint.transform
            candidates.append(("map", carla.Transform(
                carla.Location(t.location.x, t.location.y,
                               t.location.z + 0.5), t.rotation)))
    failures = Counter()
    vehicles = world.get_actors().filter("vehicle.*")
    for index, start in candidates:
        result, reason = plan_for(m, start)
        if result is None:
            failures[reason] += 1
            continue
        route, obstacle_wps, right, left = result
        positions = [wp.transform.location for wp in right.values()]
        positions.extend(wp.transform.location for wp in left.values())
        if any(v.is_alive and min(v.get_location().distance(p)
                                  for p in positions) < 10
               for v in vehicles):
            failures["existing_vehicle_near_course"] += 1
            continue
        print("SELECTED route start={} at {:.1f},{:.1f}".format(
            index, start.location.x, start.location.y), flush=True)
        return start, route, obstacle_wps, right
    print("ROAD DIAGNOSTICS:", dict(failures), flush=True)
    raise RuntimeError(
        "No 198m straight two-lane corridor found in this town. "
        "Try --town Town04. Original three-obstacle demo remains available."
    )


def spawn_moving_traffic(world, tm, route, count):
    if not count:
        return []
    course = [wp.transform.location for wp, _ in route]
    bps = [bp for bp in world.get_blueprint_library().filter("vehicle.*")
           if bp.has_attribute("number_of_wheels")
           and bp.get_attribute("number_of_wheels").as_int() == 4]
    actors = []
    for spawn in world.get_map().get_spawn_points():
        if len(actors) >= count:
            break
        if min(spawn.location.distance(p) for p in course) < 90:
            continue
        if not bps:
            break
        bp = bps[len(actors) % len(bps)]
        car = world.try_spawn_actor(bp, spawn)
        if car is not None:
            actors.append(car)
            car.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(car, 40)
    return actors


def drive(world, client, start, route, obstacle_wps, right, args):
    original_settings = world.get_settings()
    ego = sensor = tm = None
    parked, traffic, collisions = [], [], []
    passed = [False, False, False]
    returned = False
    min_gap = float("inf")
    status = "tick_limit"
    camera_pos = None
    previous_steer = 0.0
    stall_frames = 0
    off_corridor_frames = 0
    max_corridor_offset = 0.0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        if args.traffic:
            tm = client.get_trafficmanager(8000)
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(31)

        for wp in obstacle_wps:
            blueprint = world.get_blueprint_library().find("vehicle.audi.a2")
            t = wp.transform
            car = world.try_spawn_actor(blueprint, carla.Transform(
                carla.Location(x=t.location.x, y=t.location.y,
                               z=t.location.z + 0.5),
                t.rotation,
            ))
            if car is None:
                raise RuntimeError("A moving obstacle could not be spawned")
            car.set_autopilot(False)
            car.apply_control(carla.VehicleControl(
                throttle=0.0, brake=0.0, hand_brake=False
            ))
            parked.append(car)
        target_speed_ms = args.obstacle_speed / 3.6
        ego = world.try_spawn_actor(
            world.get_blueprint_library().find("vehicle.tesla.model3"), start)
        if ego is None:
            raise RuntimeError("Tesla starting position occupied")
        sensor = world.spawn_actor(
            world.get_blueprint_library().find("sensor.other.collision"),
            carla.Transform(), attach_to=ego)
        sensor.listen(lambda event: collisions.append(
            (event.frame, event.other_actor.type_id)))
        if tm is not None:
            traffic = spawn_moving_traffic(world, tm, route, args.traffic)

        agent = BasicAgent(ego, target_speed=args.speed)
        agent.set_global_plan(route, stop_waypoint_creation=True,
                              clean_queue=True)
        spectator = world.get_spectator()
        forward = start.get_forward_vector()
        anchor = start.location
        if args.camera == "overview":
            middle = route[len(route) // 2][0].transform.location
            spectator.set_transform(carla.Transform(
                middle + carla.Location(z=95),
                carla.Rotation(pitch=-85, yaw=start.rotation.yaw)))

        print("MOVING ZIGZAG: planned LEFT, RIGHT, LEFT, RIGHT; "
              "cars at {}m; speed={}km/h; moving traffic={}".format(
                  OBSTACLES, args.speed, len(traffic)), flush=True)
        print("MOVING obstacles each target {} km/h".format(args.obstacle_speed), flush=True)
        for tick in range(args.ticks):
            # Update each obstacle vehicle's target velocity in its lane.
            for moving in parked:
                wp = world.get_map().get_waypoint(
                    moving.get_location(), project_to_road=True,
                    lane_type=carla.LaneType.Driving
                )
                if wp is not None:
                    fwd = wp.transform.get_forward_vector()
                    moving.set_target_velocity(carla.Vector3D(
                        fwd.x * target_speed_ms,
                        fwd.y * target_speed_ms, 0.0
                    ))
            world.tick()
            if collisions:
                status = "collision"
                print("COLLISION", collisions[-1], flush=True)
                break
            pose = ego.get_transform()
            pos = pose.location
            shift = pos - anchor
            progress = shift.x * forward.x + shift.y * forward.y
            speed = 3.6 * ego.get_velocity().length()
            gap = min(pos.distance(x.get_location()) for x in parked)
            min_gap = min(gap, min_gap)
            # project_to_road=False returns None on the lane marking or
            # road shoulder, even during a normal lane transition.
            # Check proximity to BOTH validated lane centerlines instead.
            # Don't declare an instantaneous off-road event a failure.
            near_index = min(
                right.keys(),
                key=lambda d: right[d].transform.location.distance(pos)
            )
            wp_right = right[near_index]
            wp_left = wp_right.get_left_lane()
            offset_right = pos.distance(wp_right.transform.location)
            offset_left = (
                pos.distance(wp_left.transform.location)
                if wp_left is not None else float("inf")
            )
            corridor_offset = min(offset_right, offset_left)
            max_corridor_offset = max(max_corridor_offset, corridor_offset)
            # A large persistent deviation from both lane centers is a
            # genuine failure, unlike one frame between lane polygons.
            if corridor_offset > args.corridor_limit:
                off_corridor_frames += 1
            else:
                off_corridor_frames = 0
            if off_corridor_frames >= args.offroad_grace:
                status = "outside_two_lane_corridor"
                print(
                    "STOP outside corridor | tick={} offset={:.2f}m "
                    "progress={:.1f}m".format(
                        tick, corridor_offset, progress
                    ), flush=True
                )
                ego.apply_control(carla.VehicleControl(
                    throttle=0, steer=0, brake=1
                ))
                break
            current_wp = world.get_map().get_waypoint(
                pos, project_to_road=True,
                lane_type=carla.LaneType.Driving)


            for k, moving in enumerate(parked):
                relative = moving.get_location() - anchor
                obstacle_progress = (
                    relative.x * forward.x + relative.y * forward.y
                )
                if progress > obstacle_progress + 7 and not passed[k]:
                    passed[k] = True
                    print("PASSED obstacle {} at {:.1f}m".format(
                        k + 1, progress), flush=True)
            if (all(passed) and progress > 182
                    and current_wp is not None
                    and current_wp.lane_id == right[0].lane_id
                    and offset_right < 1.5):
                returned = True

            control = agent.run_step()
            # Moderate steering slew rate; do not assume this makes a
            # maneuver safe. Monitor simulator and stop on bad behavior.
            control.steer = max(previous_steer - args.steer_rate,
                                min(previous_steer + args.steer_rate,
                                    control.steer))
            control.steer = max(-args.max_steer,
                                min(args.max_steer, control.steer))
            previous_steer = control.steer
            ego.apply_control(control)

            if speed < 0.3 and progress > 5:
                stall_frames += 1
            else:
                stall_frames = 0
            if stall_frames > 140:
                status = "stalled"
                break

            if args.camera == "smooth":
                target = pos - forward * 10 + carla.Location(z=6)
                if camera_pos is None:
                    camera_pos = target
                else:
                    alpha = 0.075
                    camera_pos = carla.Location(
                        x=camera_pos.x + alpha * (target.x - camera_pos.x),
                        y=camera_pos.y + alpha * (target.y - camera_pos.y),
                        z=camera_pos.z + alpha * (target.z - camera_pos.z))
                spectator.set_transform(carla.Transform(
                    camera_pos, carla.Rotation(
                        pitch=-20, yaw=start.rotation.yaw)))

            if tick % args.log_every == 0:
                print("obstacle speeds km/h:", [round(3.6 * v.get_velocity().length(), 1) for v in parked], flush=True)
                print("tick={} progress={:.1f}m speed={:.1f}km/h "
                      "gap={:.2f}m corridor={:.2f}m steer={:+.2f} passed={} returned={}".format(
                          tick, progress, speed, gap,
                          corridor_offset, control.steer, passed, returned), flush=True)
            if agent.done():
                status = ("completed_all_three_and_returned"
                          if all(passed) and returned
                          else "route_ended_incomplete")
                break

        print("FINISHED status={} passed={} returned={} "
              "collisions={} min_center_gap={:.2f}m "
              "max_corridor_offset={:.2f}m".format(
                  status, passed, returned, len(collisions), min_gap,
                  max_corridor_offset),
              flush=True)
    finally:
        if ego is not None and ego.is_alive:
            ego.apply_control(carla.VehicleControl(brake=1))
        for actor in [sensor, ego] + list(reversed(traffic)) + list(reversed(parked)):
            if actor is not None and actor.is_alive:
                if actor == sensor:
                    actor.stop()
                actor.destroy()
        if tm is not None:
            tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--town", choices=("Town04", "Town10HD_Opt"),
                        default="Town04")
    parser.add_argument("--spawn", type=int)
    parser.add_argument("--speed", type=float, default=10)
    parser.add_argument("--ticks", type=int, default=1800)
    parser.add_argument("--traffic", type=int, default=0)
    parser.add_argument("--obstacle-speed", type=float, default=2.0)
    parser.add_argument("--camera", choices=("smooth", "overview"),
                        default="smooth")
    parser.add_argument("--steer-rate", type=float, default=0.06)
    parser.add_argument("--max-steer", type=float, default=0.55)
    parser.add_argument("--corridor-limit", type=float, default=4.5)
    parser.add_argument("--offroad-grace", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=40)
    args = parser.parse_args()
    if (args.speed <= 0 or args.ticks <= 0 or args.log_every <= 0
            or args.traffic < 0 or not 0 < args.obstacle_speed < args.speed
            or not 0 < args.steer_rate <= 1
            or not 0 < args.max_steer <= 1
            or args.corridor_limit < 2.0 or args.offroad_grace < 1):
        parser.error("Invalid speed/ticks/traffic/steer-rate/log-every")
    client = carla.Client("localhost", 2000)
    client.set_timeout(120)
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != args.town:
        print("Loading {} (resets CARLA world)...".format(args.town),
              flush=True)
        world = client.load_world(args.town)
    start, route, obstacle_wps, right = select_route(
        world, args.spawn)
    drive(world, client, start, route, obstacle_wps, right, args)


if __name__ == "__main__":
    main()
