#!/usr/bin/env python3
"""Pick up each detected tool and put it in its bin."""
from dataclasses import dataclass
import json
import math
import queue
import threading
import time

import rclpy
from grasp_planning.plan_grasp import (
    average_tool_poses, grasp_config_from_node, plan_grasp, top_down_quaternion)
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from manipulation.gripper_controller import GripperController
from manipulation.motion_planner import joint_distance, MotionPlanner

TOOLS = ('hex_key', 'hammer', 'screwdriver', 'pliers', 'measuring_tape')

# Adjust between 0.0 and math.pi / 2 depending on whether your popsicle-stick tag's +X axis
# is perpendicular (0.0) or parallel (math.pi / 2) to the Tupperware's long axis.
BIN_LONG_AXIS_OFFSET = math.pi / 2
BIN_EXCLUSION_RADIUS_M = 0.16


@dataclass
class DropOff:
    """Where a tool is released: x, y, bin floor z, and bin yaw (base_link)."""

    x: float
    y: float
    floor_z: float
    yaw: float
    is_bin: bool


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def tool_xy_from_detection(det: dict):
    """Extract (x, y) in base_link from a /tool_detections entry regardless of schema variant."""
    if 'x' in det and 'y' in det:
        return float(det['x']), float(det['y'])
    pose = det.get('pose') or det.get('position')
    if isinstance(pose, dict):
        pos = pose.get('position', pose)
        if 'x' in pos and 'y' in pos:
            return float(pos['x']), float(pos['y'])
    return None


def centroid_xy_from_tool(tool: dict):
    """Return the full bounding-box/mask centroid (x, y) of the detected tool."""
    for kx, ky in (('cx', 'cy'), ('center_x', 'center_y'), ('x', 'y')):
        if kx in tool and ky in tool:
            return float(tool[kx]), float(tool[ky])
    pose = tool.get('pose') or tool.get('position')
    if isinstance(pose, dict):
        pos = pose.get('position', pose)
        if 'x' in pos and 'y' in pos:
            return float(pos['x']), float(pos['y'])
    return None


class PickAndPlace(Node):

    def __init__(self):
        super().__init__('pick_and_place')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.tools_to_pick = [t for t in param('tools_to_pick', list(TOOLS))]
        unknown = [t for t in self.tools_to_pick if t not in TOOLS]
        if unknown:
            self.get_logger().warn(f'Ignoring unknown tools_to_pick entries {unknown}: '
                                   f'expected names from {TOOLS}')
            self.tools_to_pick = [t for t in self.tools_to_pick if t in TOOLS]

        self.auto_start = bool(param('auto_start', False))
        self.dry_run = bool(param('dry_run', False))
        self.observe_joint_names = list(param('observe_joint_names', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']))
        self.observe_joints = [float(v) for v in param('observe_joints', [
            4.7697, -1.7816, -1.7443, -1.2804, 1.5721, -3.0696])]

        self.place = {}
        for t in TOOLS:
            spot = [float(v) for v in param(f'place_{t}', [float('nan')] * 2)]
            if len(spot) == 2 and not any(math.isnan(v) for v in spot):
                self.place[t] = spot

        self.place_drop_height = float(param('place_drop_height', 0.085))
        self.tool_drop_heights = {'hammer': 0.015}
        for t in TOOLS:
            val = float(param(f'place_drop_height_{t}', float('nan')))
            if not math.isnan(val):
                self.tool_drop_heights[t] = val

        # Optional manual override (m) from hammer center to grasp point along the shaft axis
        # (perpendicular to finger-closing yaw); NaN = auto-compute from centroid.
        self.hammer_head_shift_override = float(param('hammer_head_shift_m', float('nan')))

        self.use_bin_frames = bool(param('use_bin_frames', True))
        self.bin_frame_prefix = str(param('bin_frame_prefix', 'bin_'))
        self.bin_frame_max_age = float(param('bin_frame_max_age', 30.0))
        self.bin_lock_service = str(param('bin_lock_service', '/bin_localizer/lock_bins'))
        self.bin_clearance_height = float(param('bin_clearance_height', 0.16))
        self.bin_z_tolerance = float(param('bin_z_tolerance', 0.15))
        self.bin_check_collisions = bool(param('bin_check_collisions', False))
        self.bin_wait_sec = float(param('bin_wait_sec', 10.0))
        self._bins_locked = False

        self.detections_to_average = int(param('detections_to_average', 3))
        self.detection_timeout = float(param('detection_timeout', 15.0))
        self.settle_sec = float(param('settle_sec', 1.0))
        self.min_confidence = float(param('min_confidence', 0.65))
        self.reach_box = [float(v) for v in param('reach_box', [-0.9, 0.9, -0.9, 0.9])]

        self.grasp_cfg = grasp_config_from_node(self)
        self.planner = MotionPlanner(
            self,
            velocity_scaling=min(1.0, max(0.01, float(param('velocity_scaling', 0.6)))),
            acceleration_scaling=min(1.0, max(0.01, float(param('acceleration_scaling', 0.6)))),
            planning_time=float(param('planning_time', 5.0)),
            controller=param('controller', 'scaled_joint_trajectory_controller'),
            dry_run=self.dry_run)
        self.gripper = GripperController(
            self,
            service=param('gripper_service', '/toggle_gripper'),
            starts_open=bool(param('gripper_starts_open', True)),
            settle_sec=float(param('gripper_settle_sec', 1.0)),
            dry_run=self.dry_run)

        self._detections = []
        self._det_lock = threading.Lock()
        self.requests = queue.Queue()
        cb = ReentrantCallbackGroup()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lock_cli = (self.create_client(SetBool, self.bin_lock_service, callback_group=cb)
                         if self.use_bin_frames and self.bin_lock_service else None)
        self.create_subscription(String, '/tool_detections', self.on_detections, 5,
                                 callback_group=cb)
        self.create_subscription(String, '/pick_request', self.on_request, 5,
                                 callback_group=cb)
        self.status_pub = self.create_publisher(String, '/pick_status', 5)

        if self.auto_start:
            self.requests.put('__observe__')
            self.requests.put('__all__')
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ inputs

    def on_detections(self, msg):
        tools = json.loads(msg.data).get('tools', [])
        with self._det_lock:
            self._detections.append((time.time(), tools))
            self._detections = self._detections[-50:]

    def on_request(self, msg):
        label = msg.data.strip()
        if label == 'all':
            self.requests.put('__observe__')
            self.requests.put('__all__')
        elif label in TOOLS:
            self.requests.put('__observe__')
            self.requests.put(label)
        else:
            self.get_logger().warn(f'Unknown tool "{label}", expected one of {TOOLS} or "all"')

    def status(self, text):
        self.get_logger().info(text)
        self.status_pub.publish(String(data=text))

    # ------------------------------------------------------------------ main loop

    def run(self):
        if self.dry_run:
            self.get_logger().warn('DRY RUN: planning only, the robot will not move')
        if not self.planner.wait_until_ready() or not self.gripper.wait_until_ready():
            self.status('Not ready, giving up (see errors above)')
            return
        self.planner.activate_trajectory_controller()
        self.observe = self._observe_pose()
        self.status('Ready')

        while rclpy.ok():
            try:
                label = self.requests.get(timeout=0.5)
            except queue.Empty:
                continue

            if label == '__observe__':
                self.status('Moving to hardcoded observe pose')
                if not self.move_to_observe():
                    self.status('FAILED to reach observe pose — aborting queued requests')
                    while not self.requests.empty():
                        try:
                            self.requests.get_nowait()
                        except queue.Empty:
                            break
                continue

            if label == '__all__':
                for tool_label in self.tools_to_pick:
                    if not rclpy.ok():
                        break
                    while rclpy.ok():
                        ok = self.pick_and_place(tool_label)
                        self.status(f'{tool_label}: {"done" if ok else "FAILED"}')
                        if not ok:
                            break
                        if not self.has_tool_in_workspace(tool_label, check_sec=1.5):
                            break
                        self.get_logger().info(
                            f'{tool_label}: another instance detected in workspace, picking it too')
                if self.requests.empty():
                    self.status('Waiting for /pick_request')
                continue

            ok = self.pick_and_place(label)
            self.status(f'{label}: {"done" if ok else "FAILED"}')
            if self.requests.empty():
                self.status('Waiting for /pick_request')

    def _observe_pose(self):
        if len(self.observe_joints) == len(self.observe_joint_names) and any(
                abs(v) > 1e-6 for v in self.observe_joints):
            js = JointState()
            js.name = list(self.observe_joint_names)
            js.position = list(self.observe_joints)
            self.get_logger().info(
                'Using configured observe_joints: ' + ', '.join(f'{p:.4f}' for p in js.position))
            return js
        js = self.planner.current_joints()
        self.get_logger().warn(
            'observe_joints was all zeros! Falling back to current pose: '
            + ', '.join(f'{p:.4f}' for p in js.position))
        return js

    def move_to_observe(self) -> bool:
        """Move to self.observe and pause briefly so camera frames and TF settle."""
        self.observe = self._observe_pose()
        if not self.planner.move_to_joints(self.observe):
            return False
        time.sleep(0.5)
        return True

    # ------------------------------------------------------------------ one tool

    def pick_and_place(self, label):
        self.status(f'{label}: moving to observe pose')
        if not self.move_to_observe():
            return False
        self.status(f'{label}: looking for it')
        self._prepare_bins(label)

        tool = self.wait_for_tool(label)
        if tool is None:
            self.status(f'{label}: not seen in center workspace within {self.detection_timeout:.0f} s')
            return False

        plan = plan_grasp(tool, self.grasp_cfg)
        for w in plan.warnings:
            self.get_logger().warn(f'{label}: {w}')
        if not self._in_reach(plan.x, plan.y):
            self.status(f'{label}: grasp point outside reach_box')
            return False

        drop = self._drop_off(label, plan)
        if drop is None:
            return False

        drop_height = self.tool_drop_heights.get(label, self.place_drop_height)
        fingertip_offset = plan.fingertip_above_table + self.grasp_cfg.gripper_length
        place_wrist_z = drop.floor_z + drop_height + fingertip_offset
        if drop.is_bin:
            hover_wrist_z = (
                drop.floor_z
                + max(self.bin_clearance_height, drop_height + 0.05)
                + fingertip_offset
            )
            transit_wrist_z = max(plan.lift_wrist_z, hover_wrist_z, place_wrist_z + 0.04)
        else:
            transit_wrist_z = plan.lift_wrist_z

        drop_collisions = self.bin_check_collisions if drop.is_bin else False
        where = f'bin_{label}' if drop.is_bin else f'place_{label}'
        self.get_logger().info(
            f'{label}: grasp at ({plan.x:.3f}, {plan.y:.3f}, {plan.fingertip_z:.3f}), '
            f'drop-off {where} at ({drop.x:.3f}, {drop.y:.3f}), '
            f'drop_height={drop_height:.3f} m, release wrist_z={place_wrist_z:.3f}')

        pick_res = self._best_orientation(
            plan.x, plan.y, plan.pre_grasp_wrist_z, plan.gripper_yaws)
        if pick_res is None:
            self.status(f'{label}: no IK solution above the tool')
            return False
        quat, pick_yaw, _, _ = pick_res

        # Compute signed offset along the hammer shaft (perpendicular to finger-closing yaw)
        # so the hammer's midpoint lands at (drop.x, drop.y) along the bin's long axis.
        shift_along_shaft = 0.0
        if label == 'hammer':
            if not math.isnan(self.hammer_head_shift_override):
                shift_along_shaft = self.hammer_head_shift_override
            else:
                cxy = centroid_xy_from_tool(tool)
                if cxy is not None:
                    dx = plan.x - cxy[0]
                    dy = plan.y - cxy[1]
                    shaft_yaw = pick_yaw + math.pi / 2.0
                    shift_along_shaft = dx * math.cos(shaft_yaw) + dy * math.sin(shaft_yaw)
            self.get_logger().info(f'hammer: shaft shift = {shift_along_shaft:.3f} m')

        # Align the held tool parallel to the Tupperware's long axis (both 180-deg symmetric yaws)
        if drop.is_bin:
            base_bin_yaw = drop.yaw + BIN_LONG_AXIS_OFFSET + self.grasp_cfg.finger_yaw_offset
            place_yaws = [base_bin_yaw, base_bin_yaw + math.pi]
        else:
            place_yaws = plan.gripper_yaws

        if self._best_orientation(
                drop.x, drop.y, transit_wrist_z, place_yaws, shift_along_shaft) is None:
            self.status(f'{label}: no IK solution above its drop-off, not picking it up')
            return False
        mk = self.planner.make_pose

        self.status(f'{label}: picking')
        steps = [
            ('open gripper', self.gripper.open),
            ('move above tool', lambda: self.planner.move_to_pose(
                mk(plan.x, plan.y, plan.pre_grasp_wrist_z, quat))),
            ('go down', lambda: self.planner.move_linear(
                mk(plan.x, plan.y, plan.grasp_wrist_z, quat), avoid_collisions=False)),
            ('close gripper', self.gripper.close),
            ('lift', lambda: self.planner.move_linear(
                mk(plan.x, plan.y, plan.lift_wrist_z, quat), avoid_collisions=False)),
        ]
        if not self._run_steps(label, steps):
            return False

        place_res = self._best_orientation(
            drop.x, drop.y, transit_wrist_z, place_yaws, shift_along_shaft)
        if place_res is None:
            self.status(f'{label}: no IK solution above the drop-off spot, still holding it')
            return False
        place_quat, _, place_x, place_y = place_res

        self.status(f'{label}: placing')
        steps = [
            ('move to drop-off', lambda: self.planner.move_to_pose(
                mk(place_x, place_y, transit_wrist_z, place_quat))),
            ('lower above bin rim', lambda: self.planner.move_linear(
                mk(place_x, place_y, place_wrist_z, place_quat),
                avoid_collisions=drop_collisions)),
            ('open gripper', self.gripper.open),
            ('go up', lambda: self.planner.move_linear(
                mk(place_x, place_y, transit_wrist_z, place_quat),
                avoid_collisions=drop_collisions)),
            ('return to observe pose', lambda: self.planner.move_to_joints(self.observe)),
        ]
        return self._run_steps(label, steps)

    # ------------------------------------------------------------------ bins

    def _bin_pose(self, label):
        """(x, y, z, yaw) of the bin_<label> frame in base_link, or None if missing/stale."""
        frame = f'{self.bin_frame_prefix}{label}'
        try:
            tf = self.tf_buffer.lookup_transform(self.planner.base_frame, frame, Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if age > self.bin_frame_max_age:
            return None
        t = tf.transform.translation
        yaw = yaw_from_quaternion(tf.transform.rotation)
        return t.x, t.y, t.z, yaw

    def _all_located_bin_xy(self):
        coords = []
        for t in TOOLS:
            pose = self._bin_pose(t)
            if pose is not None:
                coords.append((pose[0], pose[1]))
        return coords

    def _prepare_bins(self, label):
        """Wait for the bins to be located (first pick) and then lock them in place."""
        if not self.use_bin_frames or self._bins_locked:
            return
        deadline = time.time() + self.bin_wait_sec
        while self._bin_pose(label) is None and time.time() < deadline and rclpy.ok():
            time.sleep(0.2)
        missing = [t for t in self.tools_to_pick if self._bin_pose(t) is None]
        if missing:
            self.get_logger().warn(
                f'No bin frame yet for {missing}: not locking the bin poses '
                '(is every tag visible from the observe pose?)')
            return
        self._lock_bins()

    def _lock_bins(self):
        if self.dry_run or self.lock_cli is None:
            return
        if not self.lock_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(f'{self.bin_lock_service} not available, bins stay unlocked')
            return
        request = SetBool.Request()
        request.data = True
        future = self.lock_cli.call_async(request)
        deadline = time.time() + 5.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)
        try:
            result = future.result() if future.done() else None
        except Exception as ex:
            self.get_logger().error(f'Locking the bins failed: {ex}')
            return
        if result is not None and result.success:
            self._bins_locked = True
            self.get_logger().info('Bin poses locked')
        else:
            self.get_logger().warn('Could not lock the bin poses, they stay unlocked')

    def _drop_off(self, label, plan):
        if self.use_bin_frames:
            pose = self._bin_pose(label)
            if pose is not None:
                bx, by, bz, byaw = pose
                if abs(bz - plan.table_z) > self.bin_z_tolerance:
                    self.status(
                        f'{label}: bin frame z={bz:.3f} is {abs(bz - plan.table_z) * 100:.0f} cm '
                        f'from the table (z={plan.table_z:.3f}): check its tag and offset_xyz')
                    return None
                if not self._in_reach(bx, by):
                    self.status(f'{label}: its bin ({bx:.2f}, {by:.2f}) is outside reach_box')
                    return None
                return DropOff(bx, by, bz, byaw, True)
        if label in self.place:
            px, py = self.place[label]
            if not self._in_reach(px, py):
                self.status(f'{label}: place_{label} is outside reach_box')
                return None
            self.get_logger().warn(f'{label}: bin not located, using place_{label} instead')
            return DropOff(px, py, plan.table_z, 0.0, False)
        why = 'its bin has not been located' if self.use_bin_frames else 'bin frames are off'
        self.status(f'{label}: {why} and there is no place_{label}, skipping it')
        return None

    def _run_steps(self, label, steps):
        for name, step in steps:
            if not rclpy.ok():
                return False
            self.get_logger().info(f'{label}: {name}')
            if not step():
                self.status(f'{label}: failed to {name}')
                return False
        return True

    def wait_for_tool(self, label):
        """Average detections of ``label`` while ignoring tools already inside any bin."""
        time.sleep(self.settle_sec)
        since = time.time()
        deadline = since + self.detection_timeout
        bin_xy = self._all_located_bin_xy()

        while time.time() < deadline and rclpy.ok():
            with self._det_lock:
                fresh = [tools for t, tools in self._detections if t >= since]
            seen = []
            for tools in fresh:
                matches = []
                for det in tools:
                    if det.get('label') != label:
                        continue
                    if det.get('confidence', 1) < self.min_confidence:
                        continue
                    xy = tool_xy_from_detection(det)
                    if xy is not None and any(
                        math.hypot(xy[0] - bx, xy[1] - by) < BIN_EXCLUSION_RADIUS_M
                        for bx, by in bin_xy
                    ):
                        continue
                    matches.append(det)
                if matches:
                    seen.append(max(matches, key=lambda t: t.get('confidence', 0)))
            if len(seen) >= self.detections_to_average:
                return average_tool_poses(seen[-self.detections_to_average:])
            time.sleep(0.1)
        return None

    def has_tool_in_workspace(self, label, check_sec=1.5) -> bool:
        """Return True if at least one instance of ``label`` is still visible outside all bins."""
        time.sleep(self.settle_sec)
        since = time.time()
        deadline = since + check_sec
        bin_xy = self._all_located_bin_xy()

        while time.time() < deadline and rclpy.ok():
            with self._det_lock:
                fresh = [tools for t, tools in self._detections if t >= since]
            hits = 0
            for tools in fresh:
                for det in tools:
                    if det.get('label') != label:
                        continue
                    if det.get('confidence', 1) < self.min_confidence:
                        continue
                    xy = tool_xy_from_detection(det)
                    if xy is not None and any(
                        math.hypot(xy[0] - bx, xy[1] - by) < BIN_EXCLUSION_RADIUS_M
                        for bx, by in bin_xy
                    ):
                        continue
                    hits += 1
                    break
            if hits >= 2:
                return True
            time.sleep(0.1)
        return False

    def _best_orientation(self, x, y, wrist_z, yaws, shift_along_shaft=0.0):
        current = self.planner.current_joints()
        best, best_dist = None, float('inf')
        for yaw in yaws:
            # Tool shaft runs perpendicular (+pi/2) to the finger-closing yaw
            shaft_yaw = yaw + math.pi / 2.0
            tx = x + shift_along_shaft * math.cos(shaft_yaw)
            ty = y + shift_along_shaft * math.sin(shaft_yaw)
            quat = top_down_quaternion(yaw)
            sol = self.planner.compute_ik(self.planner.make_pose(tx, ty, wrist_z, quat))
            if sol is None:
                continue
            dist = joint_distance(sol, current)
            if dist < best_dist:
                best = (quat, yaw, tx, ty)
                best_dist = dist
        return best

    def _in_reach(self, x, y):
        x0, x1, y0, y1 = self.reach_box
        return x0 <= x <= x1 and y0 <= y <= y1


def main(args=None):
    rclpy.init(args=args)
    node = PickAndPlace()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
