"""Pick up each detected tool and put it in its bin.

    ros2 launch manipulation manipulation.launch.py             # whole system
    ros2 run manipulation pick_and_place --ros-args --params-file ...   # just this node

For each tool in ``tools_to_pick`` (on startup if auto_start, else on /pick_request "all"),
and for every single tool name sent on /pick_request:
  1. go to the observe pose (where the arm was when this node started, unless observe_joints
     is set) and wait for a few fresh /tool_detections of that tool, averaged
  2. on the first pick, wait for the bin_<tool> frames from perception's bin_localizer (built
     from the ArUco tags), then lock them (bin_lock_service) so they stop moving
  3. plan the grasp (grasp_planning.plan_grasp) and pick the gripper yaw needing the least
     wrist rotation; find the tool's drop-off (bin frame, else place_<tool>) BEFORE touching it
  4. open -> move above the tool -> straight down -> close -> straight up
  5. move above the tool's bin -> straight down -> open -> straight up
  6. back to the observe pose

    ros2 topic pub --once /pick_request std_msgs/String "{data: all}"          # all tools
    ros2 topic pub --once /pick_request std_msgs/String "{data: hammer}"       # just one
    ros2 topic echo /pick_status                                                # progress

Set dry_run:=true to plan every motion without moving the robot or the gripper.
"""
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

# Must match CLASS_NAMES in perception/tool_classes.py and the bins in perception/config/bins.yaml
def _parse_bool(value):
    """True/False from a bool or a 'true'/'false'-like string, None if it is neither."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off'):
        return False
    return None


TOOLS = ('hex_key', 'hammer', 'screwdriver', 'pliers', 'measuring_tape')


@dataclass
class DropOff:
    """Where a tool is released: x, y and the height of the surface it lands on (base_link)."""

    x: float
    y: float
    floor_z: float       # the bin floor, or the table for a place_<tool> spot
    is_bin: bool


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
        # false: wait for a /pick_request instead of moving as soon as everything is up
        self.auto_start = bool(param('auto_start', False))
        # Parsed strictly: a launch argument can arrive as a string ('true', 'false', ''), and
        # bool('false') is True / bool('') is False. Anything unrecognized refuses to start.
        raw_dry_run = param('dry_run', False)
        self.dry_run = _parse_bool(raw_dry_run)
        if self.dry_run is None:
            raise ValueError(f'dry_run must be true or false, got {raw_dry_run!r}')
        self.get_logger().warn(f'dry_run = {self.dry_run} (raw value {raw_dry_run!r})')
        # observe pose: 6 joint angles in the order of observe_joint_names. All zeros = use the
        # pose the arm is in when this node starts (free-drive it there first, as in Lab 5).
        self.observe_joint_names = list(param('observe_joint_names', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']))
        self.observe_joints = [float(v) for v in param('observe_joints', [0.0] * 6)]
        # Optional fixed drop-off [x, y] per tool, only used when its bin has not been located.
        # NaN = not set (an empty list default would make ROS read the parameter as bytes).
        self.place = {}
        for t in TOOLS:
            spot = [float(v) for v in param(f'place_{t}', [float('nan')] * 2)]
            if len(spot) == 2 and not any(math.isnan(v) for v in spot):
                self.place[t] = spot
        self.place_drop_height = float(param('place_drop_height', 0.01))

        # drop-offs from the ArUco-tag bins (TF frames bin_<tool> from perception's bin_localizer)
        self.use_bin_frames = bool(param('use_bin_frames', True))
        self.bin_frame_prefix = str(param('bin_frame_prefix', 'bin_'))
        self.bin_frame_max_age = float(param('bin_frame_max_age', 2.0))
        self.bin_lock_service = str(param('bin_lock_service', '/bin_localizer/lock_bins'))
        self.bin_clearance_height = float(param('bin_clearance_height', 0.10))
        self.bin_z_tolerance = float(param('bin_z_tolerance', 0.15))
        self.bin_check_collisions = bool(param('bin_check_collisions', False))
        self.bin_wait_sec = float(param('bin_wait_sec', 10.0))
        self._bins_locked = False
        self.detections_to_average = int(param('detections_to_average', 3))
        self.detection_timeout = float(param('detection_timeout', 15.0))
        self.settle_sec = float(param('settle_sec', 1.0))
        self.min_confidence = float(param('min_confidence', 0.7))
        # safety box for the fingertip target in base_link: [x_min, x_max, y_min, y_max]
        self.reach_box = [float(v) for v in param('reach_box', [-0.9, 0.9, -0.9, 0.9])]

        self.grasp_cfg = grasp_config_from_node(self)
        self.planner = MotionPlanner(
            self,
            velocity_scaling=float(param('velocity_scaling', 0.2)),
            acceleration_scaling=float(param('acceleration_scaling', 0.2)),
            planning_time=float(param('planning_time', 5.0)),
            controller=param('controller', 'scaled_joint_trajectory_controller'),
            dry_run=self.dry_run)
        self.gripper = GripperController(
            self,
            service=param('gripper_service', '/toggle_gripper'),
            starts_open=bool(param('gripper_starts_open', True)),
            settle_sec=float(param('gripper_settle_sec', 1.0)),
            dry_run=self.dry_run)

        self._detections = []  # (receive_time, tools list)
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
            for t in self.tools_to_pick:
                self.requests.put(t)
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
            for t in self.tools_to_pick:
                self.requests.put(t)
        elif label in TOOLS:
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
            ok = self.pick_and_place(label)
            self.status(f'{label}: {"done" if ok else "FAILED"}')
            if self.requests.empty():
                self.status('Waiting for /pick_request')

    def _observe_pose(self):
        if any(abs(v) > 1e-6 for v in self.observe_joints):
            js = JointState()
            js.name = self.observe_joint_names
            js.position = self.observe_joints
            return js
        js = self.planner.current_joints()
        self.get_logger().info(
            'Observe pose = current pose: ' + ', '.join(f'{p:.3f}' for p in js.position))
        return js

    # ------------------------------------------------------------------ one tool

    def pick_and_place(self, label):
        self.status(f'{label}: looking for it')
        if not self.planner.move_to_joints(self.observe):
            return False
        tool = self.wait_for_tool(label)
        if tool is None:
            self.status(f'{label}: not seen in {self.detection_timeout:.0f} s')
            return False
        self._prepare_bins(label)

        plan = plan_grasp(tool, self.grasp_cfg)
        for w in plan.warnings:
            self.get_logger().warn(f'{label}: {w}')
        if not self._in_reach(plan.x, plan.y):
            self.status(f'{label}: grasp point outside reach_box')
            return False

        # find where it goes BEFORE touching it, so a missing bin never leaves us holding a tool
        drop = self._drop_off(label, plan)
        if drop is None:
            return False
        fingertip_offset = plan.fingertip_above_table + self.grasp_cfg.gripper_length
        # the tool's bottom is fingertip_above_table below the fingertips (it sat on the table)
        place_wrist_z = drop.floor_z + self.place_drop_height + fingertip_offset
        if drop.is_bin:
            hover_wrist_z = drop.floor_z + self.bin_clearance_height + fingertip_offset
            transit_wrist_z = max(plan.lift_wrist_z, hover_wrist_z)
        else:
            transit_wrist_z = plan.lift_wrist_z
        # straight moves into a bin only check collisions if the bin is in the planning scene
        drop_collisions = self.bin_check_collisions if drop.is_bin else False
        where = f'bin_{label}' if drop.is_bin else f'place_{label}'
        self.get_logger().info(
            f'{label}: grasp at ({plan.x:.3f}, {plan.y:.3f}, {plan.fingertip_z:.3f}), '
            f'tool yaw {math.degrees(plan.tool_yaw):.0f} deg, drop-off {where} at '
            f'({drop.x:.3f}, {drop.y:.3f}), floor z {drop.floor_z:.3f}')

        # of the two equivalent gripper yaws, use the one closest to the current wrist
        quat = self._best_orientation(plan.x, plan.y, plan.pre_grasp_wrist_z, plan.gripper_yaws)
        if quat is None:
            self.status(f'{label}: no IK solution above the tool')
            return False
        if self._best_orientation(drop.x, drop.y, transit_wrist_z, plan.gripper_yaws) is None:
            self.status(f'{label}: no IK solution above its drop-off, not picking it up')
            return False
        mk = self.planner.make_pose

        self.status(f'{label}: picking')
        steps = [
            ('open gripper', self.gripper.open),
            ('move above tool', lambda: self.planner.move_to_pose(
                mk(plan.x, plan.y, plan.pre_grasp_wrist_z, quat))),
            # the fingers have to touch the tool, so no collision checking on the way down
            ('go down', lambda: self.planner.move_linear(
                mk(plan.x, plan.y, plan.grasp_wrist_z, quat), avoid_collisions=False)),
            ('close gripper', self.gripper.close),
            ('lift', lambda: self.planner.move_linear(
                mk(plan.x, plan.y, plan.lift_wrist_z, quat), avoid_collisions=False)),
        ]
        if not self._run_steps(label, steps):
            return False

        # carry it over the drop-off, lower it, let go. Same gripper yaw choices as for the pick,
        # so the tool keeps the orientation it had on the table.
        place_quat = self._best_orientation(drop.x, drop.y, transit_wrist_z, plan.gripper_yaws)
        if place_quat is None:
            self.status(f'{label}: no IK solution above the drop-off spot, still holding it')
            return False

        self.status(f'{label}: placing')
        steps = [
            ('move to drop-off', lambda: self.planner.move_to_pose(
                mk(drop.x, drop.y, transit_wrist_z, place_quat))),
            ('go down', lambda: self.planner.move_linear(
                mk(drop.x, drop.y, place_wrist_z, place_quat),
                avoid_collisions=drop_collisions)),
            ('open gripper', self.gripper.open),
            ('go up', lambda: self.planner.move_linear(
                mk(drop.x, drop.y, transit_wrist_z, place_quat),
                avoid_collisions=drop_collisions)),
            ('return to observe pose', lambda: self.planner.move_to_joints(self.observe)),
        ]
        return self._run_steps(label, steps)

    # ------------------------------------------------------------------ bins

    def _bin_position(self, label):
        """(x, y, z) of the bin_<label> frame in base_link, or None if missing or stale."""
        frame = f'{self.bin_frame_prefix}{label}'
        try:
            tf = self.tf_buffer.lookup_transform(self.planner.base_frame, frame, Time())
        except TransformException:
            return None
        age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if age > self.bin_frame_max_age:
            return None  # bin_localizer stopped publishing it
        t = tf.transform.translation
        return t.x, t.y, t.z

    def _prepare_bins(self, label):
        """Wait for the bins to be located (first pick) and then lock them in place."""
        if not self.use_bin_frames or self._bins_locked:
            return
        deadline = time.time() + self.bin_wait_sec
        while self._bin_position(label) is None and time.time() < deadline and rclpy.ok():
            time.sleep(0.2)
        missing = [t for t in self.tools_to_pick if self._bin_position(t) is None]
        if missing:
            # keep observing: bin_localizer keeps refining them and we try to lock on a later pick
            self.get_logger().warn(
                f'No bin frame yet for {missing}: not locking the bin poses '
                '(is every tag visible from the observe pose?)')
            return
        self._lock_bins()

    def _lock_bins(self):
        """Call bin_localizer's lock service so the bin poses stop updating."""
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
        except Exception as ex:  # service died, etc.
            self.get_logger().error(f'Locking the bins failed: {ex}')
            return
        if result is not None and result.success:
            self._bins_locked = True
            self.get_logger().info('Bin poses locked')
        else:
            self.get_logger().warn('Could not lock the bin poses, they stay unlocked')

    def _drop_off(self, label, plan):
        """Where ``label`` goes: its bin frame if located, else place_<label>. None = skip it."""
        if self.use_bin_frames:
            pos = self._bin_position(label)
            if pos is not None:
                bx, by, bz = pos
                if abs(bz - plan.table_z) > self.bin_z_tolerance:
                    self.status(
                        f'{label}: bin frame z={bz:.3f} is {abs(bz - plan.table_z) * 100:.0f} cm '
                        f'from the table (z={plan.table_z:.3f}): check its tag and offset_xyz')
                    return None
                if not self._in_reach(bx, by):
                    self.status(f'{label}: its bin ({bx:.2f}, {by:.2f}) is outside reach_box')
                    return None
                return DropOff(bx, by, bz, True)
        if label in self.place:
            px, py = self.place[label]
            if not self._in_reach(px, py):
                self.status(f'{label}: place_{label} is outside reach_box')
                return None
            self.get_logger().warn(f'{label}: bin not located, using place_{label} instead')
            return DropOff(px, py, plan.table_z, False)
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
        """Average several detections of ``label`` taken after the arm settled."""
        time.sleep(self.settle_sec)
        since = time.time()
        deadline = since + self.detection_timeout
        while time.time() < deadline and rclpy.ok():
            with self._det_lock:
                fresh = [tools for t, tools in self._detections if t >= since]
            seen = []
            for tools in fresh:
                matches = [t for t in tools if t['label'] == label
                           and t.get('confidence', 1) >= self.min_confidence]
                if matches:
                    seen.append(max(matches, key=lambda t: t.get('confidence', 0)))
            if len(seen) >= self.detections_to_average:
                return average_tool_poses(seen[-self.detections_to_average:])
            time.sleep(0.1)
        return None

    def _best_orientation(self, x, y, wrist_z, yaws):
        """The yaw (as a quaternion) whose IK solution is closest to the current joints."""
        current = self.planner.current_joints()
        best, best_dist = None, float('inf')
        for yaw in yaws:
            quat = top_down_quaternion(yaw)
            sol = self.planner.compute_ik(self.planner.make_pose(x, y, wrist_z, quat))
            if sol is None:
                continue
            dist = joint_distance(sol, current)
            if dist < best_dist:
                best, best_dist = quat, dist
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
