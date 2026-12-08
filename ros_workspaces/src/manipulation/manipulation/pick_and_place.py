"""Pick up each detected tool and put it at its drop-off spot.

    ros2 launch manipulation manipulation.launch.py             # whole system
    ros2 run manipulation pick_and_place --ros-args --params-file ...   # just this node

For each tool in ``tools_to_pick`` (on startup if auto_start, else on /pick_request "all"),
and for every single tool name sent on /pick_request:
  1. go to the observe pose (where the arm was when this node started, unless observe_joints
     is set) and wait for a few fresh /tool_detections of that tool, averaged
  2. plan the grasp (grasp_planning.plan_grasp) and pick the gripper yaw needing the least
     wrist rotation
  3. open -> move above the tool -> straight down -> close -> straight up
  4. move above the tool's drop-off spot -> straight down -> open -> straight up
  5. back to the observe pose

    ros2 topic pub --once /pick_request std_msgs/String "{data: all}"      # all tools
    ros2 topic pub --once /pick_request std_msgs/String "{data: wrench}"   # just one
    ros2 topic echo /pick_status                                            # progress

Set dry_run:=true to plan every motion without moving the robot or the gripper.
"""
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
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from manipulation.gripper_controller import GripperController
from manipulation.motion_planner import joint_distance, MotionPlanner

TOOLS = ('wrench', 'hex_key', 'bolt')


class PickAndPlace(Node):

    def __init__(self):
        super().__init__('pick_and_place')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.tools_to_pick = [t for t in param('tools_to_pick', list(TOOLS))]
        # false: wait for a /pick_request instead of moving as soon as everything is up
        self.auto_start = bool(param('auto_start', False))
        self.dry_run = bool(param('dry_run', False))
        # observe pose: 6 joint angles in the order of observe_joint_names. All zeros = use the
        # pose the arm is in when this node starts (free-drive it there first, as in Lab 5).
        self.observe_joint_names = list(param('observe_joint_names', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']))
        self.observe_joints = [float(v) for v in param('observe_joints', [0.0] * 6)]
        self.place = {t: [float(v) for v in param(f'place_{t}', d)]
                      for t, d in zip(TOOLS, ([0.35, 0.45], [0.45, 0.45], [0.55, 0.45]))}
        self.place_drop_height = float(param('place_drop_height', 0.01))
        self.detections_to_average = int(param('detections_to_average', 3))
        self.detection_timeout = float(param('detection_timeout', 15.0))
        self.settle_sec = float(param('settle_sec', 1.0))
        self.min_confidence = float(param('min_confidence', 0.4))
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

        plan = plan_grasp(tool, self.grasp_cfg)
        for w in plan.warnings:
            self.get_logger().warn(f'{label}: {w}')
        if not self._in_reach(plan.x, plan.y) or not self._in_reach(*self.place[label]):
            self.status(f'{label}: grasp or drop-off point outside reach_box')
            return False
        self.get_logger().info(
            f'{label}: grasp at ({plan.x:.3f}, {plan.y:.3f}, {plan.fingertip_z:.3f}), '
            f'tool yaw {math.degrees(plan.tool_yaw):.0f} deg')

        # of the two equivalent gripper yaws, use the one closest to the current wrist
        quat = self._best_orientation(plan.x, plan.y, plan.pre_grasp_wrist_z, plan.gripper_yaws)
        if quat is None:
            self.status(f'{label}: no IK solution above the tool')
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

        # put it down at the same fingertip height above the table it was picked at
        px, py = self.place[label]
        place_wrist_z = (plan.table_z + plan.fingertip_above_table + self.place_drop_height
                         + self.grasp_cfg.gripper_length)
        place_quat = self._best_orientation(px, py, plan.lift_wrist_z, plan.gripper_yaws)
        if place_quat is None:
            self.status(f'{label}: no IK solution above the drop-off spot, still holding it')
            return False

        self.status(f'{label}: placing')
        steps = [
            ('move to drop-off', lambda: self.planner.move_to_pose(
                mk(px, py, plan.lift_wrist_z, place_quat))),
            ('go down', lambda: self.planner.move_linear(
                mk(px, py, place_wrist_z, place_quat), avoid_collisions=False)),
            ('open gripper', self.gripper.open),
            ('go up', lambda: self.planner.move_linear(
                mk(px, py, plan.lift_wrist_z, place_quat), avoid_collisions=False)),
            ('return to observe pose', lambda: self.planner.move_to_joints(self.observe)),
        ]
        return self._run_steps(label, steps)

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
