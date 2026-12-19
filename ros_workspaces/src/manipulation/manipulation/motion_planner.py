"""MoveIt 2 + UR controller interface for pick_and_place.py (same services as Lab 5).

    /compute_ik               IK for wrist_3_link poses
    /plan_kinematic_path      collision-aware joint-space plans (RRTConnect)
    /compute_cartesian_path   straight-line moves (going down to grasp, lifting)
    /scaled_joint_trajectory_controller/follow_joint_trajectory   runs the plans

All methods block, so call them from a worker thread while the node is spun by an executor
in another thread (pick_and_place.py does this). Every motion is slowed by velocity_scaling.
With dry_run=True everything is planned but nothing is sent to the robot.
"""
import copy
import threading
import time

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionIK
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import JointState


class MotionPlanner:

    def __init__(self, node, group='ur_manipulator', ik_link='wrist_3_link',
                 base_frame='base_link', velocity_scaling=0.2, acceleration_scaling=0.2,
                 planning_time=5.0, controller='scaled_joint_trajectory_controller',
                 dry_run=False):
        self.node = node
        self.log = node.get_logger()
        self.group = group
        self.ik_link = ik_link
        self.base_frame = base_frame
        self.velocity_scaling = velocity_scaling
        self.acceleration_scaling = acceleration_scaling
        self.planning_time = planning_time
        self.controller = controller
        self.dry_run = dry_run

        cb = ReentrantCallbackGroup()
        self.ik_cli = node.create_client(GetPositionIK, '/compute_ik', callback_group=cb)
        self.plan_cli = node.create_client(
            GetMotionPlan, '/plan_kinematic_path', callback_group=cb)
        self.cart_cli = node.create_client(
            GetCartesianPath, '/compute_cartesian_path', callback_group=cb)
        self.switch_cli = node.create_client(
            SwitchController, '/controller_manager/switch_controller', callback_group=cb)
        # In a dry run the trajectory action client is never created, so nothing can be sent.
        self.exec_ac = None if dry_run else ActionClient(
            node, FollowJointTrajectory, f'/{controller}/follow_joint_trajectory',
            callback_group=cb)

        self._joint_state = None
        self._js_lock = threading.Lock()
        node.create_subscription(JointState, '/joint_states', self._on_joint_state, 10,
                                 callback_group=cb)

    # ------------------------------------------------------------------ setup

    def _on_joint_state(self, msg):
        with self._js_lock:
            self._joint_state = msg

    def current_joints(self):
        with self._js_lock:
            return copy.deepcopy(self._joint_state)

    def wait_until_ready(self, timeout=30.0):
        """Wait for joint states and the MoveIt services. Returns False on timeout."""
        deadline = time.time() + timeout
        while self.current_joints() is None:
            if time.time() > deadline:
                self.log.error('No /joint_states. Is the UR driver running?')
                return False
            time.sleep(0.1)
        for cli, name in [(self.ik_cli, '/compute_ik'), (self.plan_cli, '/plan_kinematic_path'),
                          (self.cart_cli, '/compute_cartesian_path')]:
            if not cli.wait_for_service(timeout_sec=max(deadline - time.time(), 1.0)):
                self.log.error(f'{name} not available. Is MoveIt running?')
                return False
        if not self.dry_run and not self.exec_ac.wait_for_server(
                timeout_sec=max(deadline - time.time(), 1.0)):
            self.log.error(f'{self.controller} action server not available')
            return False
        return True

    def activate_trajectory_controller(self):
        """After free-driving, the trajectory controller may be inactive (same as Lab 5)."""
        if self.dry_run or not self.switch_cli.wait_for_service(timeout_sec=3.0):
            return
        req = SwitchController.Request()
        req.activate_controllers = [self.controller]
        req.deactivate_controllers = ['freedrive_mode_controller', 'forward_position_controller',
                                      'forward_velocity_controller']
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        res = self._wait(self.switch_cli.call_async(req), 5.0)
        if res is None or not res.ok:
            self.log.warn(f'Could not switch to {self.controller}')

    # ------------------------------------------------------------------ planning

    def make_pose(self, x, y, z, quat_xyzw):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
        (pose.orientation.x, pose.orientation.y,
         pose.orientation.z, pose.orientation.w) = [float(v) for v in quat_xyzw]
        return pose

    def compute_ik(self, pose, seed=None, avoid_collisions=True):
        """Joint solution (JointState) for wrist_3_link at ``pose`` (base frame), or None."""
        req = GetPositionIK.Request()
        ps = PoseStamped()
        ps.header.frame_id = self.base_frame
        ps.pose = pose
        req.ik_request.group_name = self.group
        req.ik_request.ik_link_name = self.ik_link
        req.ik_request.pose_stamped = ps
        req.ik_request.robot_state.joint_state = seed or self.current_joints()
        req.ik_request.avoid_collisions = avoid_collisions
        req.ik_request.timeout = Duration(sec=2)
        res = self._wait(self.ik_cli.call_async(req), 5.0)
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            code = None if res is None else res.error_code.val
            self.log.warn(f'IK failed (code {code}) for ({pose.position.x:.3f}, '
                          f'{pose.position.y:.3f}, {pose.position.z:.3f})')
            return None
        return res.solution.joint_state

    def plan_to_joints(self, target):
        """Collision-free joint-space trajectory to ``target`` (JointState), or None."""
        req = GetMotionPlan.Request()
        r = req.motion_plan_request
        r.group_name = self.group
        r.allowed_planning_time = self.planning_time
        r.num_planning_attempts = 5
        r.planner_id = 'RRTConnectkConfigDefault'
        r.max_velocity_scaling_factor = self.velocity_scaling
        r.max_acceleration_scaling_factor = self.acceleration_scaling
        r.start_state = self._robot_state()
        goal = Constraints()
        names = set(self.current_joints().name)
        for name, pos in zip(target.name, target.position):
            if name in names:
                goal.joint_constraints.append(JointConstraint(
                    joint_name=name, position=pos,
                    tolerance_above=0.005, tolerance_below=0.005, weight=1.0))
        r.goal_constraints.append(goal)
        res = self._wait(self.plan_cli.call_async(req), self.planning_time + 5.0)
        if res is None or res.motion_plan_response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.log.warn('Joint-space planning failed')
            return None
        return res.motion_plan_response.trajectory

    def plan_cartesian(self, poses, min_fraction=0.95, avoid_collisions=True):
        """Straight-line trajectory through ``poses`` (list of Pose), or None."""
        req = GetCartesianPath.Request()
        req.header.frame_id = self.base_frame
        req.start_state = self._robot_state()
        req.group_name = self.group
        req.link_name = self.ik_link
        req.waypoints = list(poses)
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = avoid_collisions
        res = self._wait(self.cart_cli.call_async(req), 10.0)
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            self.log.warn('Cartesian planning failed')
            return None
        if res.fraction < min_fraction:
            self.log.warn(f'Cartesian path only {res.fraction * 100:.0f}% feasible')
            return None
        # compute_cartesian_path times the path at full speed: slow it down
        _scale_trajectory_time(res.solution.joint_trajectory, 1.0 / self.velocity_scaling)
        return res.solution

    # ------------------------------------------------------------------ execution

    def execute(self, trajectory):
        """Run a RobotTrajectory on the controller. Returns True when it finished OK."""
        jt = trajectory.joint_trajectory
        if not jt.points:
            return True
        duration = _to_sec(jt.points[-1].time_from_start)
        if self.dry_run or self.exec_ac is None:
            self.log.info(f'[dry run] would execute a {duration:.1f} s trajectory')
            return True
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt
        handle = self._wait(self.exec_ac.send_goal_async(goal), 5.0)
        if handle is None or not handle.accepted:
            self.log.error('Trajectory rejected by the controller')
            return False
        result = self._wait(handle.get_result_async(), duration + 15.0)
        if result is None:
            self.log.error('Trajectory timed out, cancelling')
            handle.cancel_goal_async()
            return False
        if result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.log.error(f'Trajectory failed: {result.result.error_string}')
            return False
        return True

    def move_to_joints(self, target):
        traj = self.plan_to_joints(target)
        return traj is not None and self.execute(traj)

    def move_to_pose(self, pose):
        """IK, then a collision-free joint-space move."""
        sol = self.compute_ik(pose)
        return sol is not None and self.move_to_joints(sol)

    def move_linear(self, pose, avoid_collisions=True):
        """Straight line to ``pose``; falls back to a joint-space move if that fails."""
        traj = self.plan_cartesian([pose], avoid_collisions=avoid_collisions)
        if traj is not None:
            return self.execute(traj)
        self.log.warn('Falling back to a joint-space move')
        return self.move_to_pose(pose)

    # ------------------------------------------------------------------ helpers

    def _robot_state(self):
        state = RobotState()
        state.joint_state = self.current_joints()
        return state

    def _wait(self, future, timeout):
        """Block (in a worker thread) until a future finishes. Returns its result or None."""
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                return None
            time.sleep(0.01)
        try:
            return future.result()
        except Exception as ex:  # service died, etc.
            self.log.error(f'Request failed: {ex}')
            return None


def joint_distance(a, b):
    """Largest absolute joint difference between two JointStates (matched by name)."""
    pos_b = dict(zip(b.name, b.position))
    return max((abs(p - pos_b[n]) for n, p in zip(a.name, a.position) if n in pos_b),
               default=float('inf'))


def _to_sec(d):
    return d.sec + d.nanosec * 1e-9


def _from_sec(t):
    sec = int(t)
    return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1000000000)


def _scale_trajectory_time(jt, k):
    """Make a JointTrajectory k times slower (k > 1), keeping the same path."""
    if k <= 1.0:
        return
    for pt in jt.points:
        pt.time_from_start = _from_sec(_to_sec(pt.time_from_start) * k)
        pt.velocities = [v / k for v in pt.velocities]
        pt.accelerations = [a / (k * k) for a in pt.accelerations]
