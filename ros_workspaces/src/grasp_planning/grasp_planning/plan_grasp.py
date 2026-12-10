"""Turn a detected tool pose into gripper (wrist_3_link) targets for a top-down grasp.

Input: one entry of perception's /tool_detections JSON (all in base_link):
    label, x, y, z, yaw, length, width, height, table_z, elongation, ...
    The tool frame has z up and x along the tool, pointing toward its wider end
    (hex key bend / hammer head / screwdriver handle).

Output: a GraspPlan with
    - the fingertip point to grasp (shifted along the tool from its centroid, see GRASP_OFFSETS)
    - two gripper yaws 180 deg apart (a parallel gripper can grasp either way; the caller picks
      whichever needs less wrist rotation)
    - wrist_3_link heights for pre-grasp (above the tool), grasp, and lift
    - the IK target quaternion for each yaw (gripper pointing straight down)

The math here is plain Python/numpy so it can be tested offline. The ROS node at the bottom
(`ros2 run grasp_planning plan_grasp`) only visualizes the plans in RViz; pick_and_place.py
imports plan_grasp() directly.
"""
import json
import math
from dataclasses import dataclass, field

import numpy as np

# Where to grab each tool, along its x axis, as a fraction of its length from the centroid.
# Negative = away from the wide end, i.e. on the hammer handle / long arm of the hex key.
# A tool that is not listed here is grabbed at its centroid, and only the tools listed
# here can be tuned from grasp_planning.yaml (grasp_offset_<tool>). Tune these on the real tools.
DEFAULT_GRASP_OFFSETS = {
    'hex_key': -0.15,
    # the hammer head is wider than the gripper opens: grab the handle (x points to the head)
    'hammer': -0.20,
    # the mask centroid of a screwdriver already sits on its bulky handle: grab there
    'screwdriver': 0.0,
    # pliers: grab at the pivot, which is near the centroid
    'pliers': 0.0,
    # nearly square from above, so it is always grabbed in the middle (see plan_grasp)
    'measuring_tape': 0.0,
}

# Vertical nudge of the fingertips for each tool, in meters, added to the default grasp
# height (halfway up the tool). Positive = grab higher, negative = lower. The result is still
# never below min_fingertip_above_table. Tunable as grasp_z_offset_<tool> in grasp_planning.yaml.
DEFAULT_GRASP_Z_OFFSETS = {label: 0.0 for label in DEFAULT_GRASP_OFFSETS}


@dataclass
class GraspConfig:
    # distance from wrist_3_link to the fingertips along the tool axis (Lab 5: 0.135, measure!)
    gripper_length: float = 0.1425
    # fingertips start this far above the TOP of the tool before going down
    pre_grasp_clearance: float = 0.08
    # never put the fingertips closer than this to the table
    min_fingertip_above_table: float = 0.004
    # after grasping, lift the fingertips this far above the table
    lift_height: float = 0.12
    # angle (rad) from the wrist_3_link y axis to the direction the fingers close in.
    # 0 if the fingers close along wrist_3 y, pi/2 if they close along wrist_3 x.
    finger_yaw_offset: float = 0.0
    # widest thing the open gripper can fit around, used only for a warning
    max_grasp_width: float = 0.085
    grasp_offsets: dict = field(default_factory=lambda: dict(DEFAULT_GRASP_OFFSETS))
    grasp_z_offsets: dict = field(default_factory=lambda: dict(DEFAULT_GRASP_Z_OFFSETS))


@dataclass
class GraspPlan:
    label: str
    x: float                  # fingertip target in base_link
    y: float
    fingertip_z: float
    tool_yaw: float
    gripper_yaws: tuple       # two equivalent yaws (pi apart)
    pre_grasp_wrist_z: float
    grasp_wrist_z: float
    lift_wrist_z: float
    table_z: float
    fingertip_above_table: float
    warnings: list = field(default_factory=list)

    def quaternion(self, gripper_yaw):
        return top_down_quaternion(gripper_yaw)


def top_down_quaternion(yaw):
    """(x, y, z, w) for wrist_3_link pointing straight down, rotated ``yaw`` about base z.

    Straight down is (0, 1, 0, 0) (180 deg about y, as in Lab 5). Rotating that about the base
    z axis by yaw gives q = q_z(yaw) * (0, 1, 0, 0) = (-sin(yaw/2), cos(yaw/2), 0, 0).
    """
    return (-math.sin(yaw / 2.0), math.cos(yaw / 2.0), 0.0, 0.0)


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def plan_grasp(tool, cfg=None):
    """Plan a top-down grasp for one tool (dict from /tool_detections). Returns GraspPlan."""
    cfg = cfg or GraspConfig()
    label = tool['label']
    yaw = float(tool['yaw'])
    length = float(tool.get('length', 0.0))
    height = float(tool.get('height', 0.0))
    width = float(tool.get('width', 0.0))
    table_z = float(tool['table_z'])
    warnings = []

    # slide along the tool's own x axis to the grasp spot
    offset = cfg.grasp_offsets.get(label, 0.0) * length
    if float(tool.get('elongation', 10.0)) < 1.5:
        offset = 0.0  # nearly round from above (e.g. a measuring tape): grab the middle
        warnings.append('tool is not elongated, yaw is unreliable')
        # a squarish tool that is turned a little needs a wider opening than its width
        if max(length, width) * math.sqrt(2.0) > cfg.max_grasp_width:
            warnings.append(
                f'{label} may not fit the gripper if the yaw is off '
                f'({max(length, width) * 100:.1f} cm across, '
                f'opening {cfg.max_grasp_width * 100:.1f} cm)')
    gx = float(tool['x']) + offset * math.cos(yaw)
    gy = float(tool['y']) + offset * math.sin(yaw)

    # fingertips halfway up the tool (plus the per-tool z offset), but not into the table
    z_offset = cfg.grasp_z_offsets.get(label, 0.0)
    fingertip_above_table = max(height / 2.0 + z_offset, cfg.min_fingertip_above_table)
    fingertip_z = table_z + fingertip_above_table

    # fingers close across the tool (along the tool's y axis)
    gripper_yaw = wrap_angle(yaw + cfg.finger_yaw_offset)
    yaws = (gripper_yaw, wrap_angle(gripper_yaw + math.pi))

    if width > cfg.max_grasp_width:
        warnings.append(f'{label} looks {width * 100:.1f} cm wide, wider than the gripper')

    # pre-grasp starts above the tool, or above the grasp point if the z offset puts it higher
    top_z = max(table_z + height, fingertip_z)
    return GraspPlan(
        label=label,
        x=gx,
        y=gy,
        fingertip_z=fingertip_z,
        tool_yaw=yaw,
        gripper_yaws=yaws,
        pre_grasp_wrist_z=top_z + cfg.pre_grasp_clearance + cfg.gripper_length,
        grasp_wrist_z=fingertip_z + cfg.gripper_length,
        lift_wrist_z=table_z + cfg.lift_height + cfg.gripper_length,
        table_z=table_z,
        fingertip_above_table=fingertip_above_table,
        warnings=warnings,
    )


def average_tool_poses(tools):
    """Combine several detections of the same tool into one, to average out noise.

    Positions and sizes are averaged. Yaw is averaged as an axis (mod pi, using doubled angles),
    and the direction along that axis is decided by majority vote, so one frame where perception
    picked the other end as 'wider' doesn't produce a yaw 90 deg off.
    """
    if not tools:
        return None
    out = dict(tools[-1])
    for key in ('x', 'y', 'z', 'length', 'width', 'height', 'table_z', 'elongation',
                'confidence'):
        vals = [t[key] for t in tools if key in t]
        if vals:
            out[key] = float(np.median(vals))
    yaws = np.array([t['yaw'] for t in tools])
    axis = 0.5 * math.atan2(np.mean(np.sin(2 * yaws)), np.mean(np.cos(2 * yaws)))
    votes = np.sum(np.cos(yaws - axis) >= 0)
    out['yaw'] = axis if votes * 2 >= len(yaws) else wrap_angle(axis + math.pi)
    return out


def grasp_config_from_node(node):
    """Declare the grasp parameters on a ROS node (see config/grasp_planning.yaml)."""
    d = GraspConfig()

    def p(name, default):
        if not node.has_parameter(name):
            node.declare_parameter(name, default)
        return node.get_parameter(name).value

    offsets = {label: float(p(f'grasp_offset_{label}', off))
               for label, off in DEFAULT_GRASP_OFFSETS.items()}
    z_offsets = {label: float(p(f'grasp_z_offset_{label}', off))
                 for label, off in DEFAULT_GRASP_Z_OFFSETS.items()}
    return GraspConfig(
        gripper_length=float(p('gripper_length', d.gripper_length)),
        pre_grasp_clearance=float(p('pre_grasp_clearance', d.pre_grasp_clearance)),
        min_fingertip_above_table=float(
            p('min_fingertip_above_table', d.min_fingertip_above_table)),
        lift_height=float(p('lift_height', d.lift_height)),
        finger_yaw_offset=float(p('finger_yaw_offset', d.finger_yaw_offset)),
        max_grasp_width=float(p('max_grasp_width', d.max_grasp_width)),
        grasp_offsets=offsets,
        grasp_z_offsets=z_offsets,
    )


# ---------------------------------------------------------------------- visualization node

def main(args=None):
    """Subscribe to /tool_detections and publish the planned grasps for RViz.

    /grasp_poses    PoseArray: wrist_3_link grasp target for each tool
    /grasp_markers  MarkerArray: gripper finger positions + approach line
    """
    import rclpy
    from geometry_msgs.msg import Point, Pose, PoseArray
    from rclpy.node import Node
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker, MarkerArray

    class PlanGraspNode(Node):
        def __init__(self):
            super().__init__('plan_grasp')
            self.cfg = grasp_config_from_node(self)
            self.finger_gap = float(self.declare_parameter('marker_finger_gap', 0.04).value)
            self.pose_pub = self.create_publisher(PoseArray, '/grasp_poses', 1)
            self.marker_pub = self.create_publisher(MarkerArray, '/grasp_markers', 1)
            self.create_subscription(String, '/tool_detections', self.on_tools, 1)

        def on_tools(self, msg):
            data = json.loads(msg.data)
            frame = data.get('frame_id', 'base_link')
            stamp = self.get_clock().now().to_msg()
            poses = PoseArray()
            poses.header.frame_id = frame
            poses.header.stamp = stamp
            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers.markers.append(clear)

            for i, tool in enumerate(data.get('tools', [])):
                plan = plan_grasp(tool, self.cfg)
                qx, qy, qz, qw = plan.quaternion(plan.gripper_yaws[0])
                pose = Pose()
                pose.position.x, pose.position.y = plan.x, plan.y
                pose.position.z = plan.grasp_wrist_z
                pose.orientation.x, pose.orientation.y = qx, qy
                pose.orientation.z, pose.orientation.w = qz, qw
                poses.poses.append(pose)

                # two spheres where the fingertips will be, plus a line down from pre-grasp
                close_dir = (-math.sin(plan.tool_yaw), math.cos(plan.tool_yaw))
                fingers = Marker()
                fingers.header = poses.header
                fingers.ns, fingers.id = 'grasp_fingers', i
                fingers.type = Marker.SPHERE_LIST
                fingers.scale.x = fingers.scale.y = fingers.scale.z = 0.012
                fingers.color.r, fingers.color.g, fingers.color.b, fingers.color.a = (
                    1.0, 0.2, 0.8, 1.0)
                for s in (-1, 1):
                    fingers.points.append(Point(
                        x=plan.x + s * self.finger_gap / 2 * close_dir[0],
                        y=plan.y + s * self.finger_gap / 2 * close_dir[1],
                        z=plan.fingertip_z))
                approach = Marker()
                approach.header = poses.header
                approach.ns, approach.id = 'grasp_approach', i
                approach.type = Marker.LINE_STRIP
                approach.scale.x = 0.003
                approach.color.r, approach.color.g, approach.color.b, approach.color.a = (
                    1.0, 0.2, 0.8, 0.8)
                approach.points = [
                    Point(x=plan.x, y=plan.y,
                          z=plan.pre_grasp_wrist_z - self.cfg.gripper_length),
                    Point(x=plan.x, y=plan.y, z=plan.fingertip_z)]
                markers.markers += [fingers, approach]
                for w in plan.warnings:
                    self.get_logger().warn(f'{plan.label}: {w}', throttle_duration_sec=5.0)

            self.pose_pub.publish(poses)
            self.marker_pub.publish(markers)

    rclpy.init(args=args)
    node = PlanGraspNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
