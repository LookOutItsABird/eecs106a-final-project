"""Publish where the wrist-mounted RealSense is on the robot (static TF).

Lab 5 measured wrist_3_link -> camera_depth_optical_frame. But the RealSense driver already
publishes its own tree camera_link -> camera_depth_optical_frame / camera_color_optical_frame,
and a TF frame can only have one parent. So by default this node publishes
wrist_3_link -> camera_link instead, computed from the same measurement. That keeps the driver's
tree intact, so detect_tools can use camera_color_optical_frame.

On a D435, camera_link sits at the depth camera's origin, rotated from the optical frame by the
fixed "optical" rotation (optical z forward = camera_link x, optical x right = -camera_link y).

If the driver runs with publish_tf:=false, set child_frame:=camera_depth_optical_frame to
publish the Lab 5 transform directly.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from tf2_ros import StaticTransformBroadcaster

# rotation of camera_depth_optical_frame expressed in camera_link (REP 103 optical convention)
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


class CameraTF(Node):

    def __init__(self):
        super().__init__('camera_tf')
        parent = self.declare_parameter('parent_frame', 'wrist_3_link').value
        child = self.declare_parameter('child_frame', 'camera_link').value
        # wrist_3_link -> camera_depth_optical_frame, measured in Lab 5
        xyz = self.declare_parameter('optical_xyz', [-0.025, 0.13, 0.0]).value
        quat = self.declare_parameter('optical_quat_xyzw', [0.0, 0.0, 0.0, 1.0]).value

        T_parent_optical = np.eye(4)
        T_parent_optical[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T_parent_optical[:3, 3] = xyz

        if child == 'camera_link':
            T_link_optical = np.eye(4)
            T_link_optical[:3, :3] = R_LINK_OPTICAL
            T = T_parent_optical @ np.linalg.inv(T_link_optical)
        else:
            T = T_parent_optical

        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = parent
        tf.child_frame_id = child
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
            float(v) for v in T[:3, 3])
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = (float(v) for v in q)

        self.broadcaster = StaticTransformBroadcaster(self)
        self.broadcaster.sendTransform(tf)
        self.get_logger().info(
            f'Static TF {parent} -> {child}: xyz {np.round(T[:3, 3], 4).tolist()}, '
            f'quat {np.round(q, 4).tolist()}')


def main(args=None):
    rclpy.init(args=args)
    node = CameraTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
