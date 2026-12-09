"""Detect ArUco tags in the color image and publish a TF frame for each one.

    ros2 run perception aruco_detector --ros-args --params-file config/bins.yaml

For every tag it sees, this node publishes  <color optical frame> -> ar_marker_<id>.
bin_localizer.py looks those frames up in base_link (TF chains them through the wrist camera
and the arm), applies the tag-to-bin offset and publishes the bin_<tool> frames.

Skip this node (launch_aruco:=false) if something else already publishes ar_marker_<id> frames.
Two nodes publishing the same frame name fight each other.

Tag axes follow the OpenCV convention: x along the tag's right edge as you look at it, y up the
tag, z out of the tag's face toward the viewer. marker_length_m must be the side of the BLACK
square (not the white border), measured on the printed tag: a wrong size puts every bin at the
wrong distance from the camera.

Why solvePnP and not cv2.aruco.estimatePoseSingleMarkers: that function was removed from newer
OpenCV versions, and solvePnP with the 4 corners gives the same pose on every version.
"""
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster


def make_detector(dictionary_name):
    """Return detect(gray) -> (corners, ids) that works with old and new OpenCV aruco APIs."""
    aruco = cv2.aruco
    if not hasattr(aruco, dictionary_name):
        raise ValueError(f'Unknown ArUco dictionary "{dictionary_name}" (ex: DICT_4X4_50)')
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
    if hasattr(aruco, 'ArucoDetector'):  # OpenCV >= 4.7
        detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())

        def detect(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids
    else:  # older OpenCV
        params = (aruco.DetectorParameters_create() if hasattr(aruco, 'DetectorParameters_create')
                  else aruco.DetectorParameters())

        def detect(gray):
            corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
            return corners, ids
    return detect


def marker_pose(corners_px, marker_length, K, D):
    """Pose of a square marker in the camera frame from its 4 image corners.

    ``corners_px`` is (4, 2) in OpenCV's order (top-left, top-right, bottom-right, bottom-left
    as seen in the image). Returns (rvec, tvec) or None if the solution is behind the camera.
    """
    h = marker_length / 2.0
    object_points = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
                             dtype=np.float64)
    image_points = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, D,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or tvec[2, 0] <= 0.0:
        return None
    return rvec, tvec


class ArucoDetector(Node):

    def __init__(self):
        super().__init__('aruco_detector')

        def param(name, default):
            return self.declare_parameter(name, default).value

        image_topic = param('image_topic', '/camera/camera/color/image_raw')
        info_topic = param('camera_info_topic', '/camera/camera/color/camera_info')
        dictionary = str(param('dictionary', 'DICT_4X4_50'))
        self.marker_length = float(param('marker_length_m', 0.08))
        self.prefix = str(param('frame_prefix', 'ar_marker_'))
        max_rate = float(param('max_rate_hz', 10.0))
        self.min_period = 1.0 / max_rate if max_rate > 0 else 0.0
        self.debug_scale = float(param('debug_image_scale', 0.5))

        self.detect = make_detector(dictionary)
        self.bridge = CvBridge()
        self.K = None
        self.D = np.zeros(5)
        self.last_time = 0.0
        self.last_ids = None

        self.broadcaster = TransformBroadcaster(self)
        self.debug_pub = self.create_publisher(Image, '/aruco_detections/image', 1)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(
            f'Looking for {dictionary} tags, {self.marker_length * 100:.1f} cm black square, '
            f'on {image_topic}; publishing {self.prefix}<id> frames')

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def on_image(self, msg):
        if self.K is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_time < self.min_period:
            return
        self.last_time = now

        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids = self.detect(gray)
        if ids is None or len(ids) == 0:
            self.log_ids([])
            return

        transforms, poses = [], []
        for tag_corners, tag_id in zip(corners, ids.flatten()):
            pose = marker_pose(tag_corners, self.marker_length, self.K, self.D)
            if pose is None:
                continue
            rvec, tvec = pose
            poses.append((rvec, tvec))
            tf = TransformStamped()
            tf.header.stamp = msg.header.stamp
            tf.header.frame_id = msg.header.frame_id
            tf.child_frame_id = f'{self.prefix}{int(tag_id)}'
            tf.transform.translation.x = float(tvec[0, 0])
            tf.transform.translation.y = float(tvec[1, 0])
            tf.transform.translation.z = float(tvec[2, 0])
            q = Rotation.from_rotvec(rvec.reshape(3)).as_quat()  # x, y, z, w
            (tf.transform.rotation.x, tf.transform.rotation.y,
             tf.transform.rotation.z, tf.transform.rotation.w) = (float(v) for v in q)
            transforms.append(tf)
        if transforms:
            self.broadcaster.sendTransform(transforms)
        self.log_ids(sorted(int(i) for i in ids.flatten()))

        if self.debug_pub.get_subscription_count() > 0:
            self.publish_debug(bgr, corners, ids, poses, msg.header)

    def log_ids(self, ids):
        """Log the visible tag ids only when they change."""
        if ids != self.last_ids:
            self.last_ids = ids
            self.get_logger().info(f'Visible tags: {ids if ids else "none"}')

    def publish_debug(self, bgr, corners, ids, poses, header):
        vis = bgr.copy()
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        if hasattr(cv2, 'drawFrameAxes'):
            for rvec, tvec in poses:
                cv2.drawFrameAxes(vis, self.K, self.D, rvec, tvec, self.marker_length * 0.5)
        if self.debug_scale != 1.0:
            vis = cv2.resize(vis, None, fx=self.debug_scale, fy=self.debug_scale,
                             interpolation=cv2.INTER_AREA)
        out = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        out.header = header
        self.debug_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
