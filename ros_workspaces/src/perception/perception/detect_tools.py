"""Detect wrenches, hex keys and bolts with the RealSense and publish their 3D poses.

    ros2 launch perception perception.launch.py
    (or: ros2 run perception detect_tools --ros-args --params-file config/perception.yaml)

Pipeline, run ``process_rate`` times a second on the newest color + aligned depth pair:
  1. YOLO finds a box + class for each tool in the color image.
     Uses ``detector_weights`` (a model trained with training/train.py) if set,
     otherwise zero-shot YOLO-World with text prompts, so it works before you've trained.
  2. SAM turns each box into an exact pixel mask                  (sam_segmenter.py)
  3. Mask + depth -> table height, tool height, XY footprint       (process_pointcloud.py)
  4. PCA on the footprint -> position, yaw, length/width/height   (estimate_pose.py)
  5. Publish (all in ``target_frame``, default base_link):
       /tool_pose/wrench, /tool_pose/hex_key, /tool_pose/bolt   PoseStamped (best of each)
       /tool_poses               PoseArray, every detection
       /tool_detections          std_msgs/String, JSON with label, confidence, pose, size
       TF frames wrench / hex_key / bolt (wrench_1, ... if max_per_class > 1)
       /tool_detections/image    annotated camera image   (visualize_detections.py)
       /tool_detections/markers  RViz MarkerArray
"""
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray

from perception import estimate_pose, process_pointcloud as pcp
from perception.sam_segmenter import SamSegmenter, box_masks
from perception.visualize_detections import draw_detections, make_marker_array

CLASS_NAMES = ('wrench', 'hex_key', 'bolt')

# Class names from datasets / prompts -> our three labels.
# Add to this if your dataset calls them something else.
LABEL_ALIASES = {
    'wrench': 'wrench',
    'spanner': 'wrench',
    'open end wrench': 'wrench',
    'combination wrench': 'wrench',
    'hex key': 'hex_key',
    'hexkey': 'hex_key',
    'hex': 'hex_key',
    'allen key': 'hex_key',
    'allen wrench': 'hex_key',
    'hex wrench': 'hex_key',
    'l key': 'hex_key',
    'bolt': 'bolt',
    'hex bolt': 'bolt',
    'screw': 'bolt',
}

# label:prompt pairs for zero-shot YOLO-World. Several prompts can map to one label.
DEFAULT_WORLD_PROMPTS = [
    'wrench:wrench',
    'wrench:spanner',
    'hex_key:allen key',
    'hex_key:hex key',
    'bolt:bolt',
    'bolt:screw',
]


def normalize_label(name):
    key = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
    return LABEL_ALIASES.get(key)


@dataclass
class Detection:
    label: str
    confidence: float
    box: np.ndarray                      # (4,) x1, y1, x2, y2 in pixels
    mask: Optional[np.ndarray] = None    # (H, W) bool
    pose: Optional[estimate_pose.ToolPose] = None


class ToolDetector:
    """YOLO (custom-trained) or YOLO-World (zero-shot) box detector for the three tools."""

    def __init__(self, weights='', world_model='yolov8s-worldv2.pt', world_prompts=None,
                 conf=0.25, iou=0.5, imgsz=960, device=None):
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device or None

        if weights:
            from ultralytics import YOLO
            self.model = YOLO(weights)
            self.zero_shot = False
            self.index_to_label = {
                int(i): normalize_label(n) for i, n in self.model.names.items()}
            unknown = [n for i, n in self.model.names.items() if self.index_to_label[i] is None]
            self.unknown_classes = unknown
        else:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(world_model)
            self.zero_shot = True
            pairs = [p.split(':', 1) for p in (world_prompts or DEFAULT_WORLD_PROMPTS)]
            self.model.set_classes([prompt.strip() for _, prompt in pairs])
            self.index_to_label = {i: label.strip() for i, (label, _) in enumerate(pairs)}
            self.unknown_classes = []

    def detect(self, image_bgr):
        """Return Detections, highest confidence first (with masks if the model makes them)."""
        import cv2

        result = self.model.predict(
            image_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device,
            agnostic_nms=True,  # one object -> one label, even if it looks like two classes
            verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        polygons = result.masks.xy if result.masks is not None else None
        h, w = image_bgr.shape[:2]

        detections = []
        for i in range(len(xyxy)):
            label = self.index_to_label.get(int(classes[i]))
            if label not in CLASS_NAMES:
                continue
            mask = None
            if polygons is not None and len(polygons[i]) >= 3:
                # segmentation model: rasterize its polygon at full image resolution
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [polygons[i].astype(np.int32)], 1)
                mask = mask > 0
            detections.append(Detection(label, float(confs[i]), xyxy[i], mask))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


class DetectToolsNode(Node):

    def __init__(self):
        super().__init__('detect_tools')

        def param(name, default):
            return self.declare_parameter(name, default).value

        # topics and frames
        color_topic = param('color_topic', '/camera/camera/color/image_raw')
        depth_topic = param('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        info_topic = param('camera_info_topic', '/camera/camera/color/camera_info')
        self.target_frame = param('target_frame', 'base_link')
        # leave empty to use the frame in camera_info (camera_color_optical_frame)
        self.camera_frame = param('camera_frame', '')

        # detector
        weights = param('detector_weights', '')
        world_model = param('world_model', 'yolov8s-worldv2.pt')
        world_prompts = list(param('world_prompts', DEFAULT_WORLD_PROMPTS))
        conf = float(param('conf_threshold', 0.25))
        iou = float(param('iou_threshold', 0.5))
        imgsz = int(param('imgsz', 960))
        device = param('device', '')
        self.max_per_class = int(param('max_per_class', 1))

        # segmentation
        use_sam = bool(param('use_sam', True))
        sam_weights = param('sam_weights', 'sam2.1_b.pt')

        # geometry
        self.depth_scale = float(param('depth_scale', 0.001))
        self.min_depth = float(param('min_depth', 0.1))
        self.max_depth = float(param('max_depth', 1.5))
        self.min_mask_pixels = int(param('min_mask_pixels', 100))
        self.mask_erode_px = int(param('mask_erode_px', 3))
        self.table_ring_inner_px = int(param('table_ring_inner_px', 6))
        self.table_ring_outer_px = int(param('table_ring_outer_px', 30))
        self.max_tool_height = float(param('max_tool_height', 0.06))
        # optional workspace box in target_frame; detections outside are dropped
        self.workspace = [float(v) for v in param(
            'workspace_xyz_min_max', [-2.0, 2.0, -2.0, 2.0, -1.0, 1.0])]

        # output
        process_rate = float(param('process_rate', 2.0))
        self.publish_tf = bool(param('publish_tf', True))
        self.publish_debug_image = bool(param('publish_debug_image', True))
        self.debug_image_scale = float(param('debug_image_scale', 0.5))

        self.get_logger().info('Loading detector...')
        self.detector = ToolDetector(weights, world_model, world_prompts, conf, iou, imgsz,
                                     device)
        if self.detector.zero_shot:
            self.get_logger().warn(
                'No detector_weights set: using zero-shot YOLO-World. Train a model with '
                'training/train.py for better accuracy.')
        else:
            self.get_logger().info(f'Using trained weights {weights}')
        if self.detector.unknown_classes:
            self.get_logger().warn(
                f'Ignoring model classes {self.detector.unknown_classes}; add them to '
                'LABEL_ALIASES in detect_tools.py if they are one of our tools.')

        self.segmenter = None
        if use_sam:
            self.get_logger().info(f'Loading SAM ({sam_weights})...')
            self.segmenter = SamSegmenter(sam_weights, device)

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.K = None
        self.info_frame = None
        self.latest = None  # newest (color, depth) pair, processed by the timer
        self.create_subscription(CameraInfo, info_topic, self.on_camera_info,
                                 qos_profile_sensor_data)
        self.color_sub = Subscriber(self, Image, color_topic, qos_profile=qos_profile_sensor_data)
        self.depth_sub = Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([self.color_sub, self.depth_sub], 5, 0.05)
        self.sync.registerCallback(self.on_images)

        self.json_pub = self.create_publisher(String, '/tool_detections', 1)
        self.pose_array_pub = self.create_publisher(PoseArray, '/tool_poses', 1)
        self.pose_pubs = {
            label: self.create_publisher(PoseStamped, f'/tool_pose/{label}', 1)
            for label in CLASS_NAMES
        }
        self.image_pub = self.create_publisher(Image, '/tool_detections/image', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/tool_detections/markers', 1)

        self.create_timer(1.0 / process_rate, self.process)
        self.get_logger().info(
            f'Waiting for {color_topic} + {depth_topic} (needs align_depth.enable:=true)')

    # ------------------------------------------------------------------ callbacks

    def on_camera_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.info_frame = msg.header.frame_id

    def on_images(self, color_msg, depth_msg):
        self.latest = (color_msg, depth_msg)

    def process(self):
        if self.latest is None or self.K is None:
            self.get_logger().info('Waiting for color, aligned depth and camera_info...',
                                   throttle_duration_sec=5.0)
            return
        color_msg, depth_msg = self.latest
        self.latest = None

        color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
        depth = pcp.depth_to_meters(
            self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough'),
            self.depth_scale)
        if depth.shape[:2] != color.shape[:2]:
            self.get_logger().error(
                f'Depth {depth.shape[:2]} and color {color.shape[:2]} sizes differ: launch the '
                'RealSense with align_depth.enable:=true', throttle_duration_sec=5.0)
            return

        T_base_cam = self.lookup_camera_transform(color_msg.header.stamp)
        if T_base_cam is None:
            return

        detections = self.detector.detect(color)
        self.segment(color, detections)
        self.localize_all(detections, depth, T_base_cam)
        located = self.select(detections)

        self.publish(located, color_msg.header.stamp)
        if self.publish_debug_image:
            self.publish_image(color, detections, T_base_cam, color_msg.header)

        if located:
            summary = ', '.join(
                f'{d.label} ({d.pose.x:.3f}, {d.pose.y:.3f}, {d.pose.z:.3f}) '
                f'yaw {np.degrees(d.pose.yaw):.0f}deg' for d in located)
            self.get_logger().info(summary, throttle_duration_sec=2.0)

    # ------------------------------------------------------------------ pipeline steps

    def lookup_camera_transform(self, stamp):
        frame = self.camera_frame or self.info_frame
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, frame, Time.from_msg(stamp), timeout=Duration(seconds=0.1))
        except TransformException:
            try:  # the arm is still while we look, so the newest transform is fine too
                tf = self.tf_buffer.lookup_transform(self.target_frame, frame, Time())
            except TransformException as ex:
                self.get_logger().warn(
                    f'No TF from {frame} to {self.target_frame}: {ex}. Is the camera static TF '
                    'running? You can also set the camera_frame parameter.',
                    throttle_duration_sec=5.0)
                return None
        t, q = tf.transform.translation, tf.transform.rotation
        return pcp.transform_to_matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])

    def segment(self, color, detections):
        need = [d for d in detections if d.mask is None]
        if not need:
            return
        boxes = np.stack([d.box for d in need])
        if self.segmenter is not None:
            masks = self.segmenter.segment(color, boxes)
        else:
            self.get_logger().warn(
                'SAM disabled and the detector has no masks: using boxes, poses will be rough',
                throttle_duration_sec=30.0)
            masks = box_masks(color.shape[:2], boxes)
        for det, mask in zip(need, masks):
            det.mask = mask
        for det in detections:
            det.mask = pcp.clean_mask(det.mask, det.box)

    def localize_all(self, detections, depth, T_base_cam):
        if not detections:
            return
        all_masks = np.any(np.stack([d.mask for d in detections]), axis=0)
        for det in detections:
            det.pose = self.localize(det, depth, T_base_cam, all_masks)

    def localize(self, det, depth, T_base_cam, all_masks):
        if det.mask.sum() < self.min_mask_pixels:
            return None

        # 1) table height from the ring around this tool (ignoring other tools)
        table_z = pcp.estimate_table_height(
            depth, self.K, det.mask, T_base_cam,
            self.table_ring_inner_px, self.table_ring_outer_px,
            self.min_depth, self.max_depth, exclude_mask=all_masks)

        # 2) depth points on the tool itself (eroded so edge pixels don't mix in the table)
        tool_pts = pcp.transform_points(
            pcp.backproject(pcp.erode_mask(det.mask, self.mask_erode_px), depth, self.K,
                            self.min_depth, self.max_depth),
            T_base_cam)
        if table_z is None:
            if len(tool_pts) < 20:
                return None
            # no table visible around the tool: guess it from the lowest tool points
            table_z = float(np.percentile(tool_pts[:, 2], 5))

        height, measured = estimate_pose.measure_height(
            tool_pts[:, 2] if len(tool_pts) else None, table_z, det.label,
            max_height=self.max_tool_height)

        # 3) footprint: cast every mask pixel's ray onto the plane at the tool's top surface
        footprint = pcp.pixels_to_plane(det.mask, self.K, T_base_cam, table_z + height)

        # 4) PCA pose
        pose = estimate_pose.estimate_planar_pose(
            footprint[:, :2], table_z, height, det.label, det.confidence)
        if pose is None:
            return None
        pose.height_measured = measured

        x0, x1, y0, y1, z0, z1 = self.workspace
        if not (x0 <= pose.x <= x1 and y0 <= pose.y <= y1 and z0 <= pose.z <= z1):
            return None
        return pose

    def select(self, detections):
        """Keep the best ``max_per_class`` located detections of each class."""
        kept, counts = [], {}
        for det in detections:  # already sorted by confidence
            if det.pose is None:
                continue
            if counts.get(det.label, 0) >= self.max_per_class:
                continue
            counts[det.label] = counts.get(det.label, 0) + 1
            kept.append(det)
        return kept

    # ------------------------------------------------------------------ publishing

    def publish(self, detections, image_stamp):
        stamp = self.get_clock().now().to_msg()
        pose_array = PoseArray()
        pose_array.header.frame_id = self.target_frame
        pose_array.header.stamp = stamp
        counts = {}
        tools_json = []

        for det in detections:
            p = det.pose
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = p.x, p.y, p.z
            qx, qy, qz, qw = p.quaternion_xyzw
            pose.orientation.x, pose.orientation.y = qx, qy
            pose.orientation.z, pose.orientation.w = qz, qw
            pose_array.poses.append(pose)

            index = counts.get(det.label, 0)
            counts[det.label] = index + 1
            frame_name = det.label if index == 0 else f'{det.label}_{index}'

            if index == 0:
                ps = PoseStamped()
                ps.header = pose_array.header
                ps.pose = pose
                self.pose_pubs[det.label].publish(ps)

            if self.publish_tf:
                tf = TransformStamped()
                tf.header = pose_array.header
                tf.child_frame_id = frame_name
                tf.transform.translation.x = p.x
                tf.transform.translation.y = p.y
                tf.transform.translation.z = p.z
                tf.transform.rotation = pose.orientation
                self.tf_broadcaster.sendTransform(tf)

            entry = p.to_dict()
            entry['frame'] = frame_name
            tools_json.append(entry)

        self.pose_array_pub.publish(pose_array)
        self.json_pub.publish(String(data=json.dumps({
            'frame_id': self.target_frame,
            'image_stamp': image_stamp.sec + image_stamp.nanosec * 1e-9,
            'tools': tools_json,
        })))
        self.marker_pub.publish(make_marker_array(detections, self.target_frame, stamp))

    def publish_image(self, color, detections, T_base_cam, header):
        import cv2

        vis = draw_detections(color, detections, self.K, T_base_cam)
        if self.debug_image_scale != 1.0:
            vis = cv2.resize(vis, None, fx=self.debug_image_scale, fy=self.debug_image_scale,
                             interpolation=cv2.INTER_AREA)
        msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        msg.header = header
        self.image_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectToolsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
