"""Save RealSense color frames for building the training dataset.

    ros2 run perception capture_images --ros-args -p output_dir:=$HOME/tool_images

A window shows the camera. Press SPACE to save a frame, q to quit.
Set -p interval_sec:=1.0 to also save one frame every second automatically.

Take pictures from the robot's real viewpoint, with the tools in many positions, rotations,
touching each other, partly covered, and under different lighting. A few hundred images is a
good start. Label them (Roboflow, CVAT or Label Studio) with the classes wrench, hex_key, bolt
and export in YOLO format into training/dataset/.
"""
import os
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

WINDOW = 'capture_images (SPACE = save, q = quit)'


class CaptureImages(Node):

    def __init__(self):
        super().__init__('capture_images')
        topic = self.declare_parameter('image_topic', '/camera/camera/color/image_raw').value
        self.output_dir = os.path.expanduser(
            self.declare_parameter('output_dir', 'tool_images').value)
        self.interval = float(self.declare_parameter('interval_sec', 0.0).value)
        os.makedirs(self.output_dir, exist_ok=True)
        self.bridge = CvBridge()
        self.image = None
        self.last_auto_save = 0.0
        self.count = 0
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Saving images from {topic} to {self.output_dir}')

    def on_image(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def save(self):
        if self.image is None:
            return
        path = os.path.join(self.output_dir, f'tools_{time.strftime("%Y%m%d_%H%M%S")}_'
                                             f'{self.count:04d}.jpg')
        cv2.imwrite(path, self.image)
        self.count += 1
        self.get_logger().info(f'Saved {path}')


def main(args=None):
    rclpy.init(args=args)
    node = CaptureImages()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if node.image is not None:
                preview = cv2.resize(node.image, None, fx=0.5, fy=0.5)
                cv2.putText(preview, f'saved: {node.count}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imshow(WINDOW, preview)
            now = time.time()
            if node.interval > 0 and now - node.last_auto_save >= node.interval:
                node.last_auto_save = now
                node.save()
            key = cv2.waitKey(10) & 0xFF
            if key == ord(' '):
                node.save()
            elif key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
