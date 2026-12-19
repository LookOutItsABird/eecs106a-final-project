"""
Locate the tool bins from AR tags and publish a TF frame for every bin.

An AR tag detector publishes one TF frame per visible tag (ex: ar_marker_3).
For every bin listed in bins.yaml this node:
  1. looks up that tag's pose in base_frame,
  2. applies the tag-to-bin-center offset,
  3. averages the result over several frames (rejecting outliers) and caches it,
  4. publishes the cached pose as the TF frame bin_<tool> (ex: bin_wrench).

Cached poses keep being published after the tags leave the camera view, so the
tags only need to be visible from the observe pose.

Offsets are given in a "flat tag frame": origin at the tag, x along the tag's
x axis, z pointing up (base_frame z), y = z cross x. Setting flatten_to_yaw to
false uses the full tag rotation instead. Tag detectors disagree on which way
the tag's z axis points, so always check each bin frame in RViz.

Topics and services:
  /bin_status               std_msgs/String  JSON summary, published at 1 Hz
  ~/lock_bins (SetBool)     true: stop updating and never expire the cached
                            poses; false: forget all poses and re-observe
"""

from collections import deque
from dataclasses import dataclass
import json
import math

from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import TransformBroadcaster, TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener


def quat_to_matrix(q):
    """Convert a quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    q = np.asarray(q, dtype=float)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(rot):
    """Convert a 3x3 rotation matrix to a unit quaternion (x, y, z, w)."""
    m = np.asarray(rot, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def yaw_matrix(yaw):
    """Return the 3x3 rotation matrix for a rotation of yaw radians about z."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def compute_bin_pose(t_tag, q_tag, offset, flatten):
    """
    Turn a tag pose in base_frame into the pose of the bin center.

    Returns (position, quaternion), or None if the tag cannot give a usable
    yaw (its x axis points almost straight up or down).
    """
    rot = quat_to_matrix(q_tag)
    if flatten:
        if math.hypot(rot[0, 0], rot[1, 0]) < 0.3:
            return None
        rot = yaw_matrix(math.atan2(rot[1, 0], rot[0, 0]))
    position = np.asarray(t_tag, dtype=float) + rot @ np.asarray(offset, dtype=float)
    return position, matrix_to_quat(rot)


def average_quaternions(quats):
    """Average quaternions that are close together, ignoring the q / -q sign."""
    ref = np.asarray(quats[0], dtype=float)
    total = np.zeros(4)
    for q in quats:
        q = np.asarray(q, dtype=float)
        total += q if np.dot(q, ref) >= 0.0 else -q
    return total / np.linalg.norm(total)


def average_poses(poses):
    """Average a list of (position, quaternion) poses."""
    positions = np.array([p[0] for p in poses], dtype=float)
    return positions.mean(axis=0), average_quaternions([p[1] for p in poses])


def robust_average(poses, outlier_m):
    """Average poses after dropping those farther than outlier_m from the median."""
    positions = np.array([p[0] for p in poses], dtype=float)
    median = np.median(positions, axis=0)
    keep = [p for p in poses if np.linalg.norm(np.asarray(p[0]) - median) <= outlier_m]
    return average_poses(keep if keep else poses)


@dataclass
class BinState:
    """Tracks the samples and the averaged pose of one bin."""

    name: str
    tag_id: int
    offset: np.ndarray
    samples: deque
    pose: tuple = None
    last_stamp_ns: int = -1
    last_update: Time = None


class BinLocalizer(Node):
    """Publish a bin_<tool> TF frame for every bin whose AR tag has been seen."""

    def __init__(self):
        super().__init__(
            'bin_localizer',
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True)

        self.tag_prefix = str(self._param('tag_frame_prefix', 'ar_marker_'))
        self.bin_prefix = str(self._param('bin_frame_prefix', 'bin_'))
        self.base_frame = str(self._param('base_frame', 'base_link'))
        self.window = int(self._param('frames_to_average', 20))
        self.min_samples = min(int(self._param('min_samples', 5)), self.window)
        self.outlier_m = float(self._param('outlier_threshold_m', 0.03))
        self.max_sample_age = float(self._param('max_sample_age_s', 1.0))
        self.max_tag_age = float(self._param('max_tag_age_s', 600.0))
        self.flatten = bool(self._param('flatten_to_yaw', True))
        update_rate = float(self._param('update_rate_hz', 10.0))
        publish_rate = float(self._param('publish_rate_hz', 10.0))

        self.bins = self._load_bins()
        self.locked = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.status_pub = self.create_publisher(String, '/bin_status', 1)
        self.create_service(SetBool, '~/lock_bins', self._lock_cb)
        self.create_timer(1.0 / update_rate, self._collect)
        self.create_timer(1.0 / publish_rate, self._publish_tf)
        self.create_timer(1.0, self._publish_status)

        names = ', '.join('{} (tag {})'.format(b.name, b.tag_id) for b in self.bins.values())
        self.get_logger().info('Bin localizer watching: {}'.format(names or 'nothing'))

    def _param(self, name, default):
        """Return a parameter value, declaring it with a default if needed."""
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _load_bins(self):
        """Read the bins.<tool>.tag_id / offset_xyz parameters."""
        flat = self.get_parameters_by_prefix('bins')
        bins = {}
        for name in sorted({key.split('.')[0] for key in flat}):
            tag_param = flat.get(name + '.tag_id')
            offset_param = flat.get(name + '.offset_xyz')
            if tag_param is None:
                self.get_logger().error('Bin "{}" has no tag_id, skipping it'.format(name))
                continue
            offset = [0.0, 0.0, 0.0]
            if offset_param is not None:
                offset = [float(v) for v in offset_param.value]
            if len(offset) != 3:
                self.get_logger().error(
                    'Bin "{}" offset_xyz needs 3 numbers, skipping it'.format(name))
                continue
            bins[name] = BinState(
                name=name, tag_id=int(tag_param.value), offset=np.array(offset),
                samples=deque(maxlen=self.window))
        if not bins:
            self.get_logger().error('No bins configured: check bins.yaml is loaded')
        return bins

    def _age(self, state, now):
        """Return seconds since the bin pose was last refreshed."""
        return (now - state.last_update).nanoseconds * 1e-9

    def _collect(self):
        """Read the newest tag poses from TF and update the averaged bin poses."""
        if self.locked:
            return
        now = self.get_clock().now()
        for state in self.bins.values():
            frame = '{}{}'.format(self.tag_prefix, state.tag_id)
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, frame, Time())
            except TransformException:
                continue

            # TF returns the newest pose even if the detector stopped publishing,
            # so only use each stamp once and ignore stale ones.
            stamp = Time.from_msg(tf.header.stamp)
            if stamp.nanoseconds == state.last_stamp_ns:
                continue
            state.last_stamp_ns = stamp.nanoseconds
            if (now - stamp).nanoseconds * 1e-9 > self.max_sample_age:
                continue

            tr, rot = tf.transform.translation, tf.transform.rotation
            sample = compute_bin_pose(
                [tr.x, tr.y, tr.z], [rot.x, rot.y, rot.z, rot.w],
                state.offset, self.flatten)
            if sample is None:
                self.get_logger().warn(
                    'Tag {} for bin "{}" is edge-on to the table, ignoring it'.format(
                        state.tag_id, state.name), throttle_duration_sec=5.0)
                continue

            state.samples.append(sample)
            if len(state.samples) >= self.min_samples:
                first = state.pose is None
                state.pose = robust_average(list(state.samples), self.outlier_m)
                state.last_update = now
                if first:
                    self.get_logger().info(
                        'Located bin "{}" at x={:.3f} y={:.3f} z={:.3f}'.format(
                            state.name, *state.pose[0]))

    def _publish_tf(self):
        """Broadcast the cached bin poses as TF frames."""
        now = self.get_clock().now()
        stamp = now.to_msg()
        transforms = []
        for state in self.bins.values():
            if state.pose is None:
                continue
            if (not self.locked and self.max_tag_age > 0.0
                    and self._age(state, now) > self.max_tag_age):
                self.get_logger().warn(
                    'Bin "{}" tag not seen for {:.0f} s, dropping its pose'.format(
                        state.name, self.max_tag_age))
                state.pose = None
                state.samples.clear()
                continue
            position, quat = state.pose
            msg = TransformStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = self.base_frame
            msg.child_frame_id = self.bin_prefix + state.name
            msg.transform.translation.x = float(position[0])
            msg.transform.translation.y = float(position[1])
            msg.transform.translation.z = float(position[2])
            msg.transform.rotation.x = float(quat[0])
            msg.transform.rotation.y = float(quat[1])
            msg.transform.rotation.z = float(quat[2])
            msg.transform.rotation.w = float(quat[3])
            transforms.append(msg)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

    def _publish_status(self):
        """Publish which bins are located (the rest use the place_* fallback)."""
        now = self.get_clock().now()
        status = {'locked': self.locked, 'bins': {}}
        for state in self.bins.values():
            entry = {'tag_id': state.tag_id, 'located': state.pose is not None,
                     'samples': len(state.samples)}
            if state.pose is not None:
                entry['xyz'] = [round(float(v), 4) for v in state.pose[0]]
                entry['age_s'] = round(self._age(state, now), 1)
            status['bins'][state.name] = entry
        self.status_pub.publish(String(data=json.dumps(status)))

    def _lock_cb(self, request, response):
        """Lock the cached poses (true) or forget them and re-observe (false)."""
        if request.data:
            self.locked = True
            response.message = 'Bin poses locked'
        else:
            self.locked = False
            for state in self.bins.values():
                state.pose = None
                state.samples.clear()
                state.last_stamp_ns = -1
            response.message = 'Bin poses cleared, observing again'
        response.success = True
        self.get_logger().info(response.message)
        return response


def main(args=None):
    """Run the bin localizer node."""
    rclpy.init(args=args)
    node = BinLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()