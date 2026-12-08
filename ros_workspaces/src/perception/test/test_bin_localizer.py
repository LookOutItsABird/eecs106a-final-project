"""Unit tests for the pose math in bin_localizer.py (no ROS graph needed)."""

import math

import numpy as np
from perception.bin_localizer import (
    average_poses, compute_bin_pose, matrix_to_quat, quat_to_matrix, robust_average)


def rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

# added comment
def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_quaternion_round_trip():
    for rot in (np.eye(3), rot_z(0.7) @ rot_x(-0.4) @ rot_y(1.2), rot_x(math.pi),
                rot_y(math.pi), rot_z(math.pi), rot_x(2.0) @ rot_y(-2.5)):
        np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(rot)), rot, atol=1e-9)


def test_offset_follows_tag_yaw():
    # Tag rotated 90 deg about z: the tag's x axis points along base +y.
    t_tag = [1.0, 2.0, 0.5]
    q_tag = matrix_to_quat(rot_z(math.pi / 2))
    position, quat = compute_bin_pose(t_tag, q_tag, [0.1, 0.0, 0.0], True)
    np.testing.assert_allclose(position, [1.0, 2.1, 0.5], atol=1e-9)
    np.testing.assert_allclose(quat_to_matrix(quat), rot_z(math.pi / 2), atol=1e-9)


def test_flattened_frame_ignores_flipped_tag():
    # Some detectors point the tag's z axis into the table (tag rotated 180 deg
    # about its x axis). The bin frame must still have z up and the same yaw.
    rot_tag = rot_z(0.5) @ rot_x(math.pi)
    position, quat = compute_bin_pose(
        [0.0, 0.0, 0.0], matrix_to_quat(rot_tag), [0.0, 0.0, 0.0], True)
    np.testing.assert_allclose(quat_to_matrix(quat), rot_z(0.5), atol=1e-9)
    np.testing.assert_allclose(position, [0.0, 0.0, 0.0], atol=1e-9)


def test_unflattened_uses_full_tag_rotation():
    q_tag = matrix_to_quat(rot_x(math.pi))
    position, _ = compute_bin_pose([0.0, 0.0, 0.5], q_tag, [0.0, 0.0, 0.1], False)
    np.testing.assert_allclose(position, [0.0, 0.0, 0.4], atol=1e-9)


def test_edge_on_tag_is_rejected():
    q_tag = matrix_to_quat(rot_y(math.pi / 2))
    assert compute_bin_pose([0.0, 0.0, 0.0], q_tag, [0.0, 0.0, 0.0], True) is None


def test_average_handles_quaternion_sign():
    q = matrix_to_quat(rot_z(0.3))
    position, quat = average_poses([([0.0, 0.0, 0.0], q), ([0.2, 0.0, 0.0], -q)])
    np.testing.assert_allclose(position, [0.1, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(quat_to_matrix(quat), rot_z(0.3), atol=1e-9)


def test_robust_average_drops_outlier():
    q = matrix_to_quat(np.eye(3))
    poses = [([0.0, 0.0, 0.0], q)] * 5 + [([1.0, 0.0, 0.0], q)]
    position, _ = robust_average(poses, 0.03)
    np.testing.assert_allclose(position, [0.0, 0.0, 0.0], atol=1e-9)