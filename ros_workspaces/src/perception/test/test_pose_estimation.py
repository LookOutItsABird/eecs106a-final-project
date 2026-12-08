"""Check the mask + depth -> pose math on a synthetic scene with a known answer.

Renders a wrench-like shape (handle + wider round head) lying on a table under a tilted camera,
with depth noise and missing pixels, then checks position, yaw, height and table height.

    cd ros_workspaces/src/perception && python -m pytest test/test_pose_estimation.py
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception import estimate_pose as ep
from perception import process_pointcloud as pcp

W, H = 1280, 720
K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
TABLE_Z = -0.10
TOOL_HEIGHT = 0.008


def _camera(tilt_deg, target, distance=0.42):
    # optical frame looks along base -z, then tilts about base x
    R = Rotation.from_euler('x', tilt_deg, degrees=True).as_matrix() @ np.diag([1.0, -1, -1])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(target) - distance * R[:, 2]
    return T


def _wrench(px, py, cx, cy, yaw):
    c, s = np.cos(-yaw), np.sin(-yaw)
    lx = c * (px - cx) - s * (py - cy)
    ly = s * (px - cx) + c * (py - cy)
    handle = (np.abs(ly) < 0.0075) & (lx > -0.07) & (lx < 0.05)
    head = (lx - 0.06) ** 2 + ly ** 2 < 0.02 ** 2
    return handle | head


def _render(T, cx, cy, yaw, seed=0):
    rng = np.random.default_rng(seed)
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
    rays = rays @ T[:3, :3].T
    origin = T[:3, 3]
    depth = (TABLE_Z - origin[2]) / rays[..., 2]
    s_top = (TABLE_Z + TOOL_HEIGHT - origin[2]) / rays[..., 2]
    top = origin + s_top[..., None] * rays
    mask = _wrench(top[..., 0], top[..., 1], cx, cy, yaw)
    depth[mask] = s_top[mask]
    depth = depth + rng.normal(0, 0.002, depth.shape)
    depth[rng.random(depth.shape) < 0.15] = 0
    return np.clip(depth * 1000, 0, 65535).astype(np.uint16), mask


@pytest.mark.parametrize('tilt_deg', [0, 25])
@pytest.mark.parametrize('yaw_deg', [40, -135])
def test_wrench_pose(tilt_deg, yaw_deg):
    cx, cy, yaw = 0.55, 0.03, np.radians(yaw_deg)
    T = _camera(tilt_deg, [cx, cy, TABLE_Z])
    depth_raw, mask = _render(T, cx, cy, yaw)
    depth = pcp.depth_to_meters(depth_raw)

    table_z = pcp.estimate_table_height(depth, K, mask, T)
    tool_pts = pcp.transform_points(
        pcp.backproject(pcp.erode_mask(mask, 3), depth, K), T)
    height, measured = ep.measure_height(tool_pts[:, 2], table_z, 'wrench')
    footprint = pcp.pixels_to_plane(mask, K, T, table_z + height)
    pose = ep.estimate_planar_pose(footprint[:, :2], table_z, height, 'wrench')

    gx, gy = np.meshgrid(np.linspace(cx - 0.1, cx + 0.1, 801),
                         np.linspace(cy - 0.1, cy + 0.1, 801))
    inside = _wrench(gx, gy, cx, cy, yaw)
    true_centroid = gx[inside].mean(), gy[inside].mean()

    assert table_z == pytest.approx(TABLE_Z, abs=0.002)
    assert measured
    assert height == pytest.approx(TOOL_HEIGHT, abs=0.002)
    assert np.hypot(pose.x - true_centroid[0], pose.y - true_centroid[1]) < 0.006
    # x axis should point toward the head (the wider end), not just be parallel to the handle
    yaw_err = (pose.yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    assert abs(np.degrees(yaw_err)) < 3
    assert pose.length == pytest.approx(0.15, abs=0.01)


def test_yaw_quaternion():
    qx, qy, qz, qw = ep.yaw_to_quaternion(np.pi / 2)
    assert (qx, qy) == (0.0, 0.0)
    assert qz == pytest.approx(np.sqrt(0.5))
    assert qw == pytest.approx(np.sqrt(0.5))


def test_height_falls_back_to_nominal_without_depth():
    height, measured = ep.measure_height(np.array([]), -0.1, 'bolt')
    assert not measured
    assert height == ep.NOMINAL_HEIGHTS['bolt']
