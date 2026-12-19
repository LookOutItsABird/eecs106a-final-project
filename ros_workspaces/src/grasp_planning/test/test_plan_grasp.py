"""Offline checks for the grasp math (python -m pytest test/test_plan_grasp.py)."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grasp_planning.plan_grasp import (
    average_tool_poses, GraspConfig, plan_grasp, top_down_quaternion)

WRENCH = {'label': 'wrench', 'x': 0.5, 'y': 0.1, 'z': -0.096, 'yaw': math.radians(30),
          'length': 0.15, 'width': 0.035, 'height': 0.008, 'table_z': -0.1,
          'elongation': 4.3}


@pytest.mark.parametrize('yaw', np.linspace(-3, 3, 7))
def test_quaternion_points_down_with_yaw(yaw):
    R = Rotation.from_quat(top_down_quaternion(yaw)).as_matrix()
    assert np.allclose(R[:, 2], [0, 0, -1])              # wrist z (tool axis) points down
    assert np.allclose(R[:, 1], [-np.sin(yaw), np.cos(yaw), 0])  # wrist y rotated by yaw


def test_wrench_grasp_on_handle():
    cfg = GraspConfig()
    plan = plan_grasp(WRENCH, cfg)
    # 20% of the length toward the handle, i.e. opposite the tool's x axis
    assert plan.x == pytest.approx(0.5 - 0.03 * math.cos(math.radians(30)))
    assert plan.y == pytest.approx(0.1 - 0.03 * math.sin(math.radians(30)))
    assert plan.fingertip_z == pytest.approx(-0.1 + 0.004)  # halfway up 8 mm
    assert plan.grasp_wrist_z == pytest.approx(plan.fingertip_z + cfg.gripper_length)
    assert plan.pre_grasp_wrist_z > plan.grasp_wrist_z
    assert abs(plan.gripper_yaws[0] - plan.gripper_yaws[1]) == pytest.approx(math.pi)


def test_thin_tool_never_below_min_clearance():
    plan = plan_grasp(dict(WRENCH, label='hex_key', height=0.002), GraspConfig())
    assert plan.fingertip_above_table == pytest.approx(0.004)


def test_round_tool_grabbed_in_middle():
    plan = plan_grasp(dict(WRENCH, label='bolt', elongation=1.1), GraspConfig())
    assert (plan.x, plan.y) == (0.5, 0.1)
    assert plan.warnings


def test_average_ignores_one_flipped_detection():
    a = dict(WRENCH, yaw=0.10)
    b = dict(WRENCH, yaw=0.14)
    flipped = dict(WRENCH, yaw=0.12 - math.pi)
    avg = average_tool_poses([a, flipped, b])
    assert avg['yaw'] == pytest.approx(0.12, abs=0.01)
