"""Visualize planned grasps for the detected tools in RViz (/grasp_poses, /grasp_markers).

    ros2 launch grasp_planning grasp_planning.launch.py

Needs perception running. pick_and_place plans its own grasps with the same code and config,
so this is only for checking grasps before letting the robot move.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        get_package_share_directory('grasp_planning'), 'config', 'grasp_planning.yaml')
    return LaunchDescription([
        Node(
            package='grasp_planning',
            executable='plan_grasp',
            name='plan_grasp',
            output='screen',
            parameters=[params],
        ),
    ])
