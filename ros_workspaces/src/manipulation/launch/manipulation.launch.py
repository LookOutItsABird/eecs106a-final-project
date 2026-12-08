"""Bring up the whole tool pick-and-place system (start the UR driver and gripper first).

    ros2 launch manipulation manipulation.launch.py dry_run:=true    # plan only, first time!
    ros2 launch manipulation manipulation.launch.py detector_weights:=/abs/path/tools_best.pt
    ros2 topic pub --once /pick_request std_msgs/String "{data: all}"

Starts: RealSense + camera TF + detect_tools (perception.launch.py), MoveIt (ur_moveit_config),
planning-scene obstacles, plan_grasp (RViz grasp markers) and pick_and_place.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    manip_share = get_package_share_directory('manipulation')
    grasp_params = os.path.join(
        get_package_share_directory('grasp_planning'), 'config', 'grasp_planning.yaml')
    manip_params = os.path.join(manip_share, 'config', 'manipulation.yaml')

    dry_run = LaunchConfiguration('dry_run')

    perception = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('perception'), 'launch', 'perception.launch.py')),
        launch_arguments={
            'detector_weights': LaunchConfiguration('detector_weights'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('launch_perception')),
    )

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_moveit_config'), 'launch', 'ur_moveit.launch.py')),
        launch_arguments={
            'ur_type': LaunchConfiguration('ur_type'),
            'launch_rviz': LaunchConfiguration('launch_rviz'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('launch_moveit')),
    )

    planning_scene = Node(
        package='manipulation',
        executable='planning_scene',
        name='planning_scene_obstacles',
        output='screen',
        parameters=[{'obstacles_config': os.path.join(manip_share, 'config', 'obstacles.yaml')}],
    )

    plan_grasp = Node(
        package='grasp_planning',
        executable='plan_grasp',
        name='plan_grasp',
        output='screen',
        parameters=[grasp_params],
    )

    pick_and_place = Node(
        package='manipulation',
        executable='pick_and_place',
        name='pick_and_place',
        output='screen',
        parameters=[grasp_params, manip_params, {'dry_run': dry_run}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('detector_weights', default_value=''),
        DeclareLaunchArgument('ur_type', default_value='ur7e'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('launch_moveit', default_value='true'),
        DeclareLaunchArgument('launch_perception', default_value='true'),
        perception,
        moveit,
        planning_scene,
        plan_grasp,
        pick_and_place,
    ])
