"""Start the RealSense (depth aligned to color), the camera TF, the tool detector and the bins.

    ros2 launch perception perception.launch.py
    ros2 launch perception perception.launch.py launch_camera:=false   # camera already running
    ros2 launch perception perception.launch.py detector_weights:=/path/to/tools_best.pt

camera_tf publishes wrist_3_link -> camera_link (see camera_tf.py); turn it off with
launch_camera_tf:=false if something else already publishes the camera's position.

The bins are found from ArUco tags (config/bins.yaml):
  aruco_detector  tags in the color image  -> TF frames ar_marker_<id>
  bin_localizer   ar_marker_<id> + offsets -> TF frames bin_<tool>
launch_aruco:=false skips aruco_detector (use it if another node already publishes ar_marker_<id>),
launch_bins:=false skips bin_localizer.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def detector_node(context):
    overrides = {}
    weights = LaunchConfiguration('detector_weights').perform(context)
    if weights:  # only override the yaml when given on the command line
        overrides['detector_weights'] = os.path.abspath(os.path.expanduser(weights))
    return [Node(
        package='perception',
        executable='detect_tools',
        name='detect_tools',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), overrides],
    )]


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('perception'), 'config', 'perception.yaml')

    default_bins = os.path.join(
        get_package_share_directory('perception'), 'config', 'bins.yaml')

    launch_camera = LaunchConfiguration('launch_camera')

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'pointcloud.enable': 'true',
            'align_depth.enable': 'true',
            'rgb_camera.color_profile': '1280x720x30',
        }.items(),
        condition=IfCondition(launch_camera),
    )

    return LaunchDescription([
        DeclareLaunchArgument('launch_camera', default_value='true'),
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument(
            'detector_weights', default_value='',
            description='Trained YOLO weights; empty = use the yaml value'),
        DeclareLaunchArgument('launch_camera_tf', default_value='true'),
        DeclareLaunchArgument('launch_aruco', default_value='true'),
        DeclareLaunchArgument('launch_bins', default_value='true'),
        DeclareLaunchArgument('bins_file', default_value=default_bins),
        realsense,
        Node(
            package='perception',
            executable='camera_tf',
            name='camera_tf',
            output='screen',
            condition=IfCondition(LaunchConfiguration('launch_camera_tf')),
        ),
        OpaqueFunction(function=detector_node),
        Node(
            package='perception',
            executable='aruco_detector',
            name='aruco_detector',
            output='screen',
            parameters=[LaunchConfiguration('bins_file')],
            condition=IfCondition(LaunchConfiguration('launch_aruco')),
        ),
        Node(
            package='perception',
            executable='bin_localizer',
            name='bin_localizer',
            output='screen',
            parameters=[LaunchConfiguration('bins_file')],
            condition=IfCondition(LaunchConfiguration('launch_bins')),
        ),
    ])
