from glob import glob

from setuptools import find_packages, setup

package_name = 'perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    # ultralytics (YOLO + SAM) is not a rosdep key: pip install -r requirements.txt
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-student',
    maintainer_email='akira_murata@berkeley.edu',
    description='Detects wrenches, hex keys and bolts (YOLO + SAM) and estimates their poses',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detect_tools = perception.detect_tools:main',
            'bin_localizer = perception.bin_localizer:main',
            'capture_images = perception.capture_images:main',
            'camera_tf = perception.camera_tf:main',
            'aruco_detector = perception.aruco_detector:main',
        ],  # entrypoints allow you to execute commands via the terminal without the file path!
    },
)
