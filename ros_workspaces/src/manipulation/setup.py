from glob import glob

from setuptools import find_packages, setup

package_name = 'manipulation'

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
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-student',
    maintainer_email='akira_murata@berkeley.edu',
    description='MoveIt motion planning, gripper control and the pick-and-place sequence',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pick_and_place = manipulation.pick_and_place:main',
            'planning_scene = manipulation.planning_scene:main',
        ],
    },
)
