# D.U.M.-E. III
![D.U.M.-E.](docs/images/DUM-E.png)

## Overview
EECS/ME C106A final project for Wilfred Gonzalez, Akira Murata, Zoe Petty, Amrik Verma

## Adding the Repository onto your Computer
- In terminal, navigate to whichever folder you want to add repository to
- git clone https://github.com/LookoutItsABird/eecs106a-final-project.git

## Creating a Branch
- git branch name-of-branch (creates branch)
- git push -u origin name-of-branch (publishes the branch to GitHub)

## Working with Different Branches
- git fetch (view changes made so far by teammates for a branch, WITHOUT it changing your own work)
- git branch (lists local branches, current branch indicated by *)
- git branch -a (lists local AND remote branches)
- git switch name-of-branch (switches to existing branch)
- git restore --source name-of-other-branch -- name-of-file (adds file from another branch onto yours)
- git restore --source name-of-other-branch -- grandparent-folder/parent-folder/folder (adds folder from another branch onto yours)

## Editing in a Specific Branch
- git pull
- git add .
- git commit -m "describe changes here"
- git push

## Lab 5 commands 
- ros2 launch realsense2_camera rs_launch.py pointcloud.enable:= true rgb_camera.color_profile:=1920x1080x30
- rviz2 (afterwards change Fixed Frame to camera_depth_optical_frame, click Add -> By Topic -> /camera/camera/depth/color/points)

## System Architecture
![System Architecture](docs/images/SystemArchitecture.png)
![File Architecture](docs/images/FileArchitecture.png)

## Example File Tree and Description
- ros_workspaces/
    - package_name_here/
        - package_name_here/ # Python source code
            - __init__.py # identifies directory as Python package
            - source_file_name_here.py
        - resource/ # allows for package discovery
            - package_name_here # empty marker file
        - launch/ # launches multiple nodes with one command
        - config/ # YAML files with various parameters (ex: HSV values)
        - test/ # test scripts (Copyright, Python, custom unit tests)
        - package.xml # package metadata and ROS dependencies
        - setup.py # maps executables to entrypoints
        - setup.cfg # specifies installation paths


## Repository Structure
- ros_workspaces/
    - src/
        - perception/
            - perception/
                - __init__.py
                - detect_tools.py
                - process_pointcloud.py
                - estimate_pose.py
                - visualize_detections.py
            - models/
                - best.pt
            - config/
                - perception.yaml
            - launch/
                - perception.launch.py
            - resource/
            - test/
            - package.xml
            - setup.py
            - setup.cfg
        - grasp_planning/
            - grasp_planning/
                - __init__.py
                - plan_grasp.py
            - ...
        - manipulation/
            - manipulation/
                - __init__.py
                - motion_planner.py
                - gripper_controller.py
                - pick_and_place.py
            - ...
    - training/
        - dataset/
            - images/
            - labels/
            - data.yaml
        - train.py
        - evaluate.py
    - README.md
    - gitignore

## File Description
| File | Responsibility |
|---|---|
| `detect_tools.py` | Runs the trained Machine Learning model on camera images and identifies objects via YOLO Segmentation |
| `process_pointcloud.py` | Processes depth information and filters irrelevant surfaces to figure out object 3-Dimensional position and geometry |
| `estimate_pose.py` | Estimates the position and orientation of detected objects, useful for plan_grasp.py |
| `visualize_detections.py` | Displays detections for debugging (ex: estimated object coordinate frames, colored segmentation masks) |
| `plan_grasp.py` | Determines candidate gripper poses (varies based on grasp location of tool and approach direction) |
| `motion_planner.py` | Interfaces with MoveIt 2 for collision-aware motion planning |
| `gripper_controller.py` | Controls opening and closing of the gripper |
| `pick_and_place.py` | Coordinates the overall picking and placement sequence |
| `train.py` | Trains the object detection model |
| `evaluate.py` | Evaluates model accuracy on unseen images |

# Notes:
- processpointcloud.py and estimate_pose.py do not necessarily need to be separate files
- visualize_detections.py technically unnecessary
- plan_grasp.py unnecessary if you assume all objects are lying flat on a table!
- gripper_controller.py does not need to be separate from pick_and_place.py
- If utilizing a pre-existing dataset, then train.py and evaluate.py are necessary. If utilizing a pre-trained model, not necessary.