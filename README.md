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
- README.md
- docs/
    - images/ # README figures
- REFERENCE/ # Lab 5 code kept for reference (perception, planning)
- ros_workspaces/
    - src/
        - perception/
            - perception/
                - \_\_init\_\_.py
                - detect_tools.py
                - sam_segmenter.py
                - process_pointcloud.py
                - estimate_pose.py
                - visualize_detections.py
                - capture_images.py
            - config/
                - perception.yaml
            - launch/
                - perception.launch.py
            - resource/
                - perception
            - test/
                - test_pose_estimation.py
                - test_copyright.py, test_flake8.py, test_pep257.py
            - package.xml
            - requirements.txt
            - setup.py
            - setup.cfg
        - grasp_planning/
            - grasp_planning/
                - init.py # rename to \_\_init\_\_.py
                - plan_grasp.py
            - config/
                - grasp_planning.yaml
            - launch/
                - grasp_planning.launch.py
            - resource/, test/, package.xml, setup.py, setup.cfg
        - manipulation/
            - manipulation/
                - init.py # rename to \_\_init\_\_.py
                - motion_planner.py
                - gripper_controller.py
                - pick_and_place.py
            - config/
                - manipulation.yaml
            - launch/
                - manipulation.launch.py
            - resource/, test/, package.xml, setup.py, setup.cfg
    - training/
        - dataset/
            - images/ (train/, val/, test/)
            - labels/ (train/, val/, test/)
            - data.yaml
        - train.py
        - evaluate.py
        - .gitignore # ignores runs/ and downloaded *.pt (except weights/)

## File Description
| File | Responsibility |
|---|---|
| `detect_tools.py` | Main perception ROS node: runs YOLO (trained weights, or zero-shot YOLO-World) on camera images to find the wrench, hex key and bolt, then calls the other perception modules and publishes tool poses, TF frames, JSON summary, markers and a debug image |
| `sam_segmenter.py` | Wraps Meta's Segment Anything Model (SAM 2): turns each YOLO box into a pixel-accurate tool mask |
| `process_pointcloud.py` | Uses the aligned depth image to find the table height around each tool and the tool's height, and projects the mask onto the tool's top plane to get its 3D footprint in `base_link` |
| `estimate_pose.py` | Fits position, yaw (x axis toward the tool's wider end) and length/width/height to the footprint, useful for plan_grasp.py |
| `visualize_detections.py` | Debug drawings: colored masks, labels and pose axes on the camera image, plus RViz markers |
| `capture_images.py` | Saves RealSense frames for building the training dataset |
| `perception.yaml` | Perception parameters (topics, detector/SAM weights, thresholds, workspace bounds) |
| `perception.launch.py` | Starts the RealSense (depth aligned to color) and `detect_tools` |
| `test_pose_estimation.py` | Checks the pose math on a synthetic scene with a known answer |
| `requirements.txt` | pip dependencies (ultralytics, numpy<2) |
| `plan_grasp.py` | Determines candidate gripper poses (varies based on grasp location of tool and approach direction) |
| `motion_planner.py` | Interfaces with MoveIt 2 for collision-aware motion planning |
| `gripper_controller.py` | Controls opening and closing of the gripper |
| `pick_and_place.py` | Coordinates the overall picking and placement sequence |
| `data.yaml` | Dataset config: split folders and class names (wrench, hex_key, bolt) |
| `train.py` | Fine-tunes the YOLO detector and copies the best weights to `training/weights/tools_best.pt` |
| `evaluate.py` | Evaluates model accuracy (per-class precision, recall, mAP, confusion matrix) on unseen test images |

# Notes:
- process_pointcloud.py, estimate_pose.py, sam_segmenter.py and visualize_detections.py are helper modules, not separate nodes: detect_tools.py is the only perception node
- visualize_detections.py is only for debugging (`/tool_detections/image`, `/tool_detections/markers`)
- plan_grasp.py unnecessary if you assume all objects are lying flat on a table! The perception tool frame already gives a top-down grasp: close the fingers along the tool's y axis
- gripper_controller.py does not need to be separate from pick_and_place.py
- train.py and evaluate.py are needed because no pre-trained model knows these three tools. Without trained weights, detect_tools.py falls back to zero-shot YOLO-World, which is fine for testing but less accurate
- grasp_planning/ and manipulation/ still have `init.py`: rename to `__init__.py` or colcon won't find the Python package
- No trained weights are in the repo yet: training/weights/tools_best.pt is created by train.py
