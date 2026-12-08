# D.U.M.-E. III
![D.U.M.-E.](docs/images/DUM-E.png)

## Overview
EECS/ME C106A final project for Wilfred Gonzalez, Akira Murata, Zoe Petty, Amrik Verma

A UR7e arm with a wrist-mounted RealSense camera finds loose tools (wrench, hex key, bolt) on a table, picks them up top-down, and sorts each one into its designated bin. Tools are found with YOLO + SAM 2 + depth; the bins are found with AR tags, so the drop-off spots follow the bins if they get moved.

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


## Running the System
Start the UR7e driver and the gripper service (`/toggle_gripper`) as in Lab 5, free-drive the arm to a pose where the camera sees the whole table, then:
- `pip install -r ros_workspaces/src/perception/requirements.txt` (once)
- `cd ros_workspaces && colcon build && source install/setup.bash`
- `ros2 launch manipulation manipulation.launch.py dry_run:=true` (plans every motion, moves nothing: do this first)
- `ros2 launch manipulation manipulation.launch.py detector_weights:=/abs/path/to/tools_best.pt`
- `ros2 topic pub --once /pick_request std_msgs/String "{data: all}"` (or `wrench`, `hex_key`, `bolt`)
- `ros2 topic echo /pick_status` to follow progress; `rqt_image_view /tool_detections/image` to see detections

Before the first real run, set the drop-off spots (`place_*`) in `manipulation.yaml` and measure `gripper_length` and `finger_yaw_offset` in `grasp_planning.yaml`.

## Repository Structure
- README.md
- docs/
    - images/ # README figures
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
                - camera_tf.py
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
                - \_\_init\_\_.py
                - plan_grasp.py
            - config/
                - grasp_planning.yaml
            - launch/
                - grasp_planning.launch.py
            - resource/
                - grasp_planning
            - test/
                - test_plan_grasp.py
                - test_copyright.py, test_flake8.py, test_pep257.py
            - package.xml, setup.py, setup.cfg
        - manipulation/
            - manipulation/
                - \_\_init\_\_.py
                - pick_and_place.py
                - motion_planner.py
                - gripper_controller.py
                - planning_scene.py
            - config/
                - manipulation.yaml
                - obstacles.yaml
            - launch/
                - manipulation.launch.py
            - resource/
                - manipulation
            - test/
                - test_copyright.py, test_flake8.py, test_pep257.py
            - package.xml, setup.py, setup.cfg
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
| `detect_tools.py` | Main perception ROS node: runs YOLO (trained weights, or zero-shot YOLO-World) on camera images to find the wrench, hex key and bolt, then calls the other perception modules and publishes tool poses, TF frames, JSON summary (`/tool_detections`), markers and a debug image |
| `sam_segmenter.py` | Wraps Meta's Segment Anything Model (SAM 2): turns each YOLO box into a pixel-accurate tool mask |
| `process_pointcloud.py` | Uses the aligned depth image to find the table height around each tool and the tool's height, and projects the mask onto the tool's top plane to get its 3D footprint in `base_link` |
| `estimate_pose.py` | Fits position, yaw (x axis toward the tool's wider end) and length/width/height to the footprint |
| `visualize_detections.py` | Debug drawings: colored masks, labels and pose axes on the camera image, plus RViz markers |
| `capture_images.py` | Saves RealSense frames for building the training dataset |
| `camera_tf.py` | Static TF for the wrist-mounted camera (`wrist_3_link` → `camera_link`, from the Lab 5 measurement) |
| `perception.yaml` | Perception parameters (topics, detector/SAM weights, thresholds, workspace bounds) |
| `perception.launch.py` | Starts the RealSense (depth aligned to color), `camera_tf` and `detect_tools` |
| `test_pose_estimation.py` | Checks the pose math on a synthetic scene with a known answer |
| `requirements.txt` | pip dependencies (ultralytics, numpy<2) |
| `plan_grasp.py` | Turns a tool pose into top-down gripper targets: grasp spot on the handle/shaft, two gripper yaws 180° apart, pre-grasp/grasp/lift heights; averages several detections. Its node publishes the planned grasps for RViz (`/grasp_poses`, `/grasp_markers`) |
| `grasp_planning.yaml` | Gripper length, clearances, finger orientation, where on each tool to grab (shared with pick_and_place) |
| `test_plan_grasp.py` | Checks gripper orientation, grasp offsets and detection averaging |
| `pick_and_place.py` | Coordinates the whole sequence for each requested tool: observe → wait for detections → plan grasp → pick → move to its drop-off spot → place → return |
| `motion_planner.py` | Interfaces with MoveIt 2 (IK, collision-aware joint plans, straight-line Cartesian moves) and runs trajectories on the UR controller; speed limit and dry-run mode |
| `gripper_controller.py` | Opens and closes the gripper through `/toggle_gripper`, keeping track of whether it is open |
| `planning_scene.py` | Adds the table, wall, camera mount and gripper from `obstacles.yaml` to MoveIt's planning scene (from Lab 5) |
| `manipulation.yaml` | Drop-off spots, observe pose, speeds, gripper service, dry run / auto start |
| `manipulation.launch.py` | Brings up everything: perception, MoveIt, planning scene, plan_grasp and pick_and_place |
| `data.yaml` | Dataset config: split folders and class names (wrench, hex_key, bolt) |
| `train.py` | Fine-tunes the YOLO detector and copies the best weights to `training/weights/tools_best.pt` |
| `evaluate.py` | Evaluates model accuracy (per-class precision, recall, mAP, confusion matrix) on unseen test images |

# Notes:
- process_pointcloud.py, estimate_pose.py, sam_segmenter.py and visualize_detections.py are helper modules, not separate nodes: detect_tools.py is the only detection node
- visualize_detections.py and the plan_grasp node are only for debugging in RViz; pick_and_place.py calls the grasp planning code directly
- All grasps are top-down, assuming the tools lie flat on the table
- motion_planner.py and gripper_controller.py are helper classes used by pick_and_place.py, not separate nodes
- The UR driver and the `/toggle_gripper` service are not started by these launch files (same as Lab 5)
- The gripper service only toggles: `gripper_starts_open` in manipulation.yaml must match the real gripper when pick_and_place starts
- train.py and evaluate.py are needed because no pre-trained model knows these three tools. Without trained weights, detect_tools.py falls back to zero-shot YOLO-World, which is fine for testing but less accurate
- No trained weights are in the repo yet: training/weights/tools_best.pt is created by train.py
