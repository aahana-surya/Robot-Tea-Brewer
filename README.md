# Robot-Tea-Brewer
Teaching the Stretch Robot to make your tea!

# Stretch Commands

Always build and source from the workspace root (`~/ros2_ws`), never from `src/` or this
repo folder - that creates a second, stale `install/` that's easy to source by mistake.
```bash
cd ~/ros2_ws
colcon build --packages-select robot_tea_brewer
source install/setup.bash
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

### Launch simulator
```bash
source ~/ament_ws/install/setup.bash
ros2 launch stretch_simulation stretch_mujoco_driver.launch.py use_cameras:=true use_rviz:=false mode:=navigation use_robocasa:=false
```

### For running YOLO:
```bash
ros2 run robot_tea_brewer tag_localizer –ros-args -p show:=true (to see OpenCV image of what it’s detecting)
ros2 run robot_tea_brewer head_scan (move camera to detect
ros2 run robot_tea_brewer pregrasp 
```

### Get the physical robot to run, in ament_ws
```bash
stretch_robot_home.py
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch stretch_core stretch_driver.launch.py broadcast_odom_tf:=True
ros2 launch stretch_core stretch_realsense.launch.py   # head camera (D435i)
ros2 launch stretch_core d405_basic.launch.py          # gripper camera (D405)
rviz2 (see the camera images being published)
```

### Yolo world: pregrasp + grasp

Parameters that differ between the simulator and the real robot:

| Parameter | Node(s) | Sim | Real robot | Why |
|---|---|---|---|---|
| `platform` | `yolo_world_localizer` | `sim` (default) | **`robot`** | Robot uses depth *aligned* to the color image. Without it the depth pixels don't line up with the color pixels: near a table edge the handle is measured on the floor behind it and the base drives far too far. |
| `use_sim_time` | `pregrasp`, `grasp`, `steep_tea` | `true` (default) | **`false`** | The real robot has no `/clock`; with sim time on, ROS time stays at 0 and timeouts never fire. |

Two localizer instances run at once: the head camera finds the handle from afar, and
the gripper camera (namespace `/gripper`, topic `/gripper/orange_block/position`)
re-measures it once pregrasp has the gripper above it. Keep `-r __ns:=/gripper`, or the
gripper instance publishes on the head instance's topic.

#### Simulator
Terminal 1 (simulation):
```bash
ros2 launch stretch_simulation stretch_mujoco_driver.launch.py use_cameras:=true mode:=navigation use_mujoco_viewer:=false use_rviz:=false use_robocasa:=false
```
Terminal 2 (yolo world, head camera):
```bash
ros2 run robot_tea_brewer yolo_world_localizer
```
Terminal 3 (yolo world, gripper camera):
```bash
ros2 run robot_tea_brewer yolo_world_localizer --ros-args -r __ns:=/gripper -p camera:=gripper
```
Terminal 4 (head scan, optional - looks for the orange block):
```bash
ros2 run robot_tea_brewer head_scan
```
Terminal 5 (drive/extend to the hover pose above the orange block, then re-measure
with the gripper camera and correct):
```bash
ros2 run robot_tea_brewer pregrasp
```
Terminal 6 (pick up the block - waits for pregrasp to publish `pregrasp/target`):
```bash
ros2 run robot_tea_brewer grasp
```

#### Real robot
Start the driver and both cameras first (see "Get the physical robot to run" above).

Terminal 1 (yolo world, head camera):
```bash
ros2 run robot_tea_brewer yolo_world_localizer --ros-args -p platform:=robot -p show:=true
```
Terminal 2 (yolo world, gripper camera):
```bash
ros2 run robot_tea_brewer yolo_world_localizer --ros-args -r __ns:=/gripper -p camera:=gripper -p platform:=robot -p show:=true
```
Terminal 3 (head scan, optional):
```bash
ros2 run robot_tea_brewer head_scan
```
Terminal 4 (pregrasp):
```bash
ros2 run robot_tea_brewer pregrasp --ros-args -p use_sim_time:=false
```
Terminal 5 (grasp):
```bash
ros2 run robot_tea_brewer grasp --ros-args -p use_sim_time:=false
```

#### Viewing the cameras
```bash
ros2 run rqt_image_view rqt_image_view /yolo_world/annotated_image           # head detections
ros2 run rqt_image_view rqt_image_view /gripper/yolo_world/annotated_image   # gripper detections
# raw gripper feed (real robot): /gripper_camera/color/image_rect_raw
```
Or add `-p show:=true` to a localizer to open an OpenCV window with its detections.

Check what each camera reports for the handle (base_link, metres; z should be about
table height, not ~0):
```bash
ros2 topic echo /orange_block/position
ros2 topic echo /gripper/orange_block/position
ros2 topic echo /milk_pitcher/position   # milk pitcher rim centre (also /cup/position)
```

#### Useful parameters
`yolo_world_localizer`:
- `camera` - `head` (default) or `gripper`.
- `show` - `true` opens an OpenCV window with the detections.
- `period` - seconds between detections (default 2.0); raise it for the gripper
  instance (e.g. `3.0`) if the robot's CPU struggles with two models.
- `orange_hsv_lo` / `orange_hsv_hi` - orange color thresholds (tuned on the sim);
  relax e.g. `-p orange_hsv_lo:="[5, 120, 100]"` if the handle is missed in real lighting.

`pregrasp`:
- `execute` - `false` prints the plan without moving.
- `approach` - `top` (default, gripper pointing down) or `side`.
- `hover` - m above the handle for the top approach (default 0.10).
- `refine` - re-measure with the gripper camera (default `true`); `false` skips it.
- `refine_samples` / `refine_timeout` - gripper detections to average (default 5) and
  s to wait for them (default 30). On timeout the head-camera position is kept.
- `max_correction` - m; a gripper-camera position further than this from the head one
  is treated as a wrong detection and ignored (default 0.08).
- `x_tol`, `drive_tries` - base alignment tolerance (m, default 0.01) and correction
  rounds (default 3).
- `base_speed` / `min_speed` - top base speed and the slowest speed near the goal
  (m/s, defaults 0.3 / 0.01).

`grasp`:
- `execute` - `false` prints the plan without moving.

### Steep the tea bag (bag already in the gripper)
After the yolo_world terminals above (the cup must be visible; use head_scan with
`--ros-args -p target_topic:=cup/position` if needed):
```bash
ros2 run robot_tea_brewer steep_tea --ros-args -p dips:=3 -p dip_depth:=0.12 -p bag_drop:=0.12
# dry run: -p execute:=false
# real robot: add -p use_sim_time:=false
```
`steep_tea` first goes above the cup using the head-camera position, then (`refine`,
default on) re-measures the cup with the gripper camera and moves again. This needs a
second localizer in another terminal:
```bash
ros2 run robot_tea_brewer yolo_world_localizer --ros-args -r __ns:=/gripper -p camera:=gripper
```
If the gripper camera sees nothing within `refine_timeout`, or its position differs from
the head estimate by more than `max_correction` (0.08 m), the head position is kept.
Disable with `-p refine:=false`.
The wrist orientation is no longer set here: `grasp` straightens it and rolls it `carry_roll_delta` (-270 deg, the same pose as +90 reached the other way round)
from the pregrasp roll after lifting the bag (`-p carry_wrist:=false` to skip, `carry_pitch`,
`carry_roll_delta` to change), and `steep_tea` keeps it as it finds it.

### Run the whole pipeline with one script
`tools/run_pipeline.sh` starts the nodes in order from a single terminal, so you don't
need one terminal per node. After starting the head + gripper `yolo_world_localizer` it
runs two phases, each `head_scan` (object) -> `pregrasp` -> `grasp` -> `head_scan` (cup) ->
cup step:
- `tea`: the tea bag (`object:=tea_bag`), then `steep_tea`,
- `milk`: the milk pitcher (`object:=pitcher`), then `pour_milk` (pours, puts it back).

It waits for each stage to report success before starting the next one.

Prerequisites: build the package (`colcon build --packages-select robot_tea_brewer` from
`~/ros2_ws`) and start the simulator or the robot driver + cameras yourself first (see
above). Make sure no old copies of these nodes are still running.

```bash
~/ros2_ws/src/Robot-Tea-Brewer/tools/run_pipeline.sh [flags]
```

| Flag | Effect |
|---|---|
| `--real` | Real-robot settings: `platform:=robot` on the localizers, `use_sim_time:=false` on `pregrasp`, `grasp`, `steep_tea`, `pour_milk` |
| `--only PHASE` | Run just `tea` or `milk` (default: `tea`, then `milk`) |
| `--until STAGE` | Stop after `scan`, `pregrasp`, `grasp` or `cup` (`steep` / `pour` also work) of the first phase that runs (default: everything) |
| `--show` | Open the OpenCV detection windows of the localizers |
| `--loc-logs` | Stream all localizer output to the terminal (default: only their warnings / errors; the full logs are always in the log files) |
| `--help` | Print usage |

Examples:
```bash
./run_pipeline.sh                          # full run in the simulator
./run_pipeline.sh --real                   # full run on the robot
./run_pipeline.sh --until grasp            # tea bag up to the grasp
./run_pipeline.sh --only milk              # just the milk: pitcher + pour
./run_pipeline.sh --only milk --until grasp
./run_pipeline.sh --real --show --until pregrasp
```

Output from each node is shown with a coloured `[node]` prefix (localizers: warnings and errors
only, unless `--loc-logs`) and also saved in full to
`~/ros2_ws/log/pipeline/<timestamp>/<node>.log`. A successful run ends with
`### PIPELINE COMPLETE`; if a stage aborts, times out or its node dies, the script prints
`### PIPELINE FAILED at stage: ...` with the log to check and shuts everything down.
Ctrl+C also stops all nodes.

Notes:
- `pregrasp` is kept running during `grasp`, because `grasp` reads the latched
  `pregrasp/target` it publishes. For that reason there is no way to start from `grasp`;
  run the later nodes by hand if you only want to test them.
- `grasp` is kept running until the end of its phase, because `pour_milk` reads the
  latched `grasp/grasped` to put the pitcher back.
- The cup step counts as done when the node logs `<node> FINISHED.` (after the bag
  release / after putting the pitcher back), and as failed on `<node> aborted`.
- `head_scan` stops at the first detection made while the head is standing still and
  keeps the head pointed there. With `-p full_sweep:=true` it instead sweeps all
  waypoints (two localizer cycles each) and points the head at the best detection; in
  that mode the pitcher scan ignores spots where the cup was seen more often, and the
  cup scans ignore spots where the pitcher was (the `exclude_topics` the script passes
  are only used with `full_sweep:=true`).
- Stage timeouts (420 s for the scans: a scan waits for two localizer cycles per waypoint, 300 s for pregrasp / grasp, 400 s for the cup
  step) are set in the `wait_for` calls in the script.
After the last dip, `steep_tea` (`release`, default on; `-p release:=false` to keep holding
the bag) leaves the bag in the cup with the handle hanging outside: it lowers the bag back
in (`release_depth`, 0.07 m), slowly moves the handle `cup_radius + release_margin`
(0.045 + 0.025 m) from the cup axis, lowers it to `release_height` (0.05 m) above the rim,
opens the gripper over `release_open_time` (2 s) and raises the empty gripper `retreat_up`
(0.08 m). `release_side`: `near` (default) retracts the arm so the handle goes over the rim
on the robot's side and the gripper never passes over the cup; `front` / `back` drive the
base along +x / -x instead. `release_time` (4 s) sets how slow each release move is.
Note that in the sim the bag, string and handle are one rigid body, so the bag tilts
against the cup wall instead of the string bending over the rim.

### Pour milk (milk pitcher)
Same pregrasp / grasp steps as the tea bag, with `-p object:=pitcher` (side grasp around
the body, 4.5 cm below the rim, wrist level, pitcher kept upright and lifted 15 cm; see `objects.py`), then
`pour_milk` instead of `steep_tea`. Run with the yolo_world terminals above (the head
localizer publishes `milk_pitcher/position`; `head_scan --ros-args -p
target_topic:=milk_pitcher/position` to look for it):
```bash
ros2 run robot_tea_brewer pregrasp --ros-args -p object:=pitcher
ros2 run robot_tea_brewer grasp --ros-args -p object:=pitcher
ros2 run robot_tea_brewer pour_milk          # start once the pitcher is lifted
# dry run: -p execute:=false     real robot: add -p use_sim_time:=false to all three
```
`pour_milk` brings the pitcher beside the cup, on the cup's +x side (`pour_side:=left`,
left of the cup as seen from the robot looking out along its arm; `right` / `auto` also work).
Its pose comes from where the lip should end up at full tilt: `lip_dx` (2.5 cm) from the cup
axis, `lip_height` (5 cm) above the rim, which with `pour_angle` 2.0 rad (~115 deg) puts the
pitcher axis ~4 cm from the cup axis and the grasp centre ~10 cm above the rim. It arrives
`approach_up` (5 cm) higher and lowers, so it never drives across the cup at pour height.
It then rolls the wrist slowly (`pour_steps` 8 steps over `pour_time` 8 s; no base or lift
motion), holds `pour_hold` (3 s), turns the pitcher upright and (`place_back`, default on)
puts it back where `grasp` picked it up (`grasp/grasped`, so keep the grasp node running).
The roll is checked for `clearance` to the cup before anything moves (also in the dry run).
The head-camera cup position is shifted by `cup_correction` (base_link, default
[0.027, 0.038, 0.068] m: the real head camera reads objects too far out and too low, measured
against the gripper camera). In the sim pass `-p cup_correction:=[0.0,0.0,0.0]`.
The pitcher's handle must not face the robot or point along base x (a finger would hit
it). In the sim scene it faces away from the robot, so the pour goes over the side of the
rim, not the spout.

### Code layout
`stretch_motion.py` holds the shared motion code (`StretchMotion`, `TargetSampler`,
`plan_hover`, `refine_target`, `run_node`); `objects.py` the per-object presets
(`-p object:=tea_bag|pitcher`) for `pregrasp.py` / `grasp.py`; `cup_task.py` the shared
"carry it over the cup" node that `steep_tea.py` and `pour_milk.py` build on.

### Make the scene.xml:
```bash
python3 src/Robot-Tea-Brewer/tools/make_scene.py
```

# YOLO detection (basic)

Runs YOLOv8 on a Stretch MuJoCo camera stream, publishes the annotated image on `/yolo/image`, and logs detected classes.

Prerequisite:

```bash
pip install ultralytics
```

Run:

```bash
# 1. Start the sim with cameras enabled
ros2 launch stretch_simulation stretch_mujoco_driver.launch.py use_cameras:=true mode:=navigation
# 2. Run the basic
ros2 run robot_tea_brewer yolo_basic
```

Weights (`*.pt`) are git-ignored. Ultralytics downloads `yolov8n.pt` on first run, or point at a local copy in `weights/`:

```bash
ros2 run robot_tea_brewer yolo_basic --ros-args -p model:=$HOME/ros2_ws/src/Robot-Tea-Brewer/weights/yolov8s.pt
```