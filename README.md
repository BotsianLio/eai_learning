# eai10 Portable EAI Learning Workspace

`eai10` is the portable version of the EAI Learning robot GUI. It bundles the PySide6 app, the helper scripts, the SO101 URDF, LeRobot source, and the DP3 source tree that the GUI expects. The goal is that this folder can be moved away from the original `camCalibration_zyx-v2` parent and still run under the same Ubuntu, RealSense, LeRobot, CUDA, and SO101 environment.

This README focuses on the working robot/operator workflows:

- `DP`: LeRobot v0.5.1 2D Diffusion Policy using RGB image plus SO101 state.
- `DP3`: 3D Diffusion Policy using RGBD, eye-to-hand calibration, and XYZRGB point clouds.
- `VLA`: remote VLA policy workflow through a Mac SSH bridge. pi0, pi0.5, XVLA, SmolVLA, and similar models are selected by the GPU server command, not by separate Launch Pad buttons.

## Portable Structure

```text
eai10/
  README.md
  eai_learning/
    pyproject.toml
    eai_learning/
      app.py
      config.py
      main_window.py
      ui/
      services/
  collect_eye_to_hand_data.py
  record_so101_rgbd_raw.py
  world2cam_marker.py
  solve_eye_to_hand.py
  test_d455_pointcloud_in_base.py
  visualize_pointcloud_plotly_file.py
  export_dp3_from_raw_rgbd.py
  run_so101_dp3_policy.py
  dp3_checkpoint_loader.py
  vla_policy_server.py
  so101_new_calib.urdf
  lerobot_source/
  3D-Diffusion-Policy-master/
```

Important path rule:

```python
PACKAGE_ROOT = eai10/eai_learning/eai_learning
PROJECT_ROOT = eai10/eai_learning
WORKSPACE_ROOT = eai10
```

The GUI resolves bundled scripts, `so101_new_calib.urdf`, `lerobot_source`, and `3D-Diffusion-Policy-master/3D-Diffusion-Policy` from `WORKSPACE_ROOT`.

Recent GUI settings are saved in:

```text
~/.config/eai10/settings.json
```

This is separate from the original app settings.

## Key Files

GUI entry and shared configuration:

- `eai_learning/eai_learning/app.py`: PySide6 entry point, stylesheet, and default `CUDA_VISIBLE_DEVICES=0`.
- `eai_learning/eai_learning/main_window.py`: launch pad routing for DP, DP3, and VLA.
- `eai_learning/eai_learning/config.py`: defaults and dataclasses for every dialog/workflow.
- `eai_learning/eai_learning/services/settings_service.py`: JSON settings persistence.

Shared UI and device helpers:

- `ui/home_page.py`: launch pad buttons.
- `ui/video_panel.py`: live video display widget.
- `ui/log_panel.py`: terminal-style log widget.
- `services/realsense_service.py`: RealSense scan and preview thread.
- `services/serial_port_service.py`: `/dev/ttyACM*`, `/dev/ttyUSB*`, and pyserial port scan.
- `services/pi0_camera_service.py`: optional OpenCV gripper camera thread.
- `services/robot_motor_service.py`: torque/release helpers used around policy reset.

DP files:

- `ui/dp_camera_dialog.py`: DP launch camera setup.
- `ui/dp_record_dialog.py`: DP LeRobot v3 record setup.
- `ui/dp_run_mode_dialog.py`: DP local/remote run mode chooser.
- `ui/dp_local_run_dialog.py`: local DP checkpoint run setup.
- `ui/dp_remote_run_dialog.py`: remote DP server run setup.
- `ui/dp_workspace.py`: DP workspace wrapper using the shared RGB workspace.
- `ui/dp_open_loop_dialog.py`: DP open-loop setup.
- `services/dp_record_service.py`: DP LeRobot RGB record thread.
- `services/dp_run_policy_service.py`: local LeRobot Diffusion Policy inference.
- `services/dp_remote_run_policy_service.py`: remote HTTP DP policy runner.
- `services/dp_open_loop_service.py`: local DP policy open-loop evaluation.

DP3 files:

- `ui/dp3_camera_dialog.py`: DP3 RealSense camera setup.
- `ui/dp3_workspace.py`: DP3 workspace and mode-specific controls.
- `ui/calibration_dialog.py`: eye-to-hand capture setup.
- `ui/pointcloud_dialog.py`: solve plus point-cloud capture setup.
- `ui/record_dialog.py`: raw RGBD record setup.
- `ui/export_dialog.py`: raw RGBD to DP3 zarr export setup.
- `ui/run_policy_dialog.py`: DP3 live policy setup.
- `ui/dp3_open_loop_dialog.py`: DP3 zarr open-loop setup.
- `services/calibration_service.py`: robot/camera calibration capture and marker detection.
- `services/pointcloud_service.py`: solve/capture/viewer subprocess workflow.
- `services/record_service.py`: GUI-native raw RGBD recording.
- `services/export_service.py`: managed export subprocess.
- `services/run_policy_service.py`: GUI-native DP3 live policy runner.
- `services/dp3_open_loop_service.py`: DP3 zarr open-loop evaluation.

VLA files:

- `ui/vla_camera_dialog.py`: VLA launch camera setup.
- `ui/vla_server_dialog.py`: VLA server host/port setup.
- `ui/vla_record_dialog.py`: VLA LeRobot v3 record setup.
- `ui/vla_run_dialog.py`: VLA closed-loop run setup.
- `ui/vla_workspace.py`: VLA preview, record, closed-loop run, open-loop test, report controls.
- `ui/vla_open_loop_dialog.py`: VLA open-loop dataset/server setup.
- `services/vla_record_service.py`: VLA LeRobot RGB record thread.
- `services/vla_run_service.py`: closed-loop remote VLA HTTP policy runner.
- `services/vla_open_loop_service.py`: dataset-to-server open-loop evaluation.
- `services/vla_report_service.py`: VLA evaluation report writer.
- `vla_policy_server.py`: GPU-side FastAPI server for pi0.5/XVLA-style remote inference.

Top-level helper scripts:

- `record_so101_rgbd_raw.py`: raw RGBD HDF5 recording helpers and LeRobot writer utilities reused by the GUI.
- `world2cam_marker.py`: AprilTag/ArUco detection for calibration images.
- `solve_eye_to_hand.py`: solve `base_T_camera`.
- `test_d455_pointcloud_in_base.py`: capture and crop a transformed D455 point cloud.
- `visualize_pointcloud_plotly_file.py`: local Flask/Plotly point-cloud viewer.
- `export_dp3_from_raw_rgbd.py`: convert raw RGBD HDF5 episodes to DP3 zarr.
- `run_so101_dp3_policy.py`: DP3 policy loading and live point-cloud/action utilities reused by the GUI.
- `dp3_checkpoint_loader.py`: lightweight DP3 checkpoint loader used by `run_so101_dp3_policy.py`.

## Install And Launch

Use the same Ubuntu environment that already has PySide6, LeRobot, RealSense, OpenCV, Pinocchio, torch, h5py, zarr, pyserial, and SO101 dependencies.

```bash
conda activate lerobot
cd /path/to/eai10/eai_learning
python -m eai_learning.app
```

Optional package install from the portable app folder:

```bash
cd /path/to/eai10/eai_learning
pip install -e .
eai-learning
```

CUDA visibility:

- By default the GUI sets `CUDA_VISIBLE_DEVICES=0` before PyTorch loads.
- To use another GPU:

```bash
EAI_LEARNING_CUDA_VISIBLE_DEVICES=1 python -m eai_learning.app
```

- To leave `CUDA_VISIBLE_DEVICES` unset:

```bash
EAI_LEARNING_CUDA_VISIBLE_DEVICES= python -m eai_learning.app
```

Check the portable root:

```bash
cd /path/to/eai10/eai_learning
python -c "from eai_learning.config import WORKSPACE_ROOT; print(WORKSPACE_ROOT)"
```

Expected output is the `eai10` folder.

## Shared Concepts

### Camera Profiles

RealSense dialogs scan connected Intel RealSense devices and list valid RGB/depth profile combinations. A profile such as `640x480 @ 30fps` controls image size and acquisition speed.

- Higher resolution gives more visual detail but can increase latency and USB bandwidth.
- Higher FPS helps live control but may reduce stability if USB or CPU is overloaded.
- `bgr8` is the safest default for OpenCV-based code.
- `rgb8` is useful when downstream code expects RGB arrays directly.

### SO101 Ports And IDs

Follower is the robot arm that receives actions. Leader is the teleoperation arm.

- `Follower port`: usually `/dev/ttyACM0` or `/dev/ttyUSB0`.
- `Leader port`: usually the other SO101 serial port.
- `Follower id` and `Leader id`: LeRobot robot IDs. Defaults are `gbh_so101_follower` and `gbh_so101_leader`.
- `Robot calibrate` or `Teleop calibrate`: asks LeRobot to run its calibration path before use. Leave off if calibration is already valid.

### Optional Gripper Camera

DP and VLA can use a second RGB camera for preview or policy paths that use it.

- `Use gripper camera`: starts an OpenCV camera thread only when checked.
- `Gripper camera source`: OpenCV index such as `0`, `1`, or a video device/path.
- `Gripper camera key`: dataset/policy observation key, usually `observation.images.gripper`.

If disabled, the workspace keeps the right video panel visible and shows `Gripper camera disabled`.

### Task Text

Task text is stored in LeRobot datasets and sent to VLA remote servers. For DP it is mostly for dataset consistency and logging; for VLA it is part of the policy input.

### Dry Run

Dry run means the policy runs and actions are logged, but no robot action is sent.

Keep dry run enabled until:

- camera preview is correct,
- state readings are correct,
- policy output shape is correct,
- max action delta is conservative,
- the robot can be stopped safely.

### Max Action Delta

This is a local safety clamp around the current robot state.

- Example: `60` means a predicted joint target cannot be more than 60 units away from current state for each joint.
- Smaller values make robot motion safer but can prevent the policy from reaching fast motions.
- `0` is allowed in some VLA/DP paths to effectively disable positive clamping behavior, but for real robot runs use a positive value.

### Mode-Specific Controls

Main workflow buttons are visible by default. Temporary controls appear only while a mode is active:

- Record mode: `Record`, `Next`, `Re-record`, `Pause`, `Finish`.
- Teleoperate mode: `Stop Teleop`.
- DP3 calibration: `Freeze`, `Release`, `Capture`, `Delete Last`, `Finish`.
- Policy mode: `Run`, `Next`, `Pause`, `Finish`, plus review controls where applicable.
- Open-loop mode: status plus stop/close or pause/stop/finish controls depending on workflow.

## DP: 2D Diffusion Policy

DP means LeRobot v0.5.1 2D Diffusion Policy. It uses RGB image observations and SO101 state/action. It does not use depth, point clouds, or calibration extrinsics. DP Run Policy supports either a local checkpoint on the Ubuntu machine or a remote GPU server that exposes the same `/health` and `/predict` API shape used by VLA.

### DP Pipeline

1. Click `DP` on the launch pad.
2. Select the front RealSense camera for preview.
3. The DP workspace opens with front RealSense RGB preview and optional gripper camera preview.
4. Use `Teleoperate` to test leader-to-follower control.
5. Click `Record` to collect LeRobot v3 RGB demonstrations.
6. Train the DP policy outside the GUI using LeRobot training tools.
7. Click `Run Policy`, then choose local checkpoint or remote GPU server.
8. Click `Open-Loop Test` to compare a local DP checkpoint against recorded dataset actions without connecting to the robot.

### DP Camera Setup Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Front RealSense serial` | Front RGB camera serial. | Multiple RealSense cameras are connected. |
| `Front camera profile` | RealSense width, height, and FPS. | You need lower latency or higher image detail. |
| `Front color format` | `bgr8` or `rgb8`. | Use `bgr8` for OpenCV compatibility, `rgb8` if your model/data expects RGB. |
| `Use gripper preview camera` | Starts the optional second camera preview. | Your dataset/checkpoint includes gripper-view images. |
| `Gripper preview source` | OpenCV source for gripper camera. | Camera index/path changes. |

### DP Workspace Buttons

- `Teleoperate`: leader controls follower, no dataset recording.
- `Record`: LeRobot v3 RGB recording.
- `Run Policy`: choose local checkpoint or remote GPU-server inference.
- `Open-Loop Test`: offline DP dataset action comparison.

### DP Record Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `LeRobot source/path` | Python source used for LeRobot imports. Use `eai10/lerobot_source` or `installed`. | You have multiple LeRobot versions or import errors. |
| `Follower port` | Serial device for the SO101 follower robot. | The follower is on a different `/dev/tty*`. |
| `Follower id` | LeRobot follower ID. | You saved calibration under a different robot ID. |
| `Leader port` | Serial device for the SO101 leader teleop robot. | The leader is on a different `/dev/tty*`. |
| `Leader id` | LeRobot leader ID. | You saved leader calibration under a different ID. |
| `Front image key` | LeRobot observation image key. Default `observation.images.front`. | Your training dataset/checkpoint uses another image key. |
| `Use gripper camera` | Enables the optional second camera. | Your dataset/checkpoint includes gripper-view images. |
| `Gripper source` | OpenCV source for gripper camera. | Camera index/path changes. |
| `Gripper image key` | LeRobot key for gripper image. | Your checkpoint expects a different gripper key. |
| `Task instruction` | Stored in dataset frames and status logs. | Recording a different task. |
| `Dataset repo id` | Logical LeRobot dataset id, usually local, e.g. `local/so101_dp_task`. | You want a different dataset identity. |
| `Dataset root` | Local folder where LeRobot v3 dataset is written. DP Record can also resume an existing LeRobot v3 folder. | Starting a new dataset, or continuing after an interrupted recording. |
| `Dataset FPS` | Target saved dataset/control frame rate. | Need faster/slower demonstrations. |
| `Number of record episodes` | Target episode count for recording. | Dataset size changes. |
| `Use videos` | Store image observations using LeRobot video mode when available. | Disable only if your pipeline requires frame files. |
| `Robot calibrate` | Run follower calibration before record. | First setup or calibration changed. |
| `Teleop calibrate` | Run leader calibration before record. | First setup or calibration changed. |

DP Record uses the focused Record dialog values. It records a LeRobotDataset v3 folder containing:

- front RGB image under `Front camera key`,
- optional gripper RGB image,
- `observation.state`,
- `action`,
- task text,
- timestamps and episode metadata.

Controls:

- `Record`: start the current episode.
- `Next`: save the current episode and prepare the next one.
- `Re-record`: discard the current in-progress episode and redo the same episode index.
- `Pause`: pause recording and teleop action sending.
- `Finish`: finalize the LeRobot dataset and disconnect devices.

If DP Record is interrupted by a camera read error, the in-progress episode buffer is discarded. Reopen `Record` with the same `Dataset root` to resume appending to the existing LeRobot v3 dataset; keep the same camera keys and FPS. If the dataset already has at least the dialog's `Record episodes` count saved, DP Record treats that value as another batch to append.

If a previous crash happened before any episode was saved, LeRobot may leave a folder with only `meta/info.json`. DP Record now treats that as an incomplete zero-episode folder, removes it, and recreates it locally instead of trying to download missing metadata from Hugging Face.

### DP Run Policy Modes

After clicking `Run Policy`, choose one mode:

- `Local checkpoint on this machine`: loads a LeRobot DP `pretrained_model` folder on the Ubuntu computer and can run on local GPU or CPU.
- `Remote GPU server`: sends front RGB, SO101 state, task text, and reset flag to a GPU server. The server command chooses the checkpoint/model.

### DP Local Run Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Policy checkpoint path` | Local LeRobot `pretrained_model` folder. Must contain `config.json`. | Running a different trained DP model. |
| `LeRobot source/path` | LeRobot import source for policy APIs. | Import path/version issue. |
| `Follower port` | SO101 follower serial port. | Port changed. |
| `Follower id` | Follower robot ID. | Robot ID changed. |
| `Robot calibrate` | Run follower calibration before policy. | Calibration is missing/stale. |
| `Front image key` | Observation key used in the policy input dict. | Must match checkpoint input features. |
| `Use gripper camera` | Include gripper RGB image. | Checkpoint expects a second image key. |
| `Gripper source` | OpenCV camera index/path. | Gripper camera changed. |
| `Gripper image key` | Observation key for gripper image. | Must match checkpoint input features. |
| `Task instruction` | Kept for logging and compatibility. | Task changed. |
| `Device` | Torch device, e.g. `cuda:0`, `cuda:1`, or `cpu`. | Choose GPU/CPU. |
| `Use AMP` | Enables mixed precision when using CUDA. | Turn off if inference has dtype problems. |
| `Control FPS` | Policy/action frequency. | Lower for safer/slower control, higher for more responsive control. |
| `Episode duration seconds` | Time limit for one policy episode. | Evaluate longer/shorter attempts. |
| `Number of evaluation episodes` | Number of policy episodes to run. | Running multiple trials. |
| `Max action delta` | Local safety clamp before sending actions. | Tune safety/speed. |
| `Dry run` | If checked, no motor commands are sent. | Uncheck only for real robot execution. |

DP policy behavior:

- The GUI loads LeRobot policy locally.
- It validates image keys against checkpoint input features.
- It logs the selected LeRobot source and policy input features.
- On inference error, it pauses and sends no action.
- At episode end, follower motors are released where supported so the user can reset the arm.

### DP Remote Run Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Server host` | Mac/GPU bridge host reachable from Ubuntu. | Server or Mac IP changes. |
| `Server port` | HTTP policy-server port. | Server command uses another port. |
| `HTTP timeout seconds` | Timeout for `/health` and `/predict`. | Network/server latency changes. |
| `Test Connection` | Calls `GET /health` and shows the server payload. | Verify server before running. |
| `Follower port/id` | SO101 follower for closed-loop execution. | Real robot run. |
| `Robot calibrate` | Run follower calibration before policy. | Calibration is missing/stale. |
| `Task instruction` | Text instruction sent to `/predict`. | Task changes. |
| `Control FPS` | Remote inference/action frequency. | Balance latency and control smoothness. |
| `Episode duration seconds` | Time limit for one policy episode. | Evaluate longer/shorter attempts. |
| `Evaluation episodes` | Number of policy episodes to run. | Running multiple trials. |
| `Max action delta` | Local safety clamp before sending actions. | Tune safety/speed. |
| `Dry run` | If checked, no motor commands are sent. | Uncheck only for real robot execution. |

### DP Open-Loop Test Parameters

DP Open-Loop Test is safe to run without a robot. It reads a local LeRobot v3 dataset, runs the local DP checkpoint on recorded observations, and compares predicted actions with recorded dataset actions.

| Parameter | What it does |
| --- | --- |
| `Policy checkpoint path` | DP `pretrained_model` folder to evaluate. |
| `LeRobot source/path` | LeRobot source used for dataset reader and policy APIs. |
| `LeRobot dataset root` | Existing LeRobot v3 dataset root, containing `meta/info.json`. |
| `Output directory` | Folder for metrics, CSV, plots, and reports. |
| `Front camera key` | Image key read from the dataset. |
| `Use gripper camera` | Requires and evaluates the gripper image key too. |
| `Gripper camera key` | Dataset/policy image key for gripper image. |
| `Task source` | Use dataset task text, or override all frames with the dialog text. |
| `Override task text` | Task text used when task source is override or dataset task is missing. |
| `Episode selection` | Evaluate all episodes, first N episodes, or explicit IDs. |
| `First N episodes` | Number used only for `First N episodes`. |
| `Explicit episode ids` | Comma-separated episode ids, e.g. `0,3,7`. |
| `Max frames per episode` | Limit per episode. `0` means no limit. |
| `Frame stride` | Evaluate every Nth frame. Higher stride is faster. |
| `Device` | Torch inference device. |
| `Use AMP` | Mixed precision for CUDA inference. |
| `Save plots` | Writes error/latency plots. |
| `Save sample images` | Saves a small number of evaluated front images. |

DP Open-Loop outputs:

- `open_loop_metrics.json`
- `open_loop_results.csv`
- `open_loop_report.md`
- `pred_actions.npy`
- `gt_actions.npy`
- `per_joint_mae.npy`
- `plots/per_joint_error_bar.png`
- `plots/latency_hist.png`
- `plots/pred_vs_gt_joint_<idx>_episode_<episode>.png`
- optional `sample_images/`

## DP3: RGBD To XYZRGB Point-Cloud Policy

DP3 uses a D455 RGBD camera, eye-to-hand calibration, and point clouds in the robot base frame. It can preserve RGB in point clouds, so exported data can be XYZRGB shape `(T, N, 6)`.

### DP3 Pipeline

1. Click `DP3` on the launch pad.
2. Choose RealSense serial, profile, and color format.
3. Use `Teleoperate` to test leader-to-follower control.
4. Use `Calibrate` to capture eye-to-hand samples and detect markers.
5. Use `Point Cloud` to solve extrinsics, capture a transformed/cropped cloud, and view it in Plotly.
6. Use `Record` to collect raw RGBD HDF5 episodes.
7. Use `Export` to convert raw RGBD episodes to DP3 zarr.
8. Use `Run Policy` for live robot execution.
9. Use `Open-Loop Test` to evaluate a DP3 checkpoint against exported zarr actions without robot/camera hardware.

### DP3 Camera Setup Parameters

| Parameter | What it does |
| --- | --- |
| `RealSense device` | Connected Intel RealSense camera serial. |
| `Stream profile` | Valid width/height/FPS combo supported for RGB and depth. |
| `Color format` | `bgr8` or `rgb8`; must be advertised by the profile. |

### DP3 Workspace Buttons

- `Teleoperate`: leader controls follower, no dataset recording.
- `Calibrate`: eye-to-hand capture mode.
- `Point Cloud`: solve/capture/view point cloud.
- `Record`: raw RGBD HDF5 recording for DP3.
- `Export`: raw RGBD to DP3 zarr.
- `Run Policy`: live DP3 policy on robot.
- `Open-Loop Test`: offline DP3 zarr action comparison.

### Teleoperate Parameters

| Parameter | What it does |
| --- | --- |
| `Follower port/id` | SO101 follower serial and ID. |
| `Leader port/id` | SO101 leader serial and ID. |
| `Calibrate follower` | Run follower calibration before connection. |
| `Calibrate leader` | Run leader calibration before connection. |

### Calibration Setup Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Output/save directory` | Calibration dataset folder with images, captures, intrinsics, marker detections. | Start a new calibration set. |
| `Follower port/id` | Follower used for FK and observations. | Port or robot ID changes. |
| `Leader port/id` | Leader used for calibration teleop. | Port or robot ID changes. |
| `URDF path` | Robot URDF for Pinocchio FK. | Robot kinematics file changes. |
| `End-effector frame` | FK frame used as gripper/tool frame. | URDF frame name differs. |
| `Marker type` | Currently AprilTag/ArUco pipeline. | Future marker type support. |
| `Dictionary` | Marker dictionary, e.g. `auto`, `DICT_APRILTAG_36h11`. | Detection fails or marker family known. |
| `Marker size in meters` | Physical marker side length. | Must match printed marker exactly. |
| `Save depth` | Save depth frame with each capture. | Useful for debugging. |
| `Robot calibrate` | Run robot calibration before session. | First setup or stale calibration. |

Calibration controls:

- `Freeze`: freeze available motors and pause calibration teleop.
- `Release`: release arm joints, resume arm teleop, keep grippers held.
- `Capture`: save latest RGB/depth, follower pose, FK result, and run marker detection.
- `Delete Last`: remove the most recent sample and rerun/rewrite detection outputs.
- `Finish`: stop calibration, disconnect robot devices, keep RealSense preview running.

Calibration gripper behavior:

- On start, leader and follower gripper positions are stored.
- Gripper commands are ignored during calibration teleop.
- Follower gripper remains held at the initial follower gripper position.

### Point Cloud Setup Parameters

| Parameter | What it does |
| --- | --- |
| `Camera serial`, `Width`, `Height`, `FPS`, `Color format` | Camera settings used by `test_d455_pointcloud_in_base.py`. Defaults come from the current DP3 camera setup. |
| `Calibration data dir` | Dataset folder passed to `solve_eye_to_hand.py --data-dir`. Must contain `captures.json` and `target2cam_result.json` if solving. |
| `Run solve first` | If checked, solve eye-to-hand before capture. If unchecked, existing extrinsics path must exist. |
| `Solve method` | OpenCV hand-eye method: `park`, `tsai`, `horaud`, `andreff`, or `daniilidis`. Different methods may produce slightly different extrinsics. |
| `Extrinsics path` | `base_T_camera.npy` used to transform camera points into robot base frame. Auto-updates from calibration data dir. |
| `Output dir` | Folder for captured point cloud files such as `pointcloud_base.npy`. |
| `Min depth` | Reject depth points closer than this, in meters. |
| `Max depth` | Reject depth points farther than this, in meters. |
| `Stride` | Pixel sampling stride before point generation. Larger is faster and sparser. |
| `Num points` | Number of sampled points saved for preview/debug. |
| `Enable workspace crop` | If checked, pass a 3D crop box. If off, workspace values are ignored. |
| `Workspace crop` | `xmin xmax ymin ymax zmin zmax` in robot base frame. Use to isolate the tabletop/work area. |
| `Viewer port` | Flask/Plotly viewer port, default `5003`. |
| `Open browser` | Open `http://127.0.0.1:<port>` after viewer starts. |

The app stops normal RealSense preview before point-cloud capture if camera access conflicts, then restarts it.

### DP3 Record Setup Parameters

DP3 Record creates raw RGBD HDF5 episodes at:

```text
DATASET_ROOT/raw_rgbd/episode_000000.hdf5
```

It can also optionally write a LeRobot RGB dataset for 2D DP compatibility, but the main DP3 data source is raw RGBD.

| Parameter | What it does |
| --- | --- |
| `Follower port/id` | Robot that receives teleop actions and provides observations. |
| `Leader port/id` | Teleop source. |
| `Camera serial`, `Camera width`, `Camera height`, `Camera fps` | D455 settings for RGBD recording. |
| `Color format` | RGB frame format. |
| `Dataset root` | Root folder for raw RGBD output. If it exists, the dialog asks Cancel or Overwrite. |
| `Number of episodes` | Target raw episode count. |
| `Episode time seconds` | Time limit for each recording episode. |
| `Reset time seconds` | Reset/rest time between episodes. |
| `Dataset fps` | Saved frame/action rate. |
| `Task text` | Stored in metadata and optional LeRobot dataset. |
| `URDF path` | Robot URDF used for FK. |
| `End-effector frame` | FK output frame for `base_T_gripper`. |
| `Robot calibrate` | Run follower calibration. |
| `Teleop calibrate` | Run leader calibration. |
| `Also write LeRobot/DP RGB dataset` | If checked, also writes RGB LeRobot v3 data. |
| `LeRobot root` | Output folder for optional LeRobot v3 RGB dataset. |
| `Use videos` | LeRobot RGB dataset video storage option. |

Raw HDF5 episode contents:

- `camera/rgb`
- `camera/depth`
- `robot/state`
- `robot/action`
- `robot/base_T_gripper`
- `meta/episode_ends`
- intrinsics and metadata JSON attributes

Record controls:

- `Record`: start current episode.
- `Next`: finish/save current episode or skip reset.
- `Re-record`: discard current in-progress episode, or delete latest saved raw episode when safe.
- `Pause`: pause recording/teleop.
- `Finish`: stop recording, disconnect devices, restart preview.

### Export Setup Parameters

Export converts raw RGBD HDF5 episodes into DP3 zarr.

| Parameter | What it does |
| --- | --- |
| `Raw RGBD dir` | Folder containing `episode_*.hdf5`. |
| `Output zarr path` | Destination zarr folder, e.g. `dataset_0/dp3_pointcloud.zarr`. |
| `Extrinsics path` | Eye-to-hand `base_T_camera.npy` or compatible extrinsics file. |
| `Overwrite` | Allows replacing an existing output zarr. |
| `Num points` | Number of points per frame in the exported `point_cloud`. Must match the policy/checkpoint later. |
| `Stride` | Pixel stride when converting depth image to point cloud. |
| `Min depth`, `Max depth` | Depth range filter in meters. |
| `Sample method` | `random` samples points randomly; `voxel-average` down-samples by voxel averaging. |
| `Voxel size` | Voxel side length for `voxel-average`. Ignored by `random`. |
| `Enable workspace crop` | If checked, crop points in robot base frame. |
| `Workspace crop` | `xmin xmax ymin ymax zmin zmax`, used only when crop is enabled. |

Expected zarr groups:

- `data/point_cloud`: `(T, N, 6)` for XYZRGB when color is preserved.
- `data/state`: robot state.
- `data/action`: robot action.
- `meta/episode_ends`: episode boundaries.

### DP3 Run Policy Parameters

| Parameter | What it does |
| --- | --- |
| `Checkpoint path` | DP3 checkpoint file, e.g. `.ckpt`. |
| `DP3 root` | Path containing the `diffusion_policy_3d` package. Default is bundled `3D-Diffusion-Policy-master/3D-Diffusion-Policy`. |
| `Follower port/id` | SO101 follower controlled by policy. |
| `Robot calibrate` | Run follower calibration before policy. |
| `Camera serial`, `Camera width`, `Camera height`, `Camera fps` | Live D455 camera settings. |
| `Color format` | RGB color format. |
| `Extrinsics path` | `base_T_camera.npy` for live point-cloud transform. |
| `Num points` | Live point count. Must match checkpoint point count. |
| `Min depth`, `Max depth` | Live depth filter. |
| `Stride` | Pixel stride for live point-cloud generation. |
| `Enable workspace crop` | Crop live point cloud if checked. |
| `Workspace crop` | Base-frame crop bounds. |
| `Sample method` | `random` or `voxel-average`. |
| `Voxel size` | Voxel size for `voxel-average`. |
| `Control FPS` | Policy/control loop frequency. |
| `Duration seconds` | Episode time limit. |
| `Number of policy episodes` | How many policy episodes to run. |
| `Device` | Torch device, e.g. `cuda:0`. |
| `Num inference steps` | Diffusion sampling steps. More steps may improve quality but increases latency. |
| `Max action delta` | Safety clamp before robot action. |
| `Dry run` | If checked, logs actions without moving robot. |

DP3 live policy behavior:

- The worker owns RealSense during policy run and emits RGB/depth frames to the GUI.
- If checkpoint expects `[N, 6]`, XYZRGB is used.
- If checkpoint expects `[N, 3]`, RGB is truncated and ignored.
- After each episode, motors are released for manual reset when supported.

### DP3 Open-Loop Test Parameters

DP3 Open-Loop Test reads an exported DP3 zarr dataset and compares checkpoint predictions against zarr actions. It does not open RealSense and does not connect to robot motors.

| Parameter | What it does |
| --- | --- |
| `DP3 checkpoint .ckpt` | Checkpoint to evaluate. |
| `DP3 root` | Source root for DP3 policy package. |
| `Exported zarr path` | Existing zarr from Export. |
| `Output directory` | Metrics/report/plots folder. |
| `Device` | Torch inference device. |
| `Num inference steps` | Diffusion inference steps for evaluation. |
| `Episode selection` | All, first N, or explicit episode IDs. |
| `First N episodes` | Number used for first-N mode. |
| `Explicit episode ids` | Comma-separated zarr episode indices. |
| `Max frames per episode` | Limit per episode. `0` means no limit. |
| `Frame stride` | Evaluate every Nth frame. |
| `Save plots` | Write error/latency plots. |

DP3 open-loop uses the checkpoint `n_obs_steps`, so the first few frames of each episode may warm up history before producing evaluated action rows.

## Open-Loop Result Interpretation

DP, DP3, and VLA open-loop tests all write similar outputs.

Important files:

- `open_loop_metrics.json`: main summary. Check this first.
- `open_loop_results.csv`: one row per evaluated or skipped frame.
- `open_loop_report.md`: human-readable report.
- `pred_actions.npy`: predicted actions.
- `gt_actions.npy`: ground-truth dataset actions.
- `per_joint_mae.npy`: per-joint mean absolute error.
- `plots/per_joint_error_bar.png`: which joints have high average error.
- `plots/pred_vs_gt_joint_<idx>_episode_<episode>.png`: predicted vs ground-truth trajectory for one joint.
- `plots/latency_hist.png`: inference latency distribution.
- `sample_images/`: optional sampled input images.

Metrics:

- `mean_l1_action_error`: average sum of absolute joint errors. Lower is better.
- `mean_mse_action_error`: average squared error. Penalizes large mistakes.
- `rmse_action_error`: square root of MSE, in action units.
- `per_joint_mean_absolute_error`: per-joint absolute error. Useful for finding bad joints or gripper mismatch.
- `gripper_action_error`: last joint error if action vector includes gripper as the last dimension.
- `mean_inference_latency_ms`: average inference time.
- `p95_inference_latency_ms`: worst-normal latency. Use it to judge real-time risk.
- `error_frame_count` or `skipped_frame_count`: frames not evaluated due to data/server/model errors.

How to read plots:

- `latency_hist.png`: most bars should stay below your control period. Example: at 5 FPS, control period is 200 ms.
- `pred_vs_gt_joint_*.png`: predicted line should roughly follow ground truth. Large offsets or reversed trends mean policy/data mismatch.
- `per_joint_error_bar.png`: a single tall bar can indicate wrong action order, wrong units, or gripper mismatch.

Open-loop evaluation is useful but limited. It checks fixed recorded observations. It does not prove closed-loop robot success because robot state changes under policy actions in real execution.

## VLA: Remote Policy Evaluation And Report

VLA is the task/report workflow for recent VLA deployment and inference. It uses a remote HTTP policy server as the runnable backend. The GPU server never directly controls motors. Ubuntu captures observations, receives actions, clamps them locally, and only then sends actions to the SO101 follower when dry run is off.

### VLA Network Architecture

1. GPU server runs `vla_policy_server.py` on localhost, usually port `5556`.
2. Mac opens an SSH local forward from its LAN interface to GPU localhost.
3. Ubuntu/eai10 connects to the Mac LAN IP.
4. Ubuntu sends image, SO101 state, and task to `/predict`.
5. GPU server returns action or action chunk.
6. Ubuntu clamps and optionally sends the action to the follower.

GPU server example:

```bash
cd /root/camCalibration_zyx-v2/eai10
HF_HUB_OFFLINE=1 python3 vla_policy_server.py \
  --model-id lerobot/pi05_base \
  --local-model-path /root/camCalibration_zyx-v2/eai10/pretrained/pi05_base \
  --lerobot-root /root/camCalibration_zyx-v2/eai10/lerobot_source \
  --paligemma-path /root/camCalibration_zyx-v2/eai10/pretrained/paligemma-3b-pt-224 \
  --host 127.0.0.1 \
  --port 5556 \
  --device cuda \
  --dtype bfloat16
```

XVLA example:

```bash
HF_HUB_OFFLINE=1 python3 vla_policy_server.py \
  --model-id lerobot/xvla-base \
  --local-model-path /root/camCalibration_zyx-v2/eai10/pretrained/xvla-base \
  --lerobot-root /root/camCalibration_zyx-v2/eai10/lerobot_source \
  --host 127.0.0.1 \
  --port 5556 \
  --device cuda \
  --dtype bfloat16
```

Mac SSH bridge:

```bash
ipconfig getifaddr en0
caffeinate -dimsu ssh -i ~/.ssh/id_ed25519 -p 20016 -N -g \
  -L '*:5556:127.0.0.1:5556' \
  root@183.222.230.88
```

Ubuntu health test:

```bash
curl http://MAC_LAN_IP:5556/health
```

### VLA Policy Server Parameters

| CLI parameter | What it does |
| --- | --- |
| `--model-id` | Model/report id, e.g. `lerobot/pi05_base` or `lerobot/xvla-base`. |
| `--policy-path` | Optional local pretrained/checkpoint folder. Kept for pi0-compatible use. |
| `--local-model-path` | Local downloaded model folder for the selected model id. |
| `--lerobot-root` | GPU-side LeRobot source path. Required. |
| `--pi0-base-path` | Optional local base model folder for LoRA adapters. |
| `--paligemma-path` | Optional local PaliGemma folder; redirects `google/paligemma-3b-pt-224` offline. |
| `--host` | Usually `127.0.0.1` because Mac forwards into it. |
| `--port` | Server port, default `5556`. |
| `--device` | GPU/CPU device, usually `cuda`. |
| `--dtype` | `bfloat16`, `float16`, or `float32`. |
| `--task-default` | Default task if request task is empty. |

Endpoints:

- `GET /health`: reports ready state, model id, local model path, device, dtype, image key, and errors.
- `POST /predict`: accepts JPEG base64 image, 6-value state, task text, optional reset flag; returns action/actions and latency.

### VLA Workspace Pipeline

1. Click `VLA` on the launch pad.
2. Select the front RealSense camera for preview.
3. Workspace opens with front RGB preview and optional gripper camera.
4. Use `Setup / Server` to set only the Mac bridge host, port, and HTTP timeout.
5. Use `Record` to collect LeRobot v3 demonstrations for future VLA fine-tuning.
6. Use `Run Policy` for closed-loop remote evaluation.
7. Use `Open-Loop Test` to evaluate a recorded dataset against the remote server without robot motors.
8. Use `Save Report` or Finish to write the task 8 report artifacts.

The GUI does not choose the model. To switch between pi0, pi0.5, XVLA, SmolVLA, or another compatible VLA, change the command running on the GPU server while keeping the same HTTP API.

### VLA Setup / Server Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Mac bridge host` | Mac LAN IP reachable from Ubuntu, e.g. `192.168.110.70`. | Mac IP changes. |
| `Mac bridge port` | Forwarded port, usually `5556`. | You run server/bridge on another port. |
| `HTTP timeout seconds` | Timeout for `/health` and `/predict`. | Network/server latency changes. |
| `Test Connection` | Calls `GET /health` and shows the server payload. | Verify bridge/server before running. |

### VLA Record Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `LeRobot source/path` | Local LeRobot source for recording helpers. | Import/version changes. |
| `Follower port/id` | SO101 follower that mirrors leader teleop during recording. | Recording demonstrations. |
| `Leader port/id` | SO101 leader for VLA record mode. | Recording demonstrations. |
| `Robot calibrate` | Run follower calibration where applicable. | Calibration changed. |
| `Teleop calibrate` | Run leader calibration where applicable. | Recording setup changed. |
| `Task instruction` | Text instruction sent to VLA server and saved in datasets/reports. | Task changes. |
| `Dataset repo id` | LeRobot v3 dataset id for VLA record. | Recording a new dataset. |
| `Dataset root` | LeRobot v3 dataset folder for VLA record. | New task/dataset. |
| `Dataset FPS` | Demonstration record frequency. | Data rate changes. |
| `Record episodes` | Number of VLA demonstration episodes. | Dataset size changes. |
| `Front image key` | LeRobot image key for the front RGB stream. | Match dataset conventions. |
| `Use videos` | LeRobot video storage option. | Dataset storage choice. |

### VLA Run Policy Parameters

| Parameter | What it does | Adjust when |
| --- | --- | --- |
| `Follower port/id` | SO101 follower for closed-loop execution. | Real robot run. |
| `Robot calibrate` | Run follower calibration where applicable. | Calibration changed. |
| `Task instruction` | Text instruction sent to the VLA server. | Task changes. |
| `Evaluation trials` | Number of closed-loop trials for success/fail/skip counting. | Need 10+ trials for report. |
| `Episode duration seconds` | Time limit per closed-loop trial. | Task needs longer/shorter attempts. |
| `Control FPS` | Frequency of remote inference and action send. | Balance latency and control smoothness. |
| `Max action delta` | Local clamp around current robot state. | Tune real robot safety. |
| `Dry run` | If checked, log actions but do not move robot. | First tests should keep it checked. |
| `Evaluation log directory` | Closed-loop report/output folder. | Start a new evaluation run. |

### VLA Record

VLA Record writes a LeRobotDataset v3 RGB dataset for future GPU-server fine-tuning.

It records:

- `observation.images.front`,
- `observation.state`,
- `action`,
- task text,
- episode metadata.

Controls match DP:

- `Record`, `Next`, `Re-record`, `Pause`, `Finish`.

### VLA Run Policy

Closed-loop VLA Run Policy:

- checks `/health`,
- connects follower,
- opens RealSense and optional gripper camera,
- sends JPEG RGB, 6-joint state, and task text to `/predict`,
- clamps returned action locally,
- sends action only if dry run is off,
- releases follower motors for manual reset at review state,
- lets user mark `Success`, `Fail`, or `Skip`,
- writes VLA report artifacts.

Closed-loop controls:

- `Run`: start/resume current trial.
- `Next`: end current trial early and enter review.
- `Pause`: pause action sending.
- `Finish`: stop evaluation and disconnect.
- `Mark Success`, `Mark Fail`, `Mark Skip`: count trial result.
- `Save Report`: write or print latest report path.

Closed-loop outputs:

- `vla_eval_log.json`
- `vla_report.md`
- `images/trial_XXXX_start.png`

Important metrics:

- success rate,
- average latency,
- mean action delta,
- max action delta observed,
- clamp count,
- per-trial result table.

### VLA Open-Loop Test Parameters

VLA Open-Loop Test is safe without a robot. It reads a local LeRobot v3 dataset, sends recorded image/state/task to the remote VLA server, receives predicted action, and compares it with dataset action.

| Parameter | What it does |
| --- | --- |
| `Mac bridge host` | Mac LAN IP for the remote server bridge. |
| `Mac bridge port` | Bridge/server port, usually `5556`. |
| `Test Connection` | Calls `GET /health`. |
| `Dataset root` | Local LeRobot v3 dataset to evaluate. Must contain `meta/info.json`. |
| `Output directory` | Metrics/report/plots folder. |
| `Episode selection` | All, first N, or explicit episode IDs. |
| `First N episodes` | Number used for first-N mode. |
| `Explicit episode ids` | Comma-separated IDs. |
| `Max frames per episode` | Limit per episode. `0` means no limit. |
| `Frame stride` | Evaluate every Nth frame. |
| `Task source` | Use dataset task text or override. |
| `Override task text` | Task sent when override mode is selected or dataset task is missing. |
| `HTTP timeout seconds` | Timeout for server requests. |
| `Save plots` | Save error and latency plots. |
| `Save sample images` | Save sample input frames. |

VLA open-loop auto-detects the image key:

1. Prefer `observation.images.front`.
2. Otherwise choose the first key starting with `observation.images`.

### VLA Model Download And Future Models

Download on any machine with Hugging Face access, then copy/upload to the GPU server:

```bash
mkdir -p ~/Desktop/vla_models
huggingface-cli download lerobot/pi05_base \
  --local-dir ~/Desktop/vla_models/pi05_base \
  --local-dir-use-symlinks False

huggingface-cli download lerobot/xvla-base \
  --local-dir ~/Desktop/vla_models/xvla-base \
  --local-dir-use-symlinks False
```

Upload example:

```bash
scp -P 20016 -i ~/.ssh/id_ed25519 -r ~/Desktop/vla_models/pi05_base \
  root@183.222.230.88:/root/camCalibration_zyx-v2/eai10/pretrained/pi05_base
```

For a future model such as SmolVLA:

1. Download/copy the model snapshot or fine-tuned checkpoint to the GPU server.
2. Start `vla_policy_server.py` with the new `--model-id` and local path.
3. Keep `/predict` compatible: image JPEG, 6-value SO101 state, task text in, 6-value SO101 action out.
4. In the GUI, only update `Setup / Server` if the host, port, or timeout changed.
5. If the model uses a dependency such as PaliGemma, download that dependency locally and pass the matching server argument.

Base models are useful for plumbing tests. For reliable real robot control, use a model or adapter fine-tuned for your SO101 action space and camera keys.

## Training Parameter Notes

DP example training:

```bash
PYTHONPATH=src lerobot-train \
  --dataset.repo_id=local/so101_rgb_front \
  --dataset.root=/path/to/lerobot_v3 \
  --policy.type=diffusion \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --output_dir=/path/to/outputs/train/dp_run \
  --job_name=dp_run \
  --batch_size=64 \
  --num_workers=4 \
  --steps=10000 \
  --save_checkpoint=true \
  --save_freq=5000 \
  --log_freq=100 \
  --wandb.enable=false
```

Common meanings:

- `dataset.repo_id`: logical dataset id stored by LeRobot.
- `dataset.root`: local dataset folder.
- `policy.type=diffusion`: 2D Diffusion Policy.
- `policy.device`: training device.
- `policy.use_amp`: mixed precision training.
- `output_dir`: checkpoint output root.
- `batch_size`: samples per optimization step.
- `steps`: total optimization steps.
- `save_freq`: checkpoint interval.
- `num_workers`: dataloader worker count.

DP3 training is not launched by this GUI. The GUI prepares zarr data. Train DP3 using the bundled `3D-Diffusion-Policy-master/3D-Diffusion-Policy` environment and point the training config/dataset path to the exported zarr.

VLA training is also not launched by this GUI. The GUI records LeRobot v3 datasets and runs the remote policy server you started on the GPU machine. Fine-tune on the GPU server, then run that server with the resulting checkpoint or adapter.

## Safety Checklist

Before disabling dry run:

1. RealSense preview is correct.
2. Robot state reads correctly.
3. The correct checkpoint/model is loaded.
4. Camera keys match checkpoint training.
5. Policy output is 6 SO101 joint values.
6. Max action delta is conservative.
7. Emergency stop is ready.
8. Workspace is clear.

Policy workers stop sending actions on errors. Closed-loop DP, DP3, and VLA release follower motors for manual reset after an episode where supported.

## Troubleshooting

RealSense timeout or `frame did not arrive within 10000`:

- Close RealSense Viewer or any other process using the camera.
- Stop GUI preview and restart it.
- Lower profile to `640x480 @ 30fps`.
- Replug through a stable USB3 port.
- Wait a few seconds after stopping preview before starting point-cloud, record, or policy mode.

RealSense resource busy:

- Another pipeline owns the D455.
- The GUI usually stops preview before record/policy/point-cloud capture. If it still fails, wait and retry.

OpenCV `Camera index out of range` or `/dev/video0` cannot open:

- This is the optional gripper camera source, not the front RealSense serial.
- In DP or VLA Launch Pad camera setup, turn off `Use gripper preview camera` if you only need the front RealSense.
- If you do need the gripper camera, check the real device with `ls /dev/video*` and set `Gripper preview source` / `Gripper source` to the correct index or device path.
- A missing or wrong gripper source should log an error and stop that preview thread without closing the app.

CUDA unavailable but `nvidia-smi` shows GPUs:

- Check the exact Python environment used to launch the GUI.
- Check `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"`.
- The GUI defaults `CUDA_VISIBLE_DEVICES=0`.
- Use `EAI_LEARNING_CUDA_VISIBLE_DEVICES=1` for GPU 1.
- If PyTorch is CPU-only or incompatible, reinstall a CUDA-enabled torch build in the LeRobot environment.

LeRobot import mismatch:

- Use `eai10/lerobot_source` in dialogs if you want the bundled source.
- Use `installed` if your conda environment has the correct installed LeRobot.
- For DP policy, the app logs the resolved import path and `control_utils` file.

DP image key error:

- Check the checkpoint input features in the log.
- Set `Front camera key` to the checkpoint key, commonly `observation.images.front`.
- Enable gripper camera only if the checkpoint expects the gripper key.

DP3 point count/channel mismatch:

- Export `Num points` must match the DP3 checkpoint expected point count.
- If checkpoint expects 6 channels, export/use XYZRGB.
- If checkpoint expects 3 channels, RGB is ignored.

VLA server unreachable:

- On GPU server, confirm `vla_policy_server.py` is running.
- On Mac, confirm SSH tunnel is running and listening on the requested port.
- On Ubuntu, run `curl http://MAC_LAN_IP:5556/health`.
- Make sure the VLA dialog `Mac bridge host` is the current Mac LAN IP, not an old IP.

VLA open-loop dataset tries Hugging Face:

- Use a real local LeRobot v3 dataset root, not just `local/name`.
- The folder must contain local `meta/`, `data/`, and if video-backed, local `videos/`.
- Open-loop is offline-only and will not download datasets.

Existing dataset root warning:

- DP3 Record asks whether to cancel or overwrite if `Dataset root` exists.
- Overwrite deletes that dataset folder before recording starts.
- For safety, choose a new dataset root for new collection runs.

## Quick Usage Recipes

DP record:

1. Launch app.
2. Click `DP`.
3. Select camera, robot ports, task, dataset root.
4. In workspace click `Record`.
5. Use `Record`, `Next`, `Re-record`, `Pause`, `Finish`.
6. Train LeRobot DP from the saved LeRobot dataset.

DP run policy:

1. Click `Run Policy` in DP workspace.
2. Select local `pretrained_model` folder.
3. Confirm camera key matches checkpoint.
4. Start with `Dry run` checked.
5. Uncheck dry run only after logs/action shapes look correct.

DP open-loop:

1. Click `Open-Loop Test` in DP workspace.
2. Select DP checkpoint and LeRobot dataset root.
3. Choose episode range and stride.
4. Check `open_loop_metrics.json` and plots.

DP3 full path:

1. DP3 camera setup.
2. Calibrate eye-to-hand.
3. Point Cloud solve/capture/view.
4. Record raw RGBD.
5. Export DP3 zarr.
6. Open-loop test checkpoint against zarr.
7. Run live policy after dry-run checks.

VLA closed-loop:

1. Start `vla_policy_server.py` on GPU server.
2. Start Mac SSH tunnel.
3. `curl http://MAC_LAN_IP:5556/health` from Ubuntu.
4. Click `VLA`, set host/port/model/task.
5. Run dry-run trials first.
6. Mark success/fail/skip and save report.

VLA open-loop:

1. Keep GPU server and Mac tunnel running.
2. Click `Open-Loop Test` in VLA workspace.
3. Select local LeRobot dataset root.
4. Choose frame stride/max frames.
5. Inspect metrics, CSV, plots, and report.
