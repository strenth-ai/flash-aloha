# PiperX camera calibration (operator-run)

Run these commands yourself from the repository root. Stop the camera server before
the camera steps: each calibration script opens the RealSense color stream itself,
at 640×480. Stop every arm controller before connecting to CAN. Use `--backend piperx` for PiperX. The capture tool enters teaching mode and
leaves teaching mode before closing; it does not run the ARX homing workflow.

This checkout has two RealSense cameras, named in
`src/config/cameras/cam_config.yaml`: `top` is published as `video_overhead`, and
`wrist` is published as `video_left`. There is no right-wrist camera.
Use `calibration/masking/piperx/masking.yaml` for PiperX calibration.

Do the camera steps in this order:

1. Intrinsics for `video_overhead`, then `video_left`.
2. Wrist-camera pose on the left end effector.
3. Left arm base in the overhead camera.

## What to have ready

| Item | Used for | Exact pattern the scripts assume |
| --- | --- | --- |
| ChArUco board | Intrinsics only | 12 × 8 **squares**, square side **20 mm**, ArUco marker side **15 mm**, dictionary **DICT_5X5_250**. One A4 sheet, landscape |
| Checkerboard | Wrist and overhead extrinsics | **10 × 7 inner corners** (11 × 8 squares), square side **20 mm**. One A4 sheet, landscape |
| Both RealSense cameras connected | All camera steps | Serials already in `cam_config.yaml` |
| Flat, rigid backing | Both boards | Tape each print to a stiff panel so it cannot bend |
| Left arm, motor power on | Extrinsics | SocketCAN `can0` (PiperX) |
| A display | Every step that opens a window | Click the OpenCV window before pressing keys |

Print each board at 100% scale on one A4 sheet in landscape. Do not fit to page.
Measure one square with a ruler: both squares must be 20 mm. The two prints are
different boards; one cannot stand in for the other.

The PiperX extrinsic tool uses teaching mode while you guide the arm by hand.
Support the arm at startup and shutdown.

A camera-settings file (`calibration/camera_params.npz`) is not an input to these
steps. Recording still runs at 640×480 without it.

## 1. Camera intrinsics

Stop the camera server. The ChArUco board is the only target in this step. The arm
stays still; this script does not connect to it.

```bash
python scripts/cameras/camera_int.py --camera_name video_overhead --config-dir calibration/masking/piperx
python scripts/cameras/camera_int.py --camera_name video_left --config-dir calibration/masking/piperx
```

Each command opens that RealSense at 640×480, shows `Checkerboard Capture`, then
solves. In the window:

| Key | Action |
| --- | --- |
| `s` | Save the current view |
| `q` | Stop capturing and solve the views already saved |

Save up to 20 views. Solving needs at least 4 views that each contain more than 3
detected ChArUco corners. Hold the board at different distances and angles, and
place it toward the edges and corners of the image as well as the center. Keep the
whole board sharp and inside the frame. A view the detector misses is printed and
skipped.

Outputs, next to the images that produced them:

- `calibration/masking/piperx/video_overhead_intri_imgs/video_overhead_intrinsics.npy`
- `calibration/masking/piperx/video_left_intri_imgs/video_left_intrinsics.npy`

`video_right` is refused. Width and height must stay 640×480.

## 2. Wrist camera on the end effector

Stop the camera server. Fix the **checkerboard** in the scene and leave it there
for every view. The PiperX backend enters teaching mode for hand-guided capture.

```bash
.venv/bin/python scripts/setup/calibrate_masking.py wrist-camera --arm left --backend piperx --masking-config calibration/masking/piperx/masking.yaml
```

That opens the arm through `can0` (use `--can-interface` if on another CAN port).

Guide the arm by hand so the wrist camera sees the full checkerboard. Click the
`Masking calibration` window:

| Key | Action |
| --- | --- |
| `s` | Save this view and the arm pose |
| `q` | Finish capturing and solve |

The default is 15 views, and the solver needs at least 3 in which the board is
found. Rotate the wrist about more than one axis between views, and change the
distance. A view whose board is not detected is skipped. When the window closes,
the tool leaves teaching mode and disconnects.

Output: `calibration/masking/piperx/robot_video_left_hand/video_left_ee_to_camera.npy`

## 3. Arm base in the overhead camera

Stop the camera server. Step 2 must already have written the wrist-camera file.
Use the same checkerboard. Each saved view must show that board, complete, in the
overhead camera and the wrist camera at the same time.

```bash
.venv/bin/python scripts/setup/calibrate_masking.py overhead --arm left --backend piperx --masking-config calibration/masking/piperx/masking.yaml
```

The PiperX backend enters teaching mode. The window shows both cameras side by side.
`s` saves both images and the arm pose; `q` finishes. The default is 5 views, and
each view needs the board in both cameras. Move the arm between views and keep the
board still. The printout includes the translation spread across views, in metres.
The tool leaves teaching mode and disconnects when the window closes.

Output: `calibration/masking/piperx/head-to-robot_video_left_hand/head_to_robot_base.npz`

To recompute either extrinsic result from views already on disk, add `--solve-only`.
That path does not open a camera or an arm.

## Start pose

PiperX collection uses teaching mode. Local Pi0.5 rollout holds the freshly
measured joint and gripper positions at startup; no saved start-pose file is
required. See [pi_rollout/README.md](../pi_rollout/README.md).

## After calibration

Projected masks stay unavailable until both intrinsic files and both extrinsic
files exist. Tune the PiperX mask with `scripts/setup/tune_masking.py` on a recorded
episode, then use the same calibrated mask for dataset conversion and live inference.

To look at a projected mask on a recorded episode, set `data.masking_strategy` in
a training recipe and run
`python scripts/visualize.py episode --data-dir EPISODE --training-config RECIPE`.
The file list and the mask conventions are in
[calibration/masking/README.md](../calibration/masking/README.md).
