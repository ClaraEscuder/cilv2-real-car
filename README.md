# Autonomous driving with CIL++ on a real car

End-to-end imitation learning to drive a small real car autonomously, using a **single front camera**.
This repository contains the code we wrote for **Assignment 6** (Team 04), where we adapted the
multi-view **CIL++** model to work with one camera on a real RC-scale car, collected our own data by
teleoperation, augmented it, and ran the model live on the car through ROS2.

The model itself is based on the **CILv2_multiview** architecture from:

> Xiao, Y., Codevilla, F., Porres, D., López, A. M. (2023).
> *Scaling Vision-based End-to-End Driving with Multi-View Attention Learning*. arXiv:2302.03198.

The scripts here are the parts we built on top of that base repository: the data pipeline
(collection, conversion and augmentation) and the ROS2 nodes that run the car and the model.

---

## How the pieces fit together

The project goes through four stages, and the scripts are grouped by stage:

1. **Data collection (on the car, ROS2):** we drive the car with a joystick while the camera and the
   controls are recorded into a ROS2 bag.
2. **Data processing:** we extract the bag into images + labels and convert everything to the format
   the CIL++ training expects.
3. **Data augmentation:** we mirror, simulate low light, replicate the rare scenarios and extract the
   restart frames, to balance the dataset.
4. **Inference (on the car):** the trained model runs in real time and drives the car by itself.

---

## Repository structure

```
.
├── README.md
├── data_collection/
│   ├── joystick_ros_auto.py
│   ├── camera_node.py
│   └── car_control_node.py
├── data_processing/
│   ├── extract_bag.py
│   └── convert_dataset_to_cilv2.py
├── data_augmentation/
│   ├── mirror_datasets.py
│   ├── histogram_matching_parallel.py
│   ├── augment_datasets.py
│   └── extract_rearranques.py
└── inference/
    ├── cilv2_wrapper.py
    └── cilv2_ros_coche_mem.py
```

---

## Scripts

### Data collection (on the car)

**`joystick_ros_auto.py`** — Reads the joystick and publishes the human controls so we can teleoperate
the car while recording. It publishes acceleration (gas `RT` minus brake `LT`) on `/acceleration` and
steering on `/steering`. Button **Y** toggles between manual and autonomous mode: in autonomous mode
it stops publishing, so the model takes over the control. The steering uses an exponential curve
(`STEERING_EXP = 5`) for finer control near the centre.

**`camera_node.py`** — Grabs frames from the camera (`/dev/video0`) at 300×300 and publishes them as
a compressed JPEG image on `/rgb_cam`, roughly every 0.05 s (about 20 fps), using a BEST_EFFORT QoS so
it always sends the latest frame.

**`car_control_node.py`** — Takes the acceleration and steering (coming either from the joystick or
from the model) and turns them into real motor commands for the car (through `Rosmaster_Lib`). The
speed is computed as `acceleration × MAX_SPEED` and the steering as `−steering × STEERING_RANGE`. It
also reads the real speed back from the car and publishes it on `/speed`, and publishes `/direction`
fixed at `0` (LaneFollow). This is the control node we describe in the report.

### Data processing

**`extract_bag.py`** — Reads a recorded ROS2 bag and produces a dataset: it syncs the latest
acceleration, steering, speed and direction with each camera frame, saves the frames as JPGs in
`images/`, and writes a `labels.csv` with `timestamp, image_file, acceleration, steering, speed,
direction`.
Usage: `python3 extract_bag.py --bag <path_to_bag> --output <dataset_folder>`

**`convert_dataset_to_cilv2.py`** — Converts that `labels.csv` + `images/` dataset into the format the
CIL++ training expects: a single `episode_001/` folder with `img1_<timestamp>.png` images and one
`cmd_fix_bus_<timestamp>.json` per frame (with speed, steer, acceleration and direction). By default it
forces `direction = 4.0` (LaneFollow).
Usage: `python3 convert_dataset_to_cilv2.py --input <dataset> --output <cilv2_dataset>`

### Data augmentation

**`mirror_datasets.py`** — Flips each image horizontally and inverts the sign of the steering in the
JSON labels. This is how we turn recordings of one lane/direction into the equivalent ones on the
correct lane, without recording again. The speed and acceleration are left untouched.

**`histogram_matching_parallel.py`** — Creates low-light versions of the datasets. It computes the
colour distributions (CDFs, one per RGB channel) of some low-light reference recordings, builds the
look-up tables and remaps the pixels of each target dataset so its colours match that reference. The
labels are copied unchanged (a darker image does not change the trajectory). It runs in parallel with
`multiprocessing` and saves the result with the suffix `_poca_luz_cilv2`.

**`augment_datasets.py`** — Gives weight to the scarce scenarios: it duplicates the overtake datasets
(suffix `_duplicado_cilv2`) and replicates the recovery datasets by repeating their frames until
reaching `TARGET_FRAMES = 12000` (suffix `_x12000_cilv2`).

**`extract_rearranques.py`** — Extracts only the "pure restart" frames (speed `< 0.02` **and**
acceleration `>= 0.8`) from the stopped-pedestrian datasets and multiplies them (default ×50), using
unique timestamp offsets so the dataloader treats each copy as a separate frame. This reinforces the
behaviour of starting again after a stop.
Usage: `python3 extract_rearranques.py --base_dir <folder> --output <folder> --multiply 50`

### Inference (on the car)

**`cilv2_wrapper.py`** — A wrapper around the CIL++ model for inference. It loads the config and the
weights, normalises the image and the speed, encodes the direction (one-hot, 4 or 6 commands) and runs
the model. It accepts **either a single image or a list of images**: when it gets a list (the temporal
memory version), it reuses the multi-view encoder of CIL++ to process several frames at once. It
returns the predicted `steer` and `acceleration`.

**`cilv2_ros_coche_mem.py`** — The ROS2 inference node **with temporal memory**. It keeps a fixed-size
frame buffer (`deque`) of size `STEP_INTERVAL × (INPUT_FRAMES − 1) + 5 = 20 × 2 + 5 = 45`. It waits for
a warmup (it needs about 41 frames before it can predict) and then, on each new camera frame, it picks
3 frames spaced 20 steps apart (the last one, the one 20 back and the one 40 back, i.e. the last two
seconds), runs the model, and publishes the acceleration and steering. It subscribes to `/rgb_cam`,
`/speed` and `/direction`.

---

## Requirements

- **Python 3** and the original **CILv2_multiview** repository (the wrapper imports `configs`,
  `network.models_console` and `dataloaders.transforms` from it).
- **ROS2** with `rclpy`, `sensor_msgs`, `std_msgs`, `geometry_msgs`, `cv_bridge` and `rosbag2_py`.
- **PyTorch** and **torchvision** (with CUDA for inference on the car's GPU).
- **NumPy**, **Pillow** and **OpenCV** (`opencv-python`).
- Car-specific libraries: `Rosmaster_Lib` (motor control) and `Custom_Joystick` (joystick reader).

---

## Authors

Team 04 — Clara Escuder, Hector Marchiori, Héctor Salgado.
