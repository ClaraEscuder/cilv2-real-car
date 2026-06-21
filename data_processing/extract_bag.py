#!/usr/bin/env python3
"""
extract_bag.py
Extrae imágenes y controles de un ROS2 bag y genera:
  dataset/
  ├── images/      ← JPGs numerados
  └── labels.csv   ← timestamp, image_file, acceleration, steering, speed, direction

Uso:
  python3 extract_bag.py --bag ~/rosbag_coche_real --output ~/dataset
"""

import argparse
import csv
import os
import numpy as np
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

TOPIC_CAM   = "/rgb_cam"
TOPIC_ACCEL = "/acceleration"
TOPIC_STEER = "/steering"
TOPIC_SPEED = "/speed"
TOPIC_DIR   = "/direction"


def open_bag(bag_path: str):
    storage_options  = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader


def get_type_map(reader):
    return {info.name: info.type for info in reader.get_all_topics_and_types()}


def extract(bag_path: str, output_dir: str):
    images_dir = Path(output_dir) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    reader   = open_bag(bag_path)
    type_map = get_type_map(reader)

    filter_topics = rosbag2_py.StorageFilter(
        topics=[TOPIC_CAM, TOPIC_ACCEL, TOPIC_STEER, TOPIC_SPEED, TOPIC_DIR]
    )
    reader.set_filter(filter_topics)

    last_accel = 0.0
    last_steer = 0.0
    last_speed = 0.0
    last_dir   = 0
    frame_idx  = 0
    rows       = []

    print(f"Leyendo bag: {bag_path}")
    print(f"Salida:      {output_dir}")

    while reader.has_next():
        topic, raw, timestamp_ns = reader.read_next()
        msg_type = get_message(type_map[topic])
        msg      = deserialize_message(raw, msg_type)

        if topic == TOPIC_ACCEL:
            last_accel = float(msg.vector.x)

        elif topic == TOPIC_STEER:
            last_steer = float(msg.vector.z)

        elif topic == TOPIC_SPEED:
            last_speed = float(msg.data)

        elif topic == TOPIC_DIR:
            last_dir = int(msg.data)

        elif topic == TOPIC_CAM:
            import cv2
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                print(f"  [WARN] frame {frame_idx} no decodificable, saltando.")
                continue

            img_name = f"{frame_idx:06d}.jpg"
            cv2.imwrite(str(images_dir / img_name), frame)

            rows.append({
                "timestamp":    timestamp_ns,
                "image_file":   img_name,
                "acceleration": round(last_accel, 6),
                "steering":     round(last_steer, 6),
                "speed":        round(last_speed, 6),
                "direction":    last_dir,
            })

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"  {frame_idx} frames extraídos...")

    csv_path = Path(output_dir) / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "image_file", "acceleration", "steering", "speed", "direction"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ Extracción completada:")
    print(f"  Frames:   {frame_idx}")
    print(f"  CSV:      {csv_path}")
    print(f"  Imágenes: {images_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag",    required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    extract(
        bag_path=os.path.expanduser(args.bag),
        output_dir=os.path.expanduser(args.output),
    )

if __name__ == "__main__":
    main()