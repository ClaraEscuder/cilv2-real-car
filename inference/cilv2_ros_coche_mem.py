#!/usr/bin/env python3
import os
import torch
from collections import deque

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32, Int32
from geometry_msgs.msg import Vector3Stamped

from cilv2_wrapper import CILv2Wrapper
from cv_bridge import CvBridge

ENCODER_INPUT_FRAMES_NUM = 3
ENCODER_STEP_INTERVAL    = 20
BUFFER_SIZE              = ENCODER_STEP_INTERVAL * (ENCODER_INPUT_FRAMES_NUM - 1) + 5


class CILv2ROSCocheMem(Node):
    def __init__(self):
        super().__init__("cilv2_ros_coche_mem")

        self.declare_parameters(
            namespace="",
            parameters=[
                ('queue_pub', 1),
                ('queue_sub', 1),
                ('gpu', 0),
                ('weights_file', ""),
                ('config_file', ""),
            ],
        )

        queue_pub    = self.get_parameter("queue_pub").get_parameter_value().integer_value
        queue_sub    = self.get_parameter("queue_sub").get_parameter_value().integer_value
        gpu          = self.get_parameter("gpu").get_parameter_value().integer_value
        weights_file = self.get_parameter("weights_file").get_parameter_value().string_value
        config_file  = self.get_parameter("config_file").get_parameter_value().string_value

        qos_policy = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=queue_sub
        )

        self.accel_publisher = self.create_publisher(Vector3Stamped, '/acceleration', queue_pub)
        self.steer_publisher = self.create_publisher(Vector3Stamped, '/steering',     queue_pub)

        self.cv_br          = CvBridge()
        self.last_speed     = 0.0
        self.last_direction = 0
        self.frame_buffer   = deque(maxlen=BUFFER_SIZE)

        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self._init_model(weights_file, config_file)
        self.get_logger().info("Modelo CILv2 con memoria inicializado")
        self.get_logger().info(f"Buffer: {ENCODER_INPUT_FRAMES_NUM} frames cada {ENCODER_STEP_INTERVAL} pasos (necesita {BUFFER_SIZE} frames para arrancar)")

        self.create_subscription(Float32,         '/speed',     self.callback_speed, qos_policy)
        self.create_subscription(Int32,           '/direction', self.callback_dir,   qos_policy)
        self.create_subscription(CompressedImage, '/rgb_cam',   self.callback_cam,   qos_policy)

        self.get_logger().info("Escuchando /rgb_cam, /speed, /direction")

    def callback_speed(self, msg):
        self.last_speed = float(msg.data)

    def callback_dir(self, msg):
        self.last_direction = float(msg.data)

    def callback_cam(self, msg):
        img = self.cv_br.compressed_imgmsg_to_cv2(msg)[..., ::-1]
        self.frame_buffer.append(img)

        min_frames = ENCODER_STEP_INTERVAL * (ENCODER_INPUT_FRAMES_NUM - 1) + 1
        if len(self.frame_buffer) < min_frames:
            self.get_logger().info(f"Calentando buffer: {len(self.frame_buffer)}/{min_frames} frames", throttle_duration_sec=2.0)
            return

        frames = list(self.frame_buffer)
        selected = [frames[-(1 + i * ENCODER_STEP_INTERVAL)] for i in range(ENCODER_INPUT_FRAMES_NUM)]
        selected = list(reversed(selected))

        controls, _ = self._run_model(selected, self.last_speed, self.last_direction)
        self._publish_control(controls['acceleration'], controls['steer'], msg.header)
        self.get_logger().info(f"accel={controls['acceleration']:.3f} steer={controls['steer']:.3f}")

    def _publish_control(self, acceleration, steer, header):
        accel_msg = Vector3Stamped()
        accel_msg.header   = header
        accel_msg.vector.x = float(acceleration)
        self.accel_publisher.publish(accel_msg)

        steer_msg = Vector3Stamped()
        steer_msg.header   = header
        steer_msg.vector.z = float(steer)
        self.steer_publisher.publish(steer_msg)

    def _init_model(self, weights_file, config_file):
        self.model = CILv2Wrapper(model_config=config_file, model_weights=weights_file)

    @torch.no_grad()
    def _run_model(self, frames, speed, direction):
        data              = {'img1': frames, 'speed': speed, 'direction': direction}
        preprocessed_data = self.model.preprocess_data(data)
        outputs           = self.model.forward(preprocessed_data)
        return outputs, preprocessed_data


def main(args=None):
    rclpy.init(args=args)
    node = CILv2ROSCocheMem()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
