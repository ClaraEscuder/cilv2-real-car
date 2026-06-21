#!/usr/bin/env python3
from Custom_Joystick import JoystickReader
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from geometry_msgs.msg import Vector3Stamped, Vector3


CALLBACK_TIME = 0.02
STEERING_EXP = 5

class JoystickPublisher(Node):

    def __init__(self):
        super().__init__('joystick_publisher')
        self.publisher_accel = self.create_publisher(Vector3Stamped, 'acceleration', 1)
        self.publisher_steer = self.create_publisher(Vector3Stamped, 'steering', 1)

        self.declare_parameter('hz', 60.0)
        self.declare_parameter('js_id', 0)
        self.declare_parameter('print_info', False)

        hz = self.get_parameter('hz').get_parameter_value().double_value
        js_id = self.get_parameter('js_id').get_parameter_value().integer_value
        self.print_info = self.get_parameter('print_info').get_parameter_value().bool_value

        self.timer = self.create_timer(CALLBACK_TIME, self.timer_callback)

        self.joystick = JoystickReader(js_id=js_id)
        self.prev_acc = None
        self.prev_steering = None
        self.prev_x = None
        self.prev_y = None

        self.autonomous_mode = False
        self.last_pressed_y = time.time() - 1

    def timer_callback(self):
        self.joystick.update()
        x = self.joystick.get_value(param="X")
        y = self.joystick.get_value(param="Y")
        gas = self.joystick.get_value(param="RT")
        brake = self.joystick.get_value(param="LT")
        acc = gas - brake

        steering = self.joystick.get_value(param="LJ_LEFT_RIGHT")
        if steering == 0:
            steering = self.joystick.get_value(param="RJ_LEFT_RIGHT")

        acc = max(-1.0, min(1.0, acc))
        steering = max(-1.0, min(1.0, steering**STEERING_EXP))

        # alternar modo autonomo con boton Y (con debounce de 0.5s)
        if y and self.prev_y == False and (time.time() - self.last_pressed_y) > 0.5:
            self.autonomous_mode = not self.autonomous_mode
            self.last_pressed_y = time.time()
            if self.autonomous_mode:
                self.get_logger().info("Modo AUTONOMO activado")
            else:
                self.get_logger().info("Modo MANUAL activado")

        self.prev_y = y

        if self.autonomous_mode:
            return

        time_ros = self.get_clock().now().to_msg()

        msg_accel = Vector3Stamped()
        msg_accel.header = Header()
        msg_accel.header.stamp = time_ros
        msg_accel.vector.x = float(acc)
        self.publisher_accel.publish(msg_accel)

        msg_steer = Vector3Stamped()
        msg_steer.header = Header()
        msg_steer.header.stamp = time_ros
        msg_steer.vector.z = float(steering)
        self.publisher_steer.publish(msg_steer)

        self.get_logger().info(f'Publishing: Acceleration={msg_accel.vector.x}, Steering={msg_steer.vector.z}')


def main(args=None):
    rclpy.init(args=args)
    minimal_publisher = JoystickPublisher()
    rclpy.spin(minimal_publisher)
    minimal_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
