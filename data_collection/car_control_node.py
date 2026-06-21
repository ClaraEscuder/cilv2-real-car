#!/usr/bin/env python3
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Float32, Int32
from Rosmaster_Lib import Rosmaster

STEERING_RANGE = 0.035
MAX_SPEED = 0.2
MIN_SPEED = 0.0
ACCELERATION_MULT = 5.0
BRAKE_MULT = 20.0
CALLBACK_TIME = 0.02

class CarControlNode(Node):
    def __init__(self):
        super().__init__('car_control_node')

        self.robot = Rosmaster(debug=False)
        self.robot.create_receive_threading()
        self.get_logger().info("Rosmaster inicializado.")

        self.control_accel = 0.0
        self.control_steer = 0.0
        self.car_speed = 0.0
        self.previous_time = time.time()

        qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1
        )

        #suscripciones joystick:
        self.accel_sub = self.create_subscription(Vector3Stamped, 'acceleration', self.callback_accel, qos)
        self.steer_sub = self.create_subscription(Vector3Stamped, 'steering', self.callback_steer, qos)

        #publishers de speed y direction:
        self.speed_pub = self.create_publisher(Float32, 'speed', qos)
        self.direction_pub = self.create_publisher(Int32,   'direction', qos)

        self.timer = self.create_timer(CALLBACK_TIME, self.control_loop)
        self.get_logger().info("Nodo listo.")

    def callback_accel(self, msg: Vector3Stamped):
        self.control_accel = float(msg.vector.x)

    def callback_steer(self, msg: Vector3Stamped):
        self.control_steer = float(msg.vector.z)

    def control_loop(self):
        desired_speed = self.control_accel * MAX_SPEED
        desired_steering = -self.control_steer * STEERING_RANGE

        #enviar al coche
        self.robot.set_car_motion(desired_speed, desired_steering, 0)

        #leer velocidad real del coche y publicar:
        motion = self.robot.get_motion_data()
        self.car_speed = float(motion[0])

        msg_speed = Float32()
        msg_speed.data = self.car_speed
        self.speed_pub.publish(msg_speed)

        #publicar direction = 0 (LaneFollow siempre!!!!!):
        msg_dir = Int32()
        msg_dir.data = 0
        self.direction_pub.publish(msg_dir)

    def destroy_node(self):
        self.get_logger().info("Parando el coche...")
        self.robot.set_car_motion(0.0, 0.0, 0)
        time.sleep(0.2)
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = CarControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()