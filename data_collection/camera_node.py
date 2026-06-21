import argparse
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from cv_bridge import CvBridge
import cv2

CALLBACK_TIME = 0.05


class CameraNode(Node):

    def __init__(self, args):
        super().__init__("car_node")
        self.counter_ = 0
        self.get_logger().info("Initialising car Node")
        self.args = args
        self.cv_bridge = CvBridge()
        self.size_in = [300, 300]
        self.last_time = time.time()

        # camera sensor
        self.cap = cv2.VideoCapture('/dev/video0')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size_in[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size_in[1])

        self.get_logger().info("Configure network policies")
        self.qos_policy = rclpy.qos.QoSProfile(reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT, # faster, doesn't care about loosing packages
                                          history=rclpy.qos.HistoryPolicy.KEEP_LAST,  # when processing the queue we want latest information
                                          depth=1, # we want to send alwais the latest info that we have. If previous info has not been sended we want to discard it
                        ) 

        self.get_logger().info("Creating image publisher")
        self.rgb_publisher = self.create_publisher(CompressedImage, "rgb_cam", qos_profile=self.qos_policy)

        self.get_logger().info("Creating timer callback to manage sensor extraction")
        self.create_timer(CALLBACK_TIME, self.timer_callback)

        self.get_logger().info("Node initialized and running")

    def timer_callback(self):
        ros2_time = self.get_clock().now().to_msg()

        # camera publishing
        ret, frame = self.cap.read()
        ci_msg = CompressedImage()
        ci_msg = self.cv_bridge.cv2_to_compressed_imgmsg(frame, dst_format='jpg')
        ci_msg.header.stamp = ros2_time

        self.rgb_publisher.publish(ci_msg)

        current_time = time.time()
        fps = 1. / (current_time - self.last_time)
        self.get_logger().info("Camera grabber running at %.02f fps" % fps)
        self.last_time = time.time()


    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def parse_args():
    argparser = argparse.ArgumentParser(
        description='Camera grabber ROS2 node')
    args = argparser.parse_args()

    return args


def main():
    args = parse_args()
    rclpy.init()
    node = CameraNode(args)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
