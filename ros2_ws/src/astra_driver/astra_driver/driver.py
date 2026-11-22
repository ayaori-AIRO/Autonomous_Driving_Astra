import os
from time import monotonic

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

from .controller import CourseController
from .vision import measure


class Driver(Node):
    def __init__(self):
        super().__init__('astra_driver')
        self.display = self.declare_parameter('display', True).value and bool(os.getenv('DISPLAY'))
        self.pub = self.create_publisher(AckermannDrive, '/cmd_ackermann', 1)
        self.create_subscription(Image, '/camera/image_raw', self.image, 1)
        self.create_subscription(Imu, '/imu/data', self.imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.course = CourseController()
        self.last_image = self.last_imu = self.last_odom = -float('inf')
        self.create_timer(.05, self.control)

    def imu(self, m):
        self.course.orientation(m.orientation)
        self.last_imu = monotonic()

    def odom(self, m):
        p = m.pose.pose.position
        self.course.wheel_motion(p.x, p.y, m.twist.twist.linear.x)
        self.last_odom = monotonic()

    def image(self, m):
        if m.encoding != 'rgb8':
            return
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:,:m.width*3]
        rgb = rgb.reshape(m.height, m.width, 3)
        lane, line, light, yellow, white = measure(rgb, self.course.pitch)
        self.course.lane, self.course.line, self.course.light = lane, line, light
        self.last_image = monotonic()
        if self.display:
            raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            info = f'{self.course.progress:.0f} m | {self.course.light or "--"} | {self.course.speed:.1f} m/s'
            cv2.putText(raw, info, (10, 30), 0, .75, (0, 210, 255), 2)
            masks = cv2.merge((white, white | yellow, white | yellow))
            cv2.imshow('Astra | camera / lane masks', cv2.hconcat([raw, masks]))
            cv2.waitKey(1)

    def control(self):
        msg = AckermannDrive()
        oldest = min(self.last_image, self.last_imu, self.last_odom)
        if monotonic() - oldest < .5:
            msg.speed, msg.steering_angle = self.course.drive()
        self.pub.publish(msg)
        self.get_logger().info(
            f'{self.course.progress:.1f} m, v={self.course.speed:.1f}, signal={self.course.signal+1}, '
            f'light={self.course.light}, wait={self.course.wait}, command={msg.speed:.1f}',
            throttle_duration_sec=10.)


def main():
    rclpy.init()
    cv2.setNumThreads(1)
    node = Driver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(AckermannDrive())
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.try_shutdown()
