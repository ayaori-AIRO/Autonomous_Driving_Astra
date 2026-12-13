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
from .vision import LaneGap, measure
from .overlay import LaneOverlay


class Driver(Node):
    def __init__(self):
        super().__init__('astra_driver')
        self.display = self.declare_parameter('display', True).value and bool(os.getenv('DISPLAY'))
        self.pub = self.create_publisher(AckermannDrive, '/cmd_ackermann', 1)
        self.create_subscription(Image, '/camera/image_raw', self.image, 1)
        self.create_subscription(Imu, '/imu/data', self.imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.course = CourseController()
        self.pending_display = None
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
        overlay = LaneOverlay() if self.display else None
        gap = LaneGap()
        lane, line, light, yellow, white, angle, width = measure(rgb, self.course.pitch, overlay, gap)
        self.course.visual_angle = angle
        self.course.lane, self.course.line, self.course.light = lane, line, light
        self.course.observe_turn(rgb, width, overlay, gap)
        self.last_image = monotonic()
        if self.display:
            self.pending_display = (overlay, rgb, self.course.pitch, yellow, white)

    def control(self):
        msg = AckermannDrive()
        oldest = min(self.last_image, self.last_imu, self.last_odom)
        frame = self.pending_display
        self.pending_display = None
        if monotonic() - oldest < .5:
            msg.speed, msg.steering_angle = self.course.drive(frame[0] if frame else None)
        self.pub.publish(msg)
        if frame:
            overlay, rgb, pitch, yellow, white = frame
            raw = overlay.draw(rgb, pitch, self.course, msg.speed, msg.steering_angle)
            masks = cv2.merge((white, white | yellow, white | yellow))
            cv2.imshow('Astra | camera / lane masks', cv2.hconcat([raw, masks]))
            cv2.waitKey(1)
        self.get_logger().info(
            f'elapsed={self.course.elapsed_text}, {self.course.progress:.1f} m, v={self.course.speed:.1f}, '
            f'turn={self.course.turn_index}/{self.course.turn_active}, angle={self.course.turn_angle}, light={self.course.light}, wait={self.course.wait}, command={msg.speed:.1f}',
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
