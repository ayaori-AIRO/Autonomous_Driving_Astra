import os
from time import monotonic

import cv2
import numpy as np
import message_filters
import rclpy
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

from .depth_view import live_view
from .controller import CourseController
from .vision import LaneGap, lane_masks, measure, recover_shaded_paint
from .missions import MissionControl
from .overlay import LaneOverlay
from .score_view import DEFAULT_RESULT, ScoreBoard


class Driver(Node):
    def __init__(self):
        super().__init__('astra_driver')
        self.display = self.declare_parameter('display', True).value and bool(os.getenv('DISPLAY'))
        self.pub = self.create_publisher(AckermannDrive, '/cmd_ackermann', 1)
        self.missions = MissionControl() if self.declare_parameter('scenario', False).value else None
        self.steer = 0.
        self.display_depth = None
        self.rear = self.rear_rgb = None
        if self.missions is not None:
            self.create_subscription(Image, '/camera/rear/image_raw', self.cache_rear, 1)
        if self.missions is None:
            self.create_subscription(Image, '/camera/image_raw', self.image, 1)
            if self.display:
                self.create_subscription(Image, '/camera/depth/image_raw', self.cache_display_depth, 1)
        else:
            colour = message_filters.Subscriber(self, Image, '/camera/image_raw', qos_profile=1)
            depth = message_filters.Subscriber(self, Image, '/camera/depth/image_raw', qos_profile=1)
            self.camera_pair = message_filters.TimeSynchronizer([colour, depth], 6)
            self.camera_pair.registerCallback(self.image)
        self.create_subscription(Imu, '/imu/data', self.imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.course = CourseController(scenario=self.missions is not None)
        result_path = self.declare_parameter('result_path', DEFAULT_RESULT).value
        self.board = ScoreBoard(result_path) if self.display else None
        self.camera_grid = self.shown_panel = None
        self.pending_display = None
        self.last_render = -float('inf')
        self.capture_delay = 0.
        self.last_image = self.last_imu = self.last_odom = -float('inf')
        self.create_timer(.05, self.control)

    def imu(self, m):
        self.course.orientation(m.orientation)
        self.last_imu = monotonic()

    def odom(self, m):
        p = m.pose.pose.position
        round_start = self.course.started_at
        self.course.wheel_motion(p.x, p.y, m.twist.twist.linear.x)
        if self.board and round_start != self.course.started_at:
            self.board.reset()
        self.last_odom = monotonic()

    def cache_rear(self, m):
        if (m.encoding == 'rgb8' and m.width == 320 and m.height == 240
                and m.step >= 3*m.width and len(m.data) == m.step*m.height):
            self.rear = m, monotonic()

    def recent_rear(self, stamp_ns, now):
        if self.rear is None:
            return None
        m, received = self.rear
        t = m.header.stamp
        if now-received > .12 or abs(t.sec*10**9+t.nanosec-stamp_ns) > 120_000_000:
            return None
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :3*m.width].reshape(
            m.height, m.width, 3)

    def cache_display_depth(self, depth):
        self.display_depth = depth

    @staticmethod
    def depth_array(depth, height, width):
        if (depth.encoding != '16UC1' or depth.width != width or depth.height != height
                or depth.step < 2*width or depth.step % 2 or len(depth.data) != depth.height*depth.step):
            return None
        dtype = '>u2' if depth.is_bigendian else '<u2'
        return np.frombuffer(depth.data, dtype).reshape(height, depth.step//2)[:, :width]

    def image(self, m, depth=None):
        received = monotonic()
        stamp = m.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        received_ns = self.get_clock().now().nanoseconds
        if m.encoding != 'rgb8':
            return
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:,:m.width*3]
        rgb = rgb.reshape(m.height, m.width, 3)
        depth_mm = None
        if self.missions is not None:
            depth_mm = self.depth_array(depth, m.height, m.width)
            if depth_mm is None or not np.any(depth_mm):
                return
            self.missions.observe(rgb, depth_mm, self.course.progress, self.steer,
                                  self.course.heading or 0., monotonic())
        overlay = LaneOverlay() if self.display else None
        gap = LaneGap()
        road_rgb = recover_shaded_paint(rgb) if self.missions is not None else rgb
        station = self.course.signal_station
        near_signal = (self.missions is not None and station is not None
                       and abs(station - self.course.progress) <= 10.)
        lane, line, light, yellow, white, angle, width = measure(
            road_rgb, self.course.pitch, overlay, gap, school=self.missions is not None,
            near_signal=near_signal)
        self.course.visual_angle = angle
        self.course.lane, self.course.line = lane, line
        self.course.observe_sixth_approach(yellow, depth_mm)
        self.course.observe_light(light, near_signal, road_rgb, stamp_ns)
        if self.missions is not None:
            self.course.fusion.detect(rgb, stamp_ns*1e-9)
            self.rear_rgb = self.recent_rear(stamp_ns, received)
        self.course.observe_turn(rgb, width, overlay, gap, depth_mm)
        if self.missions is not None:
            self.course.observe_glare_lane(gap, self.rear_rgb)
        # Perception can take hundreds of ms when the CPU slows down.
        self.last_image = received
        # Unity stamps frames before bridge delivery. Measure total delay
        # in ROS time, then use the monotonic clock between callbacks.
        self.capture_delay = max(0., (received_ns - stamp_ns) * 1e-9) if stamp_ns else 0.
        if self.display:
            self.pending_display = (overlay, rgb, self.course.pitch, yellow, white, depth_mm, m.header.stamp)

    def control(self):
        msg = AckermannDrive()
        oldest = min(self.last_image, self.last_imu, self.last_odom)
        frame = self.pending_display
        self.pending_display = None
        if monotonic() - oldest < .5:
            msg.speed, msg.steering_angle = self.course.drive(frame[0] if frame else None)
            if self.missions is not None:
                msg.speed = min(msg.speed, self.missions.speed_limit)
        now = monotonic()
        msg.speed = self.course.limit_for_feedback(msg.speed, now, self.last_image, self.capture_delay)
        self.steer = msg.steering_angle
        self.pub.publish(msg)
        if frame:
            stamp = frame[-1]
            self.board.observe(stamp.sec + stamp.nanosec*1e-9, self.course, self.missions)
            # Under load, keep scoring each frame but spare the next control
            # cycle the cost of rebuilding all four panels.
            # Reserve CPU for sensing and steering. Only the preview is
            # rate-limited, never the RGB/depth stream or mission decisions.
            preview_period = .5 if now - self.last_image > .14 else .08
            if now - self.last_render < preview_period:
                frame = None
        if frame:
            self.last_render = now
            overlay, rgb, pitch, yellow, white, depth_mm, stamp = frame
            if self.missions is None and self.display_depth is not None:
                # Depth is display-only here. Keep RGB steering independent of its arrival.
                depth = self.display_depth
                lag_ns = ((depth.header.stamp.sec - stamp.sec) * 10**9
                          + depth.header.stamp.nanosec - stamp.nanosec)
                if abs(lag_ns) <= 50_000_000:  # at most one camera period
                    depth_mm = self.depth_array(depth, *rgb.shape[:2])
            scenario = self.missions is not None
            # Compare the two detector versions even when automatic gain is unity.
            other = rgb if scenario else recover_shaded_paint(rgb)
            other_hsv = cv2.cvtColor(other, cv2.COLOR_RGB2HSV)
            other_yellow, other_white = lane_masks(other, other_hsv, school=not scenario)
            if scenario:
                legacy_yellow, legacy_white = other_yellow, other_white
                enhanced_yellow, enhanced_white = yellow, white
            else:
                legacy_yellow, legacy_white = yellow, white
                enhanced_yellow, enhanced_white = other_yellow, other_white
            legacy_markings = legacy_white | legacy_yellow
            legacy = cv2.merge((legacy_white, legacy_markings, legacy_markings))
            markings = enhanced_white | enhanced_yellow
            enhanced_rgb = cv2.merge((markings, markings, enhanced_white))
            enhanced = overlay.draw(enhanced_rgb, pitch, self.course, msg.speed, msg.steering_angle)
            if scenario:
                cv2.putText(enhanced, self.missions.reason, (10, 103), cv2.FONT_HERSHEY_SIMPLEX,
                            .7, (0, 220, 255), 2)
            fusion = self.course.fusion
            if fusion.region is not None:
                x, y, w, h = fusion.region
                cv2.rectangle(enhanced, (x, y), (x+w, y+h), (50, 180, 255), 2)
            self.camera_grid = live_view(rgb, enhanced, legacy, depth_mm)
            if scenario:
                side = fusion.panel(self.camera_grid.shape[0], self.rear_rgb)
                self.camera_grid = cv2.hconcat((self.camera_grid, side))
        if self.camera_grid is not None:
            self.board.poll(monotonic())
            panel = self.board.panel(self.camera_grid.shape[0])
            if frame or panel is not self.shown_panel:
                cv2.imshow('Astra | driving cameras', cv2.hconcat((self.camera_grid, panel)))
                self.shown_panel = panel
            key = cv2.waitKey(1) & 255
            if key == ord('j'):
                self.board.offset = min(self.board.offset+1, max(0, len(self.board.events)-max(1,(panel.shape[0]-346)//70)))
            elif key == ord('k'):
                self.board.offset = max(0, self.board.offset-1)
        self.get_logger().info(
            f'elapsed={self.course.elapsed_text}, {self.course.progress:.1f} m, v={self.course.speed:.1f}, '
            f'turn={self.course.turn_index}/{self.course.turn_active}, angle={self.steer:.4f}, cap={self.course.feedback_limit:.2f}, light={self.course.light}, wait={self.course.wait}, command={msg.speed:.1f}, mission={self.missions.reason if self.missions else "off"}',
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
