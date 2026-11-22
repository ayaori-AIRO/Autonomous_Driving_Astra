"""Track the published ERICA course in east/north coordinates."""
from math import asin, atan, atan2, cos, pi, sin

import numpy as np

from .course import PATH, SAMPLES, SIGNALS, project, target


class CourseController:
    def __init__(self):
        self.reset()
        self.previous = None
        self.heading = None
        self.pitch = 0.
        self.speed = 0.

    def reset(self):
        self.position = PATH[0].copy()
        self.progress = 0.
        self.signal = 0
        self.wait = False
        self.crossing = False
        self.done = False
        self.lane = self.line = self.light = None

    def orientation(self, q):
        # The IMU reports yaw from north. The route uses yaw from east.
        self.heading = pi / 2 + atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        self.pitch = asin(np.clip(2 * (q.w*q.y - q.z*q.x), -1., 1.))

    def wheel_motion(self, x, y, speed):
        current = np.array([x, y])
        self.speed = speed
        if self.previous is not None and self.heading is not None:
            step = np.linalg.norm(current - self.previous)
            if step > 2 and np.linalg.norm(current) < 1:
                self.reset()
            elif step < 3:
                direction = np.array([cos(self.heading), sin(self.heading)])
                self.position += direction * np.copysign(step, speed) * cos(self.pitch)
                self.progress = SAMPLES[project(self.position, self.progress)]
        self.previous = current

    def correct_lane_position(self, yaw, heading_error):
        # A lane measurement ~4.5 m ahead includes the vehicle's heading error.
        if self.lane is None or abs(heading_error) >= .20:
            return
        normal = np.array([-sin(yaw), cos(yaw)])
        cross = np.dot(self.position - target(self.progress), normal)
        residual = 4.5 * sin(heading_error) - self.lane - cross
        self.position += .12 * np.clip(residual, -2., 2.) * normal

    def signal_speed(self, speed, yaw, heading_error):
        if self.signal >= len(SIGNALS):
            return speed
        gap = SIGNALS[self.signal] - self.progress
        if gap < -3:
            self.signal += 1
            self.wait = False
            self.crossing = False
            return speed
        if gap >= 32 or self.crossing:
            return speed
        if self.light == 'green':
            self.wait = False
        elif self.light in ('red', 'yellow'):
            self.wait = True

        distance = gap
        if self.line is not None and abs(self.line - gap) < 13:
            distance = self.line
            if abs(heading_error) < .15:
                self.position += .18 * (gap - distance) * np.array([cos(yaw), sin(yaw)])
        # Once a green bar passes under the front bumper, the overhead lamp
        # vanishes; cross-traffic lamps must not stop us inside the junction.
        if self.light == 'green' and distance <= 4.2:
            self.crossing = True
        if self.wait:
            if distance <= 3.4 + .07 * self.speed**2:
                return 0.
            speed = min(speed, max(1.4, (distance - 3) * .65))
        return speed

    def drive(self):
        s = self.progress
        remaining = SAMPLES[-1] - s
        if self.done or remaining <= 1.5:
            self.done = True
            return 0., 0.
        tangent = target(s + 2) - target(max(0, s - 2))
        yaw = atan2(tangent[1], tangent[0])
        heading_error = (yaw - self.heading + pi) % (2*pi) - pi
        self.correct_lane_position(yaw, heading_error)

        # Pure pursuit with a 6 m lookahead and the documented 2.5 m wheelbase.
        aim = target(s + 6) - self.position
        left = -sin(self.heading) * aim[0] + cos(self.heading) * aim[1]
        steering = np.clip(atan(5 * left / max(4., np.dot(aim, aim))), -.60, .60)
        turn = target(s + 16) - target(s + 6)
        angle = atan2(turn[1], turn[0]) - yaw
        bend = abs(atan2(sin(angle), cos(angle)))
        speed = min(7., 3.2 + 3.8 * max(0., 1 - 2*bend), 7. / (1 + 3*abs(steering)))
        if remaining < 12:
            speed = min(speed, max(1., remaining * .35))
        return float(self.signal_speed(speed, yaw, heading_error)), float(steering)
