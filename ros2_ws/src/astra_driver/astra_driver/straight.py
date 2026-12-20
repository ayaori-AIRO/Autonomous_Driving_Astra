"""Short-range dead reckoning and lane measurements on a straight road."""
from math import atan2, cos, sin

import numpy as np

from .fusion import centres, rear_markings
from .turn import wrap


class StraightTracker:
    def __init__(self):
        self.state = None  # centre offset (m, left positive), tangent angle (rad)
        self.ready = self.active = False
        self.good_frames = self.release_frames = 0
        self.last_glare = self.last_front = self.last_seen = -np.inf
        self.last_steer = 0.
        self.speed_limit = 3.

    def observe(self, points, rear=False):
        if len(points) < 5 or np.ptp(points[:, 0]) < 1.:
            return False
        slope, offset = np.polyfit(*points.T, 1)
        measurement = np.array([offset, atan2(slope, 1.)])
        if abs(offset) > 1.05 or abs(measurement[1]) > .24:
            return False
        if self.state is None:
            if rear:
                return False
            self.state = measurement
            self.cov = np.diag([.09, .005])
            return True

        # Reject a sudden jump to a branch or kerb before the Kalman update.
        delta = measurement - self.state
        noise = np.diag([.24**2, .046**2] if rear else [.16**2, .033**2])
        total = self.cov + noise
        if (abs(delta[0]) > .58 or abs(delta[1]) > .13
                or delta @ np.linalg.solve(total, delta) > 12):
            return False
        gain = np.linalg.solve(total.T, self.cov.T).T
        self.state += gain @ delta
        self.cov = (np.eye(2) - gain) @ self.cov
        return True

    def predict(self, course):
        distance = course.progress - self.progress
        rotation = wrap(course.heading - self.heading)
        if distance < 0 or distance > 2 or abs(rotation) > .18:
            self.__init__()
            return
        # Project wheel travel onto the previous vehicle axes.
        theta = self.state[1]
        dx, dy = course.local_position - self.position
        forward = cos(self.heading)*dx + sin(self.heading)*dy
        left = -sin(self.heading)*dx + cos(self.heading)*dy
        self.state[0] += forward*np.tan(theta) - left
        self.state[1] -= rotation
        jac = np.array([[1., forward/cos(theta)**2], [0., 1.]])
        noise = np.diag([.0004, .000012])*max(.05, distance)
        self.cov = jac @ self.cov @ jac.T + noise

    def observe_right(self, stripe, half_width):
        # Remove isolated reflection pixels before fitting the intermittent edge.
        if len(stripe) < 6:
            return False
        points = np.array(stripe)[:, :2].copy()
        points[:, 1] += half_width
        error = points[:, 1] - self.state[0] - points[:, 0]*np.tan(self.state[1])
        points = points[abs(error) < .38]
        if len(points) < 6 or np.ptp(points[:, 0]) <= 1.:
            return False
        slope, offset = np.polyfit(*points.T, 1)
        residual = abs(points[:, 1] - slope*points[:, 0] - offset)
        return np.percentile(residual, 85) < .14 and self.observe(points)

    def update(self, course, gap, rear_rgb):
        fusion = course.fusion
        self.speed_limit = 3.
        if self.state is not None:
            self.predict(course)
        self.progress = m = course.progress
        self.heading = course.heading
        self.position = course.local_position.copy()
        # Cover the first two frames while the glare detector is confirming.
        if fusion.glare or fusion.region is not None:
            self.last_glare = m
        front = self.observe(fusion.front)
        if not front and self.ready:
            front = self.observe_right(gap.right_stripe, course.turn_view.half_width)
        if front:
            self.last_front = m
        if not self.ready:
            if front and abs(self.state[1]) < .085 and abs(self.state[0]) < .55:
                self.good_frames += 1
                self.ready = self.good_frames >= 8
            else:
                self.good_frames = 0
                if m - self.last_front > 2.:
                    self.state = None
            if not self.ready:
                return
        if not self.active:
            if m - self.last_glare < 8 and (course.visual_angle is None or not front):
                self.active = True
                angle = fusion.angle
                if angle is None:
                    angle = course.gap_angle if course.gap_active else course.visual_angle
                # A rejected observation must not seed the steering limiter.
                if not front:
                    angle = .18*self.state[0] + .94*self.state[1]
                self.last_steer = float(np.clip(angle or 0., -.06, .06))
            elif m - self.last_front > 3.:
                self.__init__()
                return

        rear = False
        if self.active and rear_rgb is not None:
            if fusion.mask is None:
                marks, fusion.mask = rear_markings(rear_rgb)
                fusion.rear = centres(marks, course.turn_view.half_width, rear=True)
            rear = self.observe(fusion.rear, rear=True)
        if front or rear:
            self.last_seen = m
        if not self.active:
            return

        offset, heading = self.state
        target = np.clip(.18*offset + .94*heading, -.15, .15)
        self.last_steer += float(np.clip(target - self.last_steer, -.016, .016))
        if (front and course.visual_angle is not None and m - self.last_glare > 3.
                and abs(course.visual_angle - self.last_steer) < .035):
            self.release_frames += 1
            if self.release_frames >= 8:
                self.release_frames = 0
                self.active = False
                return
        else:
            self.release_frames = 0
        fusion.angle = self.last_steer
        fusion.target = float(offset + 4.5*heading)
        fusion.mode = 'KF' + (' FRONT' if front else '') + (' REAR' if rear else '')
        if not front and not rear:
            fusion.mode += ' PREDICT'
        missing = m - self.last_seen
        if missing > 22 or self.cov[0, 0] > .42:
            self.speed_limit = 0.
        elif missing > 7:
            self.speed_limit = 1.6
