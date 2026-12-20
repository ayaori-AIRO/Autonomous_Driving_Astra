"""Short-lived, vehicle-relative lane observations. Positive y is left."""
from collections import deque
from math import atan2, cos, sin

import cv2
import numpy as np

from .vision import LaneGap, ground_markings, lane_masks, recover_shaded_paint, asphalt_mask


def glare_region(rgb):
    """Find a broad, nearly white reflection inside the forward road corridor."""
    h, w = rgb.shape[:2]
    top = h // 2
    roi = rgb[top:int(.92*h), w//4:3*w//4]
    bright = cv2.inRange(roi, (232, 232, 232), (255, 255, 255))
    # Restrict each row to roughly +/- 1.5 m from the vehicle's axis.
    half = (np.arange(len(roi)) + .0875*w/2) * 1.25
    bright[np.abs(np.arange(roi.shape[1])-roi.shape[1]/2) > half[:, None]] = 0
    # Reject narrow lane stripes and shallow transverse stop bars.
    kernel = np.ones((max(3, h//27), max(3, w//24)), 'B')
    broad = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(broad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(contour)
        if height >= .055*h and cv2.contourArea(contour) >= .003*w*h:
            return x+w//4, y+top, width, height
    return None


def rear_markings(rgb):
    # Mirror so that image left is vehicle left, then reverse longitudinal x.
    road = recover_shaded_paint(cv2.flip(rgb, 1))
    yellow, white = lane_masks(road, cv2.cvtColor(road, cv2.COLOR_RGB2HSV), school=True)
    gap = LaneGap()
    asphalt = asphalt_mask(*road.astype(np.int16).transpose(2, 0, 1), school=True)
    ground_markings(yellow, white, 0., asphalt=asphalt, gap=gap)
    return gap, cv2.flip(cv2.merge((white, white | yellow, white | yellow)), 1)


def centres(gap, half, rear=False):
    # Fit each boundary separately so a reflection cannot pull a good median away.
    for stripe, shift in ((gap.yellow_stripe, -half), (gap.right_stripe, half)):
        if len(stripe) < 6:
            continue
        pts = np.array(stripe)[:, :2].copy()
        if rear:
            pts[:, 0] = -pts[:, 0] - .5  # rear mount 1.9 m, front mount 1.4 m
        pts[:, 1] += shift
        if np.ptp(pts[:, 0]) < 1.2:
            continue
        slope, offset = np.polyfit(*pts.T, 1)
        error = np.abs(pts[:, 1] - slope*pts[:, 0] - offset)
        if abs(slope) < .28 and abs(offset) < 1.4 and np.percentile(error, 85) < .15:
            return pts[error < .15]
    return np.empty((0, 2))


class LaneFusion:
    def __init__(self):
        self.history = deque(maxlen=20)
        self.hits = 0
        self.last_hit = self.last_frame = -np.inf
        self.glare = False
        self.region = self.angle = self.target = self.mask = None
        self.mode = 'FRONT'
        self.front = self.past = self.rear = np.empty((0, 2))

    def detect(self, rgb, now):
        if now <= self.last_frame or now-self.last_frame > .25:
            self.history.clear()
            self.hits = 0
            self.glare = False
        self.last_frame = now
        self.region = glare_region(rgb)
        if self.region is not None:
            self.last_hit = now
            self.hits += 1
            self.glare |= self.hits >= 3
        else:
            self.hits = 0
            if now-self.last_hit > .35:
                self.glare = False

    def update(self, course, gap, rear_rgb, enabled):
        self.angle = self.target = self.mask = None
        self.mode = 'FRONT'
        half = course.turn_view.half_width
        self.front = centres(gap, half)
        self.rear = self.past = np.empty((0, 2))
        weak = course.visual_angle is None
        if rear_rgb is not None and self.glare and weak:
            rear_gap, self.mask = rear_markings(rear_rgb)
            self.rear = centres(rear_gap, half, rear=True)
        if not enabled or course.heading is None:
            self.history.clear()
            self.mode = 'TURN' if course.turn_active else 'FRONT'
            return

        yaw = course.heading
        rot = np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
        pos = course.local_position
        while self.history:
            stamp, distance, _ = self.history[0]
            if self.last_frame-stamp <= .8 and course.progress-distance <= 5.:
                break
            self.history.popleft()
        if self.history:
            points = (np.vstack([item[2] for item in self.history])-pos) @ rot
            self.past = points[(points[:, 0] > 1.) & (points[:, 0] < 8.)]
        if len(self.front):
            self.history.append((self.last_frame, course.progress, self.front[::3] @ rot.T + pos))
        if not self.glare or not weak:
            return

        # Only a forward observation can establish the path ahead. Rear evidence
        # constrains lane offset at the car, never chooses a branch or turn.
        nearby = self.past[np.abs(self.past[:, 0]-4.5) < .6]
        if len(self.front):
            slope, intercept = np.polyfit(*self.front.T, 1)
            y = 4.5*slope + intercept
            self.mode = 'FRONT'
            if len(nearby) >= 4 and abs(np.median(nearby[:, 1])-y) < .45:
                y = .7*y + .3*np.median(nearby[:, 1])
                self.mode += ' + MEMORY'
        elif len(nearby) >= 4 and np.ptp(nearby[:, 1]) < .45:
            y = np.median(nearby[:, 1])
            self.mode = 'MEMORY'
        else:
            return
        if len(self.rear):
            slope, intercept = np.polyfit(*self.rear.T, 1)
            estimate = intercept + 4.5*slope
            if abs(estimate-y) < .55:
                y += .2*(estimate-y)
                self.mode += ' + REAR'
        self.target = float(y)
        self.angle = float(np.clip(atan2(5*y, 4.5**2+y*y), -.28, .28))

    def panel(self, height, rear_rgb):
        canvas = np.full((height, 320, 3), (29, 26, 23), np.uint8)
        def label(s, y, colour=(230, 230, 230)):
            cv2.putText(canvas, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .48, colour, 1, cv2.LINE_AA)
        label('REAR / ' + ('ASSIST' if 'REAR' in self.mode else 'STANDBY'), 21)
        if rear_rgb is not None:
            view = cv2.cvtColor(rear_rgb, cv2.COLOR_RGB2BGR)
            if self.mask is not None:
                view[self.mask[:, :, 1] > 0] = (255, 190, 40)
            canvas[30:270] = cv2.resize(view, (320, 240))
        else:
            label('No recent rear frame', 145)
        label('ROAD GLARE  ' + ('ON' if self.glare else 'OFF'), 297,
              (50, 180, 255) if self.glare else (190, 190, 190))
        label(self.mode, 322)
        label('LANE CENTRE / TOP VIEW', 355)
        mid = (height+325)//2
        scale = (height-410)/20.
        for i in range(-8, 9, 2):
            y = round(mid-i*scale)
            cv2.line(canvas, (48, y), (310, y), (58, 55, 52))
            label(f'{i}m', y+4)
        cv2.rectangle(canvas, (142, mid-39), (178, mid+39), (150, 150, 150), 2)
        for pts, colour in ((self.past, (145, 128, 124)), (self.front, (84, 235, 118)),
                            (self.rear, (255, 190, 40))):
            for x, y in pts[::max(1, len(pts)//90)]:
                cv2.circle(canvas, (round(160-y*scale), round(mid-x*scale)), 2, colour, -1)
        label('Front        History       Rear', height-16)
        for x, colour in zip((68, 167, 247), ((84,235,118), (145,128,124), (255,190,40))):
            cv2.circle(canvas, (x, height-21), 5, colour, -1)
        return canvas
