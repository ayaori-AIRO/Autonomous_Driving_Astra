"""Scenario speed control from aligned forward colour and optical-depth frames."""
from dataclasses import dataclass
from math import cos, sin, tan

import cv2
import numpy as np

from .vision import school_surface


@dataclass
class Obstacle:
    distance: float  # metres ahead of base_link
    lateral: float   # metres to the right
    width: float
    vehicle_or_cone: bool
    outside_lane: bool = False


def marked_lane(r, g, b, forward, right, road):
    """Right border opposite a yellow median, measured on individual image rows."""
    value = np.maximum(np.maximum(r, g), b).astype('B')
    contrast = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, np.ones((1, 19), 'B'))
    white = (value > 76) & (value - np.minimum(np.minimum(r, g), b) < 52) & (contrast > 33)
    yellow = (r > 65) & (g > 55) & (np.minimum(r, g) > b*1.55)
    samples = []
    for row in range(len(r)//2, int(len(r)*.94), 3):
        medians = np.flatnonzero(yellow[row])
        if not medians.size:
            continue
        runs = np.flatnonzero(np.diff(np.r_[False, white[row], False])).reshape(-1, 2)
        for lo, hi in runs:
            col = (lo+hi-1)//2
            left = medians[medians < lo]
            if not left.size or hi-lo > 11:
                continue
            paint = left[-1]
            d = forward[row, col]
            width = right[row, col] - right[row, paint]
            if (2.8 < d < 30. and 1.8 < width < 5.5 and
                    abs(d - forward[row, paint]) < .25*d and lo-paint > 3
                    and road[row, paint+1:lo].mean() > .7):
                samples.append((d, right[row, col]))
                break
    if len(samples) < 4:
        return None
    samples = np.asarray(sorted(samples))
    if np.ptp(samples[:, 0]) < 1.:
        return None
    return samples.T


class MissionControl:
    def __init__(self):
        self.school_until = -np.inf
        self.last_progress = 0.
        self.speed_limit = np.inf
        self.reason = 'clear'
        self.tracks = []
        self.last_seen = -np.inf
        self.hold_limit = np.inf
        self.hold_reason = 'clear'

    def observe(self, rgb, depth_mm, progress, steering, heading, now):
        if progress < self.last_progress - 2.:
            self.__init__()
        self.last_progress = progress
        # Downsample both images on the same pixel grid. The published camera
        # has a 90-degree horizontal field of view and is pitched down 5 deg.
        stride = 2
        h, w = depth_mm.shape
        r, g, b = rgb[::stride, ::stride].astype(np.int16).transpose(2, 0, 1)
        z = depth_mm[::stride, ::stride].astype(np.float32) * .001
        down = (np.arange(0, h, stride)[:, None] - h/2) / (w/2) * z
        right = (np.arange(0, w, stride)[None, :] - w/2) / (w/2) * z
        pitch = np.deg2rad(5.)
        forward = 1.4 + cos(pitch)*z - sin(pitch)*down
        height = 1.2 - sin(pitch)*z - cos(pitch)*down
        valid = (z > .6) & (forward < 33.) & (abs(right) < 9.)
        # Ground depth changes with image row. Upright objects have almost
        # constant depth across several vertically adjacent pixels instead.
        dz = z[:-2] - z[2:]
        rise = height[:-2] - height[2:]
        upright = np.zeros_like(valid)
        upright[1:-1] = (valid[2:] & valid[:-2] & (rise > .012)
                          & (abs(dz) < 1.5*rise))
        surface = np.zeros_like(valid)
        surface[1:-1] = valid[2:] & valid[:-2] & (dz > .025) & (abs(rise) < .35*dz)
        # Compare with the observed road at similar range so hills need not
        # lie in the same plane as the front axle.
        school_paint = school_surface(r, g, b)
        road = ((b >= r+4) & (b >= g+2) & (g < 215)) | school_paint
        ground = surface & road & (abs(right) < 4.) & (abs(height) < 4.)
        ranges = np.arange(2., 35., 2.)
        levels = np.full(len(ranges), np.nan)
        for i, distance in enumerate(ranges):
            values = height[ground & (abs(forward-distance) < 1.)]
            if values.size >= 8:
                levels[i] = np.median(values)
        good = np.isfinite(levels)
        above = height.copy()
        if good.any():
            above -= np.interp(forward, ranges[good], levels[good])
        path = np.clip(-.5*tan(steering)/2.5 * np.maximum(forward-1.4, 0.)**2, -5., 5.)
        in_lane = abs(right-path) < 1.1
        # Include washed-out pavement in the denominator. Otherwise a
        # small red patch surrounded by glare can score as 100% red.
        lane_floor = surface & in_lane & (abs(above) < .28) & (abs(height) < 4.)
        zone_visible = False
        for near in (3., 7., 11., 15.):
            band = lane_floor & (forward >= near) & (forward < near+4.)
            if band.sum() >= 30 and school_paint[band].mean() > .48:
                self.school_until = max(self.school_until, progress + near + 2.)
                zone_visible = True
        mask = upright & (above > .14) & (above < 2.7)
        joined = cv2.morphologyEx(mask.astype('B'), cv2.MORPH_CLOSE, np.ones((3, 3), 'B'))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
        orange = (r > 65) & (r > 1.32*g) & (r > 1.42*b)
        border = marked_lane(r, g, b, forward, right, road)
        obstacles = []
        for i in range(1, count):
            x, y, width, tall, area = stats[i]
            if area < 5 or tall < 3:
                continue
            sl = np.s_[y:y+tall, x:x+width]
            pixels = (labels[sl] == i) & mask[sl]
            if not pixels.any():
                continue
            distance = np.median(forward[sl][pixels])
            pixels &= abs(forward[sl]-distance) < 1.8
            if not pixels.any():
                continue
            side = right[sl][pixels]
            span = np.ptp(side)
            bottom, top = np.percentile(above[sl][pixels], [5, 95])
            coloured = np.mean(orange[sl][pixels]) > .15
            # Clothing can be orange too. A narrow upright return taller
            # than a traffic cone still needs the pedestrian stopping margin.
            if span < .85 and top > .95:
                coloured = False
            if bottom > 1.0 or span > 3.4 or span < .12:
                continue
            if not coloured and not (.55 < top < 2.3 and .16 < span < 1.2):
                continue
            outside = False
            if border is not None:
                stations, edge = border
                ranges_seen = forward[sl][pixels]
                covered = (ranges_seen >= stations[0]-.5) & (ranges_seen <= stations[-1]+.5)
                if covered.mean() > .65:
                    limit = np.interp(ranges_seen[covered], stations, edge)
                    outside = np.mean(side[covered] > limit + .05) > .9
            obstacles.append(Obstacle(float(distance), float(np.median(side)), float(span),
                                      coloured, outside))
        self.limit(obstacles, progress, steering, heading, now, zone_visible)

    def limit(self, obstacles, progress, steer, heading, now, zone_visible=False):
        speed = 2.65 if zone_visible or progress <= self.school_until else np.inf
        reason = 'school' if np.isfinite(speed) else 'clear'
        fresh = [t for t in self.tracks if now-t[0] < .65]
        tracks = []
        hazard = np.inf
        hazard_reason = 'clear'
        for obj in obstacles:
            # Compare positions in the current vehicle frame, accounting for
            # ego travel/yaw before predicting a pedestrian's lateral motion.
            lateral_rate = 0.
            nearest = 1.8
            for stamp, old_progress, old_heading, old in fresh:
                if old.vehicle_or_cone != obj.vehicle_or_cone:
                    continue
                delta = heading-old_heading
                side = old.lateral*cos(delta) + old.distance*sin(delta)
                ahead = old.distance*cos(delta) - old.lateral*sin(delta) - (progress-old_progress)
                error = np.hypot(side-obj.lateral, ahead-obj.distance)
                if error < nearest and now-stamp >= .035:
                    nearest = error
                    lateral_rate = np.clip((obj.lateral-side)/(now-stamp), -2.5, 2.5)
            tracks.append((now, progress, heading, obj))
            centre = np.clip(-.5*tan(steer)/2.5 * max(obj.distance-1.4, 0.)**2, -5., 5.)
            offset = obj.lateral-centre
            edge = abs(offset) - obj.width/2
            if obj.vehicle_or_cone:
                if obj.outside_lane and obj.distance < 25.:
                    target, label = 3., 'roadside obstacle'
                elif edge < 1.0:
                    target = np.clip(.68*(obj.distance-6.5), 0., 8.)
                    label = 'vehicle/cone'
                elif 1. <= edge < 3. and obj.distance < 25.:
                    target, label = 3., 'roadside obstacle'
                else:
                    continue
            else:
                crossing = offset*lateral_rate < 0 and abs(lateral_rate) > .35
                if obj.outside_lane and not crossing:
                    continue
                if edge >= 1.75 and not (crossing and edge < 3. and abs(offset+lateral_rate) < 2.):
                    continue
                target = np.clip(.75*(obj.distance-10.5), 0., 8.)
                label = 'yield'
            if target < hazard:
                hazard, hazard_reason = target, label
        self.tracks = tracks
        if np.isfinite(hazard):
            self.last_seen, self.hold_limit, self.hold_reason = now, hazard, hazard_reason
        elif now-self.last_seen < .45:
            hazard, hazard_reason = self.hold_limit, self.hold_reason
        if hazard < speed:
            speed, reason = hazard, hazard_reason
        self.speed_limit, self.reason = float(speed), reason
