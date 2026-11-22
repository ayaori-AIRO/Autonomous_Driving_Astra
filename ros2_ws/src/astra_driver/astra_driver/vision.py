"""Measure lane offset and stop-bar distance in metres from the front camera."""
import cv2
import numpy as np


def signal_color(hsv):
    height, width = hsv.shape[:2]
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 67))
    lamps = []
    # The simulated green lamps are turquoise. Tree crowns are yellow-green.
    hues = {'red': [(0, 9), (171, 179)], 'yellow': [(12, 38)], 'green': [(60, 88)]}
    for color, ranges in hues.items():
        mask = np.zeros((height, width), np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, (low, 120, 180), (high, 255, 255))
        mask[int(height * .45):] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 2 or h < 2 or not .55 < w/h < 1.7 or not width*.22 < x < width*.78:
                continue
            # The colored disk is surrounded by a black traffic-light housing.
            region = dark[max(0, y-h//3):y+h+h//3+1, max(0, x-w):min(width, x+2*w)]
            if region.size and region.mean() > 50:
                lamps.append((w*h, color))
    return max(lamps)[1] if lamps else None


def ground_markings(yellow, white, pitch):
    height, width = yellow.shape
    focal = width / 2  # horizontal FOV = 90 degrees
    tilt = np.deg2rad(5) + pitch
    sine, cosine = np.sin(tilt), np.cos(tilt)
    offsets = []
    distant_offsets = []
    stop_bar = None
    for row in range(int(height*.49), int(height*.95), 2):
        ray = (row - height/2) / focal
        down = sine + ray*cosine
        if down < .045:
            continue
        # Intersect this row's rays with the ground plane. Camera origin is
        # 1.2 m above ground and 1.4 m ahead of the vehicle reference point.
        depth = 1.2 / down
        metres_per_pixel = depth / focal
        forward = 1.4 + depth * (cosine - ray*sine)
        edges = np.diff(np.r_[False, white[row] > 0, False].astype(int))
        left = np.flatnonzero(edges == 1)
        right = np.flatnonzero(edges == -1)
        widths = (right - left) * metres_per_pixel
        # A stop bar spans our lane, unlike the individual zebra stripes.
        bars = (widths > 2.) & (widths < 5.) & (left < width/2) & (right > width/2)
        if np.any(bars):
            stop_bar = forward

        if not 3.0 < forward < 24:
            continue
        pixels = np.flatnonzero(yellow[row])
        white_offsets = (width/2 - (left + right)/2) * metres_per_pixel
        thin = white_offsets[(widths > .025) & (widths < .36)]
        if not len(pixels):
            # The divided entrance road has two white edges around our lane.
            left_edge = thin[(thin > 0) & (thin < 3.6)]
            right_edge = thin[(thin < 0) & (thin > -3.6)]
            if forward < 6.5 and len(left_edge) and len(right_edge):
                width_m = min(left_edge) - max(right_edge)
                if 1.7 < width_m < 4.6:
                    offsets.append((min(left_edge) + max(right_edge)) / 2)
            continue
        paint = (width/2 - pixels) * metres_per_pixel
        # Discard broad yellow scenery and disjoint markings at junctions.
        if np.ptp(paint) > .95 or abs(np.median(paint)) > 14:
            continue
        centreline = np.median(paint)
        lane_widths = centreline - thin
        bounds = thin[(lane_widths > 2.1) & (lane_widths < 4.6)]
        offset = (centreline + max(bounds))/2 if len(bounds) else centreline - 1.65
        if forward < 6.5:
            offsets.append(offset)
        else:
            distant_offsets.append((forward, offset))

    lane = float(np.median(offsets)) if len(offsets) >= 4 else None
    if lane is None and len(distant_offsets) >= 5:
        # A large lateral error can put both boundaries outside the near field.
        # Fit the visible centreline and evaluate at the same 4.5 m lookahead.
        distances, lateral = np.array(distant_offsets).T
        if np.ptp(distances) > 2:
            slope, intercept = np.polyfit(distances, lateral, 1)
            residual = np.abs(lateral - (slope*distances + intercept))
            if abs(slope) < .55 and np.median(residual) < .3:
                lane = float(slope * 4.5 + intercept)
    return lane, stop_bar


def measure(rgb, pitch=0.):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (18, 75, 85), (39, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 195), (179, 62, 255))
    lane, line = ground_markings(yellow, white, pitch)
    return lane, line, signal_color(hsv), yellow, white
