"""Measure lane offset and stop-bar distance in metres from the front camera."""
import cv2
import numpy as np


def asphalt_mask(red, green, blue):
    # Campus asphalt is cool grey; the gutter and sidewalk are warmer.
    return (blue >= red + 4) & (blue >= green + 2) & (green < 215)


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


def ground_markings(yellow, white, pitch, overlay=None, asphalt=None):
    height, width = yellow.shape
    focal = width / 2  # horizontal FOV = 90 degrees
    tilt = np.deg2rad(5) + pitch
    sine, cosine = np.sin(tilt), np.cos(tilt)
    offsets = []
    distant_offsets = []
    paired = []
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
        stripe = (widths > .025) & (widths < .36)
        if asphalt is not None:
            # A painted stripe has road on both sides. The bright kerb has
            # sidewalk, grass or the gutter on at least one side.
            gap = max(1, round(.06 / metres_per_pixel))
            before, after = left - gap, right - 1 + gap
            stripe &= (before >= 0) & (after < width)
            stripe &= asphalt[row, before.clip(0, width-1)] & asphalt[row, after.clip(0, width-1)]
        thin = white_offsets[stripe]
        if not len(pixels):
            # The divided entrance road has two white edges around our lane.
            left_edge = thin[(thin > 0) & (thin < 3.6)]
            right_edge = thin[(thin < 0) & (thin > -3.6)]
            if forward < 9 and len(left_edge) and len(right_edge):
                inner_left, inner_right = min(left_edge), max(right_edge)
                if 1.7 < inner_left - inner_right < 4.6:
                    paired.append((forward, inner_left, inner_right))
                    if overlay is not None:
                        overlay.candidates.append((forward, (inner_left + inner_right)/2))
                    if forward < 6.5:
                        offsets.append((inner_left + inner_right) / 2)
            continue
        paint = (width/2 - pixels) * metres_per_pixel
        # Discard broad yellow scenery and disjoint markings at junctions.
        if np.ptp(paint) > .95 or abs(np.median(paint)) > 14:
            continue
        # Our lane lies to the right of the yellow markings. Pick the
        # rightmost stripe, using its centre rather than its painted edge.
        stripes = np.split(pixels, np.flatnonzero(np.diff(pixels) > 1) + 1)
        valid = [run for run in stripes if .025 < len(run)*metres_per_pixel < .36]
        if not valid:
            continue
        inner = valid[-1]
        centreline = (width/2 - (inner[0] + inner[-1])/2) * metres_per_pixel
        lane_widths = centreline - thin
        bounds = thin[(lane_widths > 2.1) & (lane_widths < 4.6)]
        if overlay is not None and len(bounds):
            overlay.candidates.append((forward, (centreline + max(bounds))/2))
        offset = (centreline + max(bounds))/2 if len(bounds) else centreline - 1.65
        if len(bounds) and forward < 9:
            paired.append((forward, centreline, max(bounds)))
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
    if overlay is not None:
        overlay.lane_centres = [(d, (l+r)/2) for d, l, r in paired]
    angle = lane_steering(paired)
    width = np.median([l-r for _, l, r in paired]) if angle is not None else None
    return lane, stop_bar, angle, width


def lane_steering(paired):
    """Steer within two visible borders, using vehicle-frame metres (left positive)."""
    if len(paired) < 8:
        return None
    forward, left, right = np.asarray(paired).T
    if forward.min() > 4.3 or forward.max() < 6.2:
        return None
    # Reject split markings and crosswalks rather than steering off a single edge.
    edges = np.column_stack((left, right))
    slopes, intercepts = np.polyfit(forward, edges, 1)
    residual = edges - (forward[:, None] * slopes + intercepts)
    if np.quantile(np.abs(residual), .85) > .23 or abs(slopes[0] - slopes[1]) > .22:
        return None

    centre = (5 * slopes + intercepts).mean()
    nominal = np.arctan2(5 * centre, 25 + centre**2)
    # Compare the body corners on short circular arcs against the visible borders.
    angles = np.clip(nominal + np.linspace(-.08, .08, 17), -.6, .6)
    curvature = np.tan(angles[:, None]) / 2.5
    travel = np.arange(1., 8., .5)
    yaw = curvature * travel
    # Arc from the rear axle, approximated at half a wheelbase behind base_link.
    x = travel * np.sinc(yaw / np.pi) - 1.25
    y = .5 * travel * yaw * np.sinc(yaw / (2*np.pi))**2
    clearance = np.full(len(angles), np.inf)
    for longitudinal in (-.8, 3.3):  # rear/front bumper measured from rear axle
        for lateral in (-.875, .875):
            cx = x + longitudinal * np.cos(yaw) - lateral * np.sin(yaw)
            cy = y + longitudinal * np.sin(yaw) + lateral * np.cos(yaw)
            visible = (cx >= forward.min()) & (cx <= forward.max())
            margin = np.minimum(slopes[0]*cx + intercepts[0] - cy,
                                cy - slopes[1]*cx - intercepts[1])
            clearance = np.minimum(clearance, np.where(visible, margin, np.inf).min(axis=1))
    # Prefer the centre target when equally clear; otherwise reduce encroachment.
    score = np.minimum(clearance, .10) - np.abs(angles - nominal)
    return float(angles[np.argmax(score)])


def measure(rgb, pitch=0., overlay=None):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (18, 75, 85), (39, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 195), (179, 62, 255))
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    asphalt = asphalt_mask(red, green, blue)
    lane, line, steering, width = ground_markings(yellow, white, pitch, overlay, asphalt)
    return lane, line, signal_color(hsv), yellow, white, steering, width
