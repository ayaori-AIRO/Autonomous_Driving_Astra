"""Measure lane offset and stop-bar distance in metres from the front camera."""
import cv2
import numpy as np


def sunlit_yellow(red, green, blue):
    return ((np.minimum(red, green) - blue > 18) & (green > 42)
            & (red >= green*.95) & (green > .65*red))


def school_surface(red, green, blue):
    # Signed RGB channels. Compare red excess with brightness so the same
    # paint works in shadow and sun, including a clipped red channel.
    excess = red - np.maximum(green, blue)
    # A small absolute floor rejects dark noise. Near-neutral highlights
    # and orange/yellow paint must not turn into red pavement.
    return ((excess >= 16) & (6 * excess >= red)
            & (abs(green - blue) < 18))


def asphalt_mask(red, green, blue, school=False):
    # Campus asphalt is cool grey; the gutter and sidewalk are warmer.
    road = (blue >= red + 4) & (blue >= green + 2) & (green < 215)
    return road | school_surface(red, green, blue) if school else road


def signal_color(hsv, sunlit=False, *, near_signal=False):
    height, width = hsv.shape[:2]
    dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, 67))
    lamps = []
    # As the overhead lamp leaves the top edge, tiny distant lights and
    # yellow road paint must not take its place (5 px at 640 px width).
    min_width = max(2, round(width / 128)) if near_signal else 2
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
            clipped = near_signal and y == 0 and h >= .35*w
            if w < min_width or h < 2 or not width*.22 < x < width*.78:
                continue
            if not (.55 < w/h < 1.7 or clipped):
                continue
            # The colored disk is surrounded by a black traffic-light housing.
            region = dark[max(0, y-h//3):y+h+h//3+1, max(0, x-w):min(width, x+2*w)]
            if region.size and region.mean() > 50:
                lamps.append((w*h, color))
    if not lamps and sunlit:
        lamps.extend((area, color) for area, color, *_ in _housed_lamps(hsv, min_width))
    return max(lamps)[1] if lamps else None


def _housed_lamps(hsv, min_width):
    """Check two unlit lenses and report the housing centre (yellow slot)."""
    height, width = hsv.shape[:2]
    for color, ranges, neighbours in (
            ('red', ((0, 9), (171, 179)), (1, 2)),
            ('yellow', ((18, 37),), (-1, 1)),
            ('green', ((60, 98),), (-2, -1))):
        mask = np.zeros((int(height*.45), width), np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv[:len(mask)], (low, 76, 205), (high, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < min_width or min(w, h) < 3 or not .65 < w/h < 1.5 or not width*.22 < x < width*.78:
                continue
            cx, cy = x+w//2, y+h//2
            radius = max(1, min(w, h)//4)
            if cy < radius:
                continue
            for spacing in (1.2, 1.5, 1.8, 2.1):
                centres = [cx+round(n*w*spacing) for n in neighbours]
                if min(centres) < radius or max(centres)+radius >= width:
                    continue
                values = hsv[cy-radius:cy+radius+1, :, 2]
                if all(np.median(values[:, c-radius:c+radius+1]) < 115 for c in centres):
                    centre = cx if color == 'yellow' else centres[0 if color == 'red' else 1]
                    yield w*h, color, centre, cy, w
                    break


class WaitingSignal:
    """Match a small green lamp to the stopped vehicle's red/yellow housing."""
    def __init__(self):
        self.anchor = None
        self.last_stamp = None
        self.greens = 0

    def observe(self, rgb, stamp_ns):
        # Only count distinct camera frames, never repeated timer ticks.
        if self.last_stamp is not None:
            if stamp_ns <= self.last_stamp:
                return None
            if stamp_ns - self.last_stamp > 500_000_000:
                self.greens = 0
        self.last_stamp = stamp_ns
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        candidates = [(color, x, y, w) for _, color, x, y, w in _housed_lamps(hsv, 3)
                      if w < max(2, round(hsv.shape[1] / 128))]
        if len(candidates) != 1:
            self.greens = 0
            return None
        color, x, y, w = candidates[0]
        if color != 'green':
            self.anchor = x, y, w
            self.greens = 0
            return None
        if self.anchor is None:
            return None
        ax, ay, aw = self.anchor
        if abs(x-ax) > 2 or abs(y-ay) > 2 or abs(w-aw) > 1:
            self.greens = 0
            return None
        self.greens += 1
        return 'green' if self.greens >= 3 else None


class LaneGap:
    """Lane boundaries observed on successive image rows, in vehicle metres."""
    def __init__(self):
        self.rows = []
        self.local_road_plane = False
        self.right_stripe = []
        self.yellow_stripe = []
        self.opposite_stripe = []

    def opposite_lane(self, last_offset):
        if len(self.opposite_stripe) < 8:
            return None, None
        rows = np.asarray(self.opposite_stripe[::-1])
        x, left, offset = rows.T
        if x[0] > 5.5 or x[-1] < 7. or np.max(np.diff(x)) > .7:
            return None, None
        slope, intercept = np.polyfit(x, left, 1)
        if abs(slope) > .5 or np.max(abs(left-slope*x-intercept)) > .22:
            return None, None
        valid = np.isfinite(offset)
        measured = None
        if valid.sum() >= 5 and np.ptp(x[valid]) >= .5 and np.ptp(offset[valid]) < .4:
            measured = float(np.median(offset[valid]))
        if valid.all() or np.ptp(x[~valid]) < .6 or last_offset is None:
            return measured, None
        return measured, np.column_stack((x, left-last_offset))


    def straight_right_edge(self, rotated, half_width):
        """Follow the near entry stripe while it still parallels the approach."""
        samples = [(x, y) for x, y, _ in self.right_stripe if 2.8 <= x <= 6.5]
        if len(samples) < 8:
            return None
        x, y = np.asarray(samples[::-1]).T
        if x[0] > 3.8 or np.ptp(x) < 1.8 or np.max(np.diff(x)) > .65:
            return None
        slope, intercept = np.polyfit(x, y, 1)
        tangent = np.arctan(slope)
        if abs(rotated + tangent) > .18 or np.max(abs(y - slope*x - intercept)) > .15:
            return None
        return float(np.clip(tangent + np.arctan2(intercept + half_width, 3.), -.18, .18))

    def through_lane(self, last_width):
        """Track the through road from its continuous right paint on the local road plane."""
        if len(self.right_stripe) < 8:
            return None, None
        rows = np.asarray(self.right_stripe[::-1])
        x, right, width = rows.T
        if x[0] > 3.8 or x[-1] < 6. or np.max(np.diff(x)) > .65:
            return None, None
        slope, intercept = np.polyfit(x, right, 1)
        if abs(slope) > .4 or np.max(abs(right - slope*x - intercept)) > .20:
            return None, None
        paired = np.isfinite(width)
        measured = None
        if paired.sum() >= 5 and np.ptp(x[paired]) >= .5 and np.ptp(width[paired]) < .35:
            measured = float(np.median(width[paired]))
        if paired.all() or np.ptp(x[~paired]) < .6 or (last_width is None and measured is None):
            return measured, None
        if measured is not None and last_width is not None and abs(measured-last_width) > .45:
            return measured, None
        half = (measured if measured is not None else last_width)/2
        centres = np.column_stack((x, right + half))
        return measured, centres


    def target(self):
        if len(self.rows) < 6:
            return None
        rows = np.asarray(self.rows[::-1])  # increasing forward distance
        missing = np.isnan(rows[:, 1])
        breaks = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        for start, end in breaks.reshape(-1, 2):
            gap = rows[start:end]
            if gap[0, 0] > 7. or np.ptp(gap[:, 0]) < .6:
                continue
            # Require the right stripe to continue through the gap into a
            # locally consistent pair. Do not join a distant unrelated branch.
            ahead = rows[end:]
            if not len(ahead):
                continue
            interrupted = np.isnan(ahead[:, 1]) | (np.diff(ahead[:, 0], prepend=ahead[0, 0]) > 1.)
            end_pair = np.flatnonzero(interrupted)
            if len(end_pair):
                ahead = ahead[:end_pair[0]]
            ahead = ahead[ahead[:, 0] <= ahead[0, 0] + 4.]
            if len(ahead) < 4 or np.ptp(ahead[:, 0]) < 1. or ahead[0, 0] > 10.5:
                continue
            right = np.vstack((gap, ahead))[:, [0, 2]]
            if np.max(np.diff(right[:, 0])) > 1. or np.any(
                    abs(np.diff(right[:, 1])) > .15 + .5*np.diff(right[:, 0])):
                continue
            slopes, offsets = np.polyfit(ahead[:, 0], ahead[:, 1:], 1)
            residual = ahead[:, 1:] - (ahead[:, :1]*slopes + offsets)
            if (abs(slopes).max() <= .5 and np.ptp(slopes) <= .2
                    and abs(residual).max() <= .2):
                return slopes.mean(), offsets.mean(), ahead[0, 0]
        return None


def is_stop_bar(white, asphalt, row, left, right, forward_by_row):
    """Check the near and far edges of a transverse stripe at five columns."""
    if asphalt is None:
        return False
    cols = np.linspace(left, right - 1, 7, dtype=int)[1:-1]
    off_paint = white[:, cols] == 0
    above = off_paint[:row][::-1]
    below = off_paint[row+1:]
    bounded = above.any(axis=0) & below.any(axis=0)
    far = row - 1 - above.argmax(axis=0)
    near = row + 1 + below.argmax(axis=0)
    # Measure paint thickness between half-pixel edges on the ground plane.
    thickness = ((forward_by_row[far] + forward_by_row[far+1])
                 - (forward_by_row[near] + forward_by_row[near-1])) / 2
    # Sample two pixels beyond each paint edge to clear antialiasing.
    road_before = asphalt[np.minimum(near+1, len(white)-1), cols]
    road_after = asphalt[np.maximum(far-1, 0), cols]
    supported = bounded & (thickness >= .06) & (thickness <= .9) & road_before & road_after
    return np.count_nonzero(supported) >= 4


def _white_stripes(white, rows, mpp, asphalt):
    """Find [left, right) runs on all scanlines with a single edge pass."""
    width = white.shape[1]
    mask = np.zeros((len(rows), width + 2), dtype=bool)
    mask[:, 1:-1] = white[rows] > 0
    indices, edges = np.nonzero(mask[:, 1:] != mask[:, :-1])
    lines = indices[::2]
    left, right = edges[::2], edges[1::2]
    scale = mpp[lines]
    widths = (right - left) * scale
    stripe = (widths > .025) & (widths < .36)
    if asphalt is not None:
        # Painted lines have drivable pavement on both sides, unlike kerbs.
        spacing = np.maximum(1, np.rint(.06 / scale).astype(int))
        before, after = left - spacing, right - 1 + spacing
        stripe &= (before >= 0) & (after < width)
        stripe &= asphalt[rows[lines], before.clip(0, width-1)]
        stripe &= asphalt[rows[lines], after.clip(0, width-1)]
    offsets = (width/2 - (left + right)/2) * scale
    stops = np.cumsum(np.bincount(lines, minlength=len(rows)))
    start = 0
    for row, stop in zip(rows, stops):
        yield row, left[start:stop], right[start:stop], widths[start:stop], offsets[start:stop][stripe[start:stop]]
        start = stop


def ground_markings(yellow, white, pitch, overlay=None, asphalt=None, gap=None):
    height, width = yellow.shape
    focal = width / 2  # horizontal FOV = 90 degrees
    tilt = np.deg2rad(5) + pitch
    sine, cosine = np.sin(tilt), np.cos(tilt)
    offsets = []
    distant_offsets = []
    paired = []
    road_plane_pairs = []
    narrow_pairs = []
    grade_corrected_rows = 0
    stop_bar = local_stop_bar = None
    mount_tilt = np.deg2rad(5)
    rays = (np.arange(height) - height/2) / focal
    local_down = np.sin(mount_tilt) + rays*np.cos(mount_tilt)
    local_forward_by_row = 1.4 + 1.2*(np.cos(mount_tilt)-rays*np.sin(mount_tilt))/np.maximum(.001, local_down)
    forward_by_row = 1.4 + 1.2*(cosine-rays*sine)/np.maximum(.001, sine+rays*cosine)
    rows = np.arange(int(height*.49), int(height*.95), 2)
    rows = rows[sine + rays[rows]*cosine >= .045]
    mpp_by_row = 1.2 / (sine + rays[rows]*cosine) / focal
    for row, left, right, widths, thin in _white_stripes(white, rows, mpp_by_row, asphalt):
        ray = rays[row]
        down = sine + ray*cosine
        depth = 1.2 / down
        metres_per_pixel = depth / focal
        forward = 1.4 + depth * (cosine - ray*sine)
        # A stop bar spans our lane, unlike the individual zebra stripes.
        bars = (widths > 2.) & (widths < 5.) & (left < width/2) & (right > width/2)
        for lo, hi in zip(left[bars], right[bars]):
            if is_stop_bar(white, asphalt, row, lo, hi, forward_by_row):
                stop_bar = forward

        # On a sustained grade the nearby road pitches with the camera.
        # A transverse stripe can fail the width test on a horizontal plane.
        if abs(pitch) > .04 and 2.5 < local_forward_by_row[row] < 14.:
            local_widths = (right-left)*1.2/(focal*local_down[row])
            bars = (local_widths > 2.) & (local_widths < 5.) & (left < width/2) & (right > width/2)
            for lo, hi in zip(left[bars], right[bars]):
                if is_stop_bar(white, asphalt, row, lo, hi, local_forward_by_row):
                    local_stop_bar = local_forward_by_row[row]

        if not 3.0 < forward < 24:
            continue
        pixels = np.flatnonzero(yellow[row])
        if len(pixels):
            # Sorted column indices allow direct span and median calculations.
            splits = np.flatnonzero(np.diff(pixels) > 1) + 1
            last_run = pixels[splits[-1]:] if splits.size else pixels
        if gap is not None and asphalt is not None and local_down[row] > 0:
            # Use the road beneath the car as the reference on both sides of a grade.
            scale = down/local_down[row]
            local_x = 1.4 + depth*scale*(np.cos(mount_tilt) - ray*np.sin(mount_tilt))
            if 3. <= local_x <= 8.5:
                local_thin = thin*scale
                lane_width = np.nan
                centre = np.nan
                mpp = metres_per_pixel*scale
                edges_right = local_thin[(local_thin < 0.) & (local_thin > -3.5)]
                if len(edges_right):
                    edge = max(edges_right)
                    u = round(width/2-edge/mpp)
                    # The inside of the stripe must actually be drivable.
                    inside = asphalt[row, max(0,u-round(1.75/mpp)):u-max(1,round(.12/mpp))]
                    if inside.size and inside.mean() >= .92:
                        lane_width = np.nan
                        if len(pixels) and (pixels[-1]-pixels[0])*mpp < .9:
                            run = last_run
                            span = (u-(run[0]+run[-1])/2)*mpp
                            if .025 < len(run)*mpp < .36 and 1.85 < span < 4.4:
                                lane_width = span
                                centre = edge + span/2
                        gap.right_stripe.append((local_x, edge, lane_width))
                # The opposite outer stripe stays on the main road at a right-side
                # junction. Calibrate its distance to our lane while yellow is visible.
                opposite = local_thin[(local_thin > 1.9) & (local_thin < 6.5)]
                if len(opposite):
                    edge = min(opposite)
                    offset = edge-centre
                    gap.opposite_stripe.append((local_x, edge, offset if 2.4 < offset < 6. else np.nan))
        if not len(pixels):
            # The divided entrance road has two white edges around our lane.
            left_edge = thin[(thin > 0) & (thin < 3.6)]
            right_edge = thin[(thin < 0) & (thin > -3.6)]
            if gap is not None and forward <= 15 and len(right_edge):
                right_mark = max(right_edge)
                if not len(left_edge):
                    gap.rows.append((forward, np.nan, right_mark))
                elif 1.7 < min(left_edge) - right_mark < 4.6:
                    gap.rows.append((forward, min(left_edge), right_mark))
            if forward < 9 and len(left_edge) and len(right_edge):
                inner_left, inner_right = min(left_edge), max(right_edge)
                if 1.7 < inner_left - inner_right < 4.6:
                    paired.append((forward, inner_left, inner_right))
                    if overlay is not None:
                        overlay.candidates.append((forward, (inner_left + inner_right)/2))
                    if forward < 6.5:
                        offsets.append((inner_left + inner_right) / 2)
            continue
        mid = (pixels[len(pixels)//2] + pixels[(len(pixels)-1)//2]) / 2
        # Discard broad yellow scenery and disjoint markings at junctions.
        if ((pixels[-1]-pixels[0])*metres_per_pixel > .95
                or abs(width/2-mid)*metres_per_pixel > 14):
            continue
        # Our lane lies to the right of the yellow markings. Pick the
        # rightmost stripe, using its centre rather than its painted edge.
        stripes = np.split(pixels, splits) if splits.size else [pixels]
        valid = [run for run in stripes if .025 < len(run)*metres_per_pixel < .36]
        if not valid:
            continue
        inner = valid[-1]
        centreline = (width/2 - (inner[0] + inner[-1])/2) * metres_per_pixel
        if gap is not None and 3. <= local_forward_by_row[row] <= 8.5:
            gap.yellow_stripe.append((local_forward_by_row[row], centreline*down/local_down[row]))
        lane_widths = centreline - thin
        # A downhill road shares the vehicle's grade. Intersecting its rays
        # with a horizontal plane can make a full lane appear too narrow.
        # Validate the nearest right-hand stripe on the local road plane too,
        # and keep the overlay in its original projection.
        bounds = thin[lane_widths > 0.]
        right_mark = None
        if len(bounds):
            right_mark = max(bounds)
            span = centreline - right_mark
            local_span = span*down/max(.001, local_down[row])
            valid_width = span < 4.6 and (span > 2.1 or 2.1 < local_span < 4.6)
            # Require continuous asphalt between paint stripes; parking lines
            # beyond a bright sidewalk must not become the receiving boundary.
            right_col = round(width/2 - right_mark/metres_per_pixel)
            inset = max(1, round(.14/metres_per_pixel))
            inside = slice(inner[-1] + inset, right_col - inset)
            road = asphalt is None or (right_col-inner[-1] > 2*inset
                                       and asphalt[row, inside].mean() >= .85)
            # A bank or a change of grade can compress the projected width
            # just below 2.1 m in every row. Retain these observations only
            # for a complete two-border fit, never as a single-row estimate.
            if road and 1.85 < local_span < 4.6:
                scale = local_span/span
                local_forward = 1.4 + depth*scale*(np.cos(mount_tilt) - ray*np.sin(mount_tilt))
                if 3. < local_forward < 9.:
                    pair = (local_forward, centreline*scale, right_mark*scale)
                    if local_span <= 2.1:
                        narrow_pairs.append(pair)
                    else:
                        road_plane_pairs.append(pair)
                        if span <= 2.1:
                            grade_corrected_rows += 1
            if not (valid_width and road):
                right_mark = None
        if right_mark is None:
            offset = centreline - 1.65
        else:
            offset = (centreline + right_mark)/2
            if gap is not None and forward <= 15:
                gap.rows.append((forward, centreline, right_mark))
            if overlay is not None:
                overlay.candidates.append((forward, offset))
            if forward < 9:
                paired.append((forward, centreline, right_mark))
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
    if grade_corrected_rows >= 4:
        # Fit both edges in one plane. Mixing their apparent widths across
        # distances can put the predicted vehicle outside even a centred lane.
        road_angle = lane_steering(road_plane_pairs)
        if road_angle is not None:
            if gap is not None:
                gap.local_road_plane = True
            x, left, right = np.asarray(road_plane_pairs).T
            lane = float(np.median(((left+right)/2)[x < 6.5]))
            angle = road_angle
            width = float(np.median(left-right))
    if angle is None and len(narrow_pairs) >= 4:
        borders = sorted(road_plane_pairs + narrow_pairs)
        road_angle = lane_steering(borders)
        if road_angle is not None:
            x, left, right = np.asarray(borders).T
            lane = float(np.median(((left+right)/2)[x < 6.5]))
            angle = road_angle
            width = float(np.median(left-right))
            if overlay is not None:
                overlay.lane_centres = [(d, (l+r)/2) for d, l, r in borders]
                overlay.local_turn_plane = True
    if local_stop_bar is not None and (stop_bar is None or grade_corrected_rows >= 4):
        stop_bar = local_stop_bar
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


def lane_masks(rgb, hsv, *, school=False):
    yellow = cv2.inRange(hsv, (18, 75, 85), (39, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 195), (179, 62, 255))
    if school:
        # In backlight paint can lose most of its saturation; glare on grey
        # asphalt brightens all three channels, yellow retains a blue deficit.
        height_start = rgb.shape[0]//2
        red, green, blue = rgb[height_start:].astype(np.int16).transpose(2, 0, 1)
        yellow[height_start:] |= (
            sunlit_yellow(red, green, blue).astype('B') * 255)
        value = hsv[height_start:, :, 2]
        contrast = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, np.ones((1, 25), 'B'))
        white[height_start:] |= ((contrast > 32) & (value > 72) &
                                 (hsv[height_start:, :, 1] < 65)).astype('B') * 255
    return yellow, white


def measure(rgb, pitch=0., overlay=None, gap=None, *, school=False, near_signal=False):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow, white = lane_masks(rgb, hsv, school=school)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    asphalt = asphalt_mask(red, green, blue, school)
    lane, line, steering, width = ground_markings(yellow, white, pitch, overlay, asphalt, gap)
    return lane, line, signal_color(hsv, sunlit=school, near_signal=near_signal), yellow, white, steering, width


def recover_shaded_paint(rgb):
    """Compensate for low sun in the road ROI while preserving lamp colours."""
    h, w = rgb.shape[:2]
    patch = rgb[2*h//3:7*h//8:4, 2*w//5:3*w//5:4]
    level = np.median(patch)
    if level >= 65.:
        return rgb
    result = rgb.copy()
    result[h//2:] = cv2.convertScaleAbs(rgb[h//2:], alpha=min(2.6, 65./max(1., level)))
    return result


def approach_paint_distance(yellow, depth_mm):
    """Farthest continuous stretch of centre paint before the sixth crossing.

    The actual stop stripe can be thinner than a pixel at this range. Only
    advance over a section still bordered by the yellow median on our left.
    """
    h, w = yellow.shape
    top = int(.43*h)
    rows, cols = np.nonzero(yellow[top:, :w//2])
    rows += top
    z = depth_mm[rows, cols].astype(float)*.001
    down = (rows-h/2)/(w/2)
    tilt = np.deg2rad(5.)
    forward = 1.4 + z*(np.cos(tilt) - down*np.sin(tilt))
    height = 1.2 - z*(np.sin(tilt) + down*np.cos(tilt))
    left = z*(w/2-cols)/(w/2)
    valid = ((forward >= 3.) & (forward <= 21.) & (abs(height) < .65)
             & (left > .45) & (left < 2.8))
    bins, counts = np.unique(np.floor(forward[valid]*2), return_counts=True)
    bins = bins[counts >= 3]
    if not len(bins) or bins[0] > 9:
        return None
    run = np.split(bins, np.flatnonzero(np.diff(bins) > 2)+1)[0]
    if len(run) < 6:
        return None
    return float(run[-1]/2)
