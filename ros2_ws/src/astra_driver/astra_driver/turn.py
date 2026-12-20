"""Local, camera-built road grid for intersection turns. Coordinates in metres."""
from collections import deque
import math
from time import monotonic

import cv2
import numpy as np

from .vision import asphalt_mask, sunlit_yellow


# Column increases forward; row increases to the vehicle's left.
CELL = .16
ORIGIN = np.array([40, 100])
ROWS, COLS = 200, 160
Y, X = np.indices((ROWS, COLS), dtype=np.float32)
X = (X - ORIGIN[0]) * CELL
Y = (Y - ORIGIN[1]) * CELL


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def _entry_paths():
    # Steer into the opening, then countersteer to line up with the exit.
    first, second, third, switch = np.meshgrid(
        np.linspace(-.36, .36, 13), np.linspace(-.48, .48, 9),
        np.linspace(-.48, .48, 7), [2., 4.5, 7.])
    travel = np.arange(.25, 13.01, .25)
    angles = np.where(travel <= switch.reshape(-1, 1), first.reshape(-1, 1),
                      np.where(travel <= switch.reshape(-1, 1) + 3., second.reshape(-1, 1),
                               np.where(travel <= switch.reshape(-1, 1) + 6., third.reshape(-1, 1), 0.)))
    delta = .25*np.tan(angles)/2.5
    yaw = np.cumsum(delta, axis=1)
    x = -1.25 + np.cumsum(.25*np.cos(yaw-delta/2), axis=1)
    y = np.cumsum(.25*np.sin(yaw-delta/2), axis=1)
    return first.ravel(), second.ravel(), x, y, yaw


ENTRY_FIRST, ENTRY_SECOND, ENTRY_X, ENTRY_Y, ENTRY_YAW = _entry_paths()
ENTRY_COS, ENTRY_SIN = np.cos(ENTRY_YAW), np.sin(ENTRY_YAW)
ENTRY_CENTRE_X = ENTRY_X + 1.25*ENTRY_COS
ENTRY_CENTRE_Y = ENTRY_Y + 1.25*ENTRY_SIN


def _footprint_samples():
    for length in (-.8, .2, 1.25, 2.3, 3.3):
        for side in (-.875, 0., .875):
            x = ENTRY_X + length*ENTRY_COS - side*ENTRY_SIN
            y = ENTRY_Y + length*ENTRY_SIN + side*ENTRY_COS
            col = np.rint(x/CELL + ORIGIN[0]).astype(np.int32)
            row = np.rint(y/CELL + ORIGIN[1]).astype(np.int32)
            yield row*COLS + col, x < 3.8


ENTRY_FOOTPRINT = tuple(_footprint_samples())


class TurnView:
    def __init__(self, school=False):
        self.school = school
        self.grid = np.zeros((ROWS, COLS), np.int8)  # 0 unseen, ±1 road/kerb, ±2 kerb paint/interior paint
        self.last_seen = np.full((ROWS, COLS), -10., np.float32)
        self.epoch = monotonic()
        self.pose = None
        self.seen_at = -math.inf
        self.seen_position = np.zeros(2)
        self.last_angle = 0.
        self.yellow = np.zeros((ROWS, COLS), np.uint8)
        self.half_width = 1.65
        self.corner_open = False
        self.crossing_lane_point = None
        self.island_median_points = deque(maxlen=24)
        self.island_exit_line = None

    def update(self, rgb, pitch, position, heading):
        pose = np.r_[position, heading]
        if self.pose is not None:
            dx, dy = pose[:2] - self.pose[:2]
            # Transform the previous view into the current car frame.
            c, s = math.cos(heading), math.sin(heading)
            translation = np.array([c*dx + s*dy, -s*dx + c*dy])
            affine = cv2.getRotationMatrix2D(tuple(map(float, ORIGIN)),
                                             np.degrees(heading-self.pose[2]), 1.)
            affine[:, 2] -= translation / CELL
            self.grid = cv2.warpAffine(self.grid, affine, (COLS, ROWS), flags=cv2.INTER_NEAREST)
            self.last_seen = cv2.warpAffine(self.last_seen, affine, (COLS, ROWS), flags=cv2.INTER_NEAREST,
                                      borderValue=-10.)
        self.pose = pose
        self.yellow.fill(0)
        h, w = rgb.shape[:2]
        tilt = pitch + np.deg2rad(5)
        c, s = math.cos(tilt), math.sin(tilt)
        depth = np.maximum(.1, (X-1.4)*c + 1.2*s)
        u = w/2 - w/2 * Y/depth
        v = h/2 + w/2 * (1.2*c - (X-1.4)*s)/depth
        visible = (X > 2) & (u >= 1) & (u < w-1) & (v > h*.43) & (v < h*.95)
        bird = cv2.remap(rgb, u.astype('f'), v.astype('f'), cv2.INTER_LINEAR)
        r,g,b = bird.astype(np.int16).transpose(2,0,1)
        # Campus asphalt is cool grey; pavement and grass are warmer.
        asphalt = asphalt_mask(r, g, b, self.school)
        paint = ((np.minimum(np.minimum(r,g),b) > 175) &
                 (np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b) < 36))
        # Bridge narrow white zebra/stop stripes only between observed asphalt.
        joined = cv2.morphologyEx(asphalt.astype('B'), cv2.MORPH_CLOSE,
                                  np.ones((7,7), np.uint8)).astype(bool)
        road = asphalt | (paint & joined)
        near = visible & (X < 10) & (abs(Y) < 6)
        # Inside a wide junction the near field can consist entirely of
        # asphalt. The far lip or a side kerb still anchors the observation.
        if road[near].sum() < 25 or np.count_nonzero(visible & ~road) < 15:
            return
        self.seen_at = monotonic()
        self.seen_position = np.array(position)
        self.yellow[:] = visible & (r > 100) & (g > 90) & (b*1.5 < np.minimum(r,g))
        if self.school:
            self.yellow |= visible & sunlit_yellow(r, g, b)
        # Interior white paint on a crosswalk is traversable. Retain the
        # painted boundary next to pavement as part of the kerb obstacle.
        pavement = cv2.morphologyEx((visible & ~(paint | asphalt)).astype('B'), cv2.MORPH_OPEN,
                                    np.ones((3, 3), 'B'))
        near_kerb = cv2.dilate(pavement, np.ones((5, 5), 'B')) > 0
        surface = np.where(paint & ~near_kerb, -2, -1)
        surface[road] = 1
        surface[road & paint & near_kerb] = 2
        self.grid[visible] = surface[visible]
        self.last_seen[visible] = self.seen_at - self.epoch

    def divided_lane_angle(self, overlay=None, approach_angle=None, *, inside_crossing=False):
        """Target the roadway between the median's right edge and the outer kerb."""
        if monotonic() - self.seen_at > .5:
            return None
        fresh = self.last_seen > monotonic() - self.epoch - .5
        centres = []
        for forward in np.arange(6., 18.1, 1.):
            column = ORIGIN[0] + round(forward/CELL)
            strip = np.where(fresh[:, column], self.grid[:, column], 0)
            edges = np.flatnonzero(np.diff(np.r_[False, strip > 0, False]))
            bands = []
            for low, high in edges.reshape(-1, 2):
                if (low > 0 and high < ROWS and strip[low-1] < 0 and strip[high] < 0
                        and 1.9 <= (high-low)*CELL <= 5.8):
                    bands.append((low, high))
            if overlay is not None:
                overlay.candidates.extend((forward, ((lo+hi-1)/2 - ORIGIN[1])*CELL)
                                          for lo, hi in bands)
            # Rows increase to the left. The first band of the pair is the
            # right-hand carriageway. Require visible pavement between them.
            for (low, high), (left, _) in zip(bands, bands[1:]):
                centre = ((low + high - 1)/2 - ORIGIN[1])*CELL
                if ((high-low)*CELL <= 4.6 and .45 <= (left-high)*CELL <= 5. and np.all(strip[high:left] < 0)
                        and abs(centre) < 4.):
                    centres.append((forward, centre))
                    break
        if len(centres) >= 3:
            distances, offsets = np.array(centres).T
            slope, intercept = np.polyfit(distances, offsets, 1)
            if abs(slope) <= .45 and np.max(abs(offsets - slope*distances - intercept)) <= .45:
                if overlay is not None:
                    overlay.divided_centres = centres
                return self.entry_angle(slope, intercept, fresh, overlay, exit_start=distances.min())
        if inside_crossing:
            # Once alongside the median the far edge of the opposite lane
            # can leave the image. Trace our own bounded strip from near to far.
            track = []
            opposite_rows = 0
            for forward in range(3, 13):
                col = ORIGIN[0] + round(forward/CELL)
                strip = np.where(fresh[:, col], self.grid[:, col], 0)
                runs = np.flatnonzero(np.diff(np.r_[False, strip > 0, False])).reshape(-1, 2)
                matches = []
                for index, (lo, hi) in enumerate(runs):
                    centre = ((lo+hi-1)/2 - ORIGIN[1])*CELL
                    if not (0 < lo and hi < ROWS and strip[lo-1] < 0 and strip[hi] < 0
                            and 1.9 <= (hi-lo)*CELL <= 4.6):
                        continue
                    if track:
                        if abs(centre-track[-1][1]) > .65:
                            continue
                    elif not lo <= ORIGIN[1] < hi:
                        continue
                    matches.append((centre, index, hi))
                if len(matches) != 1:
                    break
                centre, index, hi = matches[0]
                track.append((forward, centre))
                if index + 1 < len(runs):
                    left, end = runs[index + 1]
                    if (.45 <= (left-hi)*CELL <= 5. and (end-left)*CELL >= .6
                            and np.all(strip[hi:left] < 0)):
                        opposite_rows += 1
            if len(track) >= 6 and opposite_rows >= 2:
                distances, offsets = np.asarray(track).T
                slope, intercept = np.polyfit(distances, offsets, 1)
                if abs(slope) <= .45 and np.max(abs(offsets-slope*distances-intercept)) <= .45:
                    if overlay is not None:
                        overlay.divided_centres = track
                    return self.entry_angle(slope, intercept, fresh, overlay, exit_start=distances[0])
        if approach_angle is not None:
            return self.entry_angle(np.tan(approach_angle), 0., fresh, overlay)
        return None

    def gap_angle(self, gap, target, overlay):
        now = monotonic()
        if now - self.seen_at > .5:
            return None
        # Mark the exterior of each detected stripe so even a path wholly
        # outside the lane fails the same clearance check as a kerb strike.
        outside = np.zeros_like(self.grid, dtype=bool)
        for forward, left, right in gap.rows:
            col = ORIGIN[0] + round(forward/CELL)
            outside[:, col] |= (Y[:, col] <= right + .08) | (Y[:, col] >= left - .08)
        slope, offset, start = target
        return self.entry_angle(slope, offset, self.last_seen > now-self.epoch-.5,
                                overlay, exit_start=start, lane_exterior=outside)

    def entry_angle(self, slope, intercept, fresh, overlay=None, exit_start=None, lane_exterior=None):
        # The target ranks paths only after the near-field footprint check.
        obstacle = fresh & ((self.grid == -1) | (self.grid == 2))
        if lane_exterior is not None:
            obstacle |= lane_exterior
        clearance = cv2.distanceTransform((~obstacle).astype('B'), cv2.DIST_L2, 5) * CELL
        margins = np.full(ENTRY_X.shape, 3., dtype=np.float32)
        for indices, blind in ENTRY_FOOTPRINT:
            observed = fresh.ravel()[indices]
            local = np.where(observed, clearance.ravel()[indices], np.where(blind, 3., 0.))
            np.minimum(margins, local, out=margins)
        clear = margins >= .15
        horizon = np.where(clear.all(axis=1), clear.shape[1], np.argmin(clear, axis=1))
        error = np.abs(ENTRY_CENTRE_Y - slope*ENTRY_CENTRE_X - intercept)
        feasible = horizon >= 20  # At least 5 m of fully checked travel at 2.6 m/s.
        if exit_start is not None:
            at_exit = ENTRY_CENTRE_X >= exit_start
            feasible &= np.all(~at_exit | (error <= 1.), axis=1)
            feasible &= error[:, -1] <= 1.
        if lane_exterior is not None:
            # Only follow a path checked all the way into the observed lane.
            last = np.maximum(horizon - 1, 0)
            reached = ENTRY_CENTRE_X[np.arange(len(last)), last]
            feasible &= reached >= exit_start + .5
        if not feasible.any():
            return None
        margin = margins[:, :20].min(axis=1)
        cost = (error[:, -10:].mean(axis=1) + .35*error.mean(axis=1)
                + 2.*abs(ENTRY_YAW[:, -1]-np.arctan(slope))
                + np.maximum(.4-margin, 0)
                + abs(ENTRY_FIRST) + .6*abs(ENTRY_FIRST-self.last_angle) + .15*abs(ENTRY_SECOND-ENTRY_FIRST))
        cost += .45*(clear.shape[1]-horizon)
        best = np.argmin(np.where(feasible, cost, np.inf))
        if overlay is not None:
            overlay.entry_path = np.column_stack((ENTRY_CENTRE_X[best], ENTRY_CENTRE_Y[best]))[:horizon[best]]
        self.last_angle = float(ENTRY_FIRST[best])
        return self.last_angle

    def approach_paint_end(self):
        """Forward distance to the visible end of our longitudinal yellow line."""
        count, labels = cv2.connectedComponents(self.yellow)
        ends = []
        for label in range(1, count):
            x, y = X[labels == label], Y[labels == label]
            if (x.min() > 4.5 or not 3. < x.max() < 12. or np.ptp(x) < .8
                    or y.min() < .15 or y.max() > 3. or np.ptp(y) > .75):
                continue
            if abs(np.polyfit(x, y, 1)[0]) > .3:
                continue
            # A stripe disappearing behind another object is not an opening.
            beyond = ((X > x.max()) & (X < x.max()+1.)
                      & (abs(Y-np.median(y)) < .3))
            fresh = self.last_seen[beyond] > monotonic() - self.epoch - .5
            if np.mean(fresh & (self.grid[beyond] == 1)) >= .8:
                ends.append(x.max())
        return max(ends, default=None)

    def exit_fragment_offset(self, bearing):
        """Use short yellow fragments when glare breaks up the exit median."""
        mask = self.yellow > 0
        x, y = X[mask], Y[mask]
        c, s = math.cos(bearing), math.sin(bearing)
        along = x*c + y*s
        across = y*c - x*s
        valid = (along > 2.) & (along < 10.)
        side = across[valid]
        if (len(side) < 8 or np.ptp(along[valid]) <= .9
                or np.ptp(np.percentile(side, [10, 90])) >= .95):
            return None
        # Favour the stripe nearer our lane when both yellow lines are visible.
        return np.percentile(side, 28) - self.half_width

    def exit_centre(self, bearing):
        """Find a painted centreline parallel to the intended exit, in camera coordinates."""
        contours, _ = cv2.findContours(self.yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tangent = np.array([np.cos(bearing), np.sin(bearing)])
        normal = np.array([-tangent[1], tangent[0]])
        lines = []
        for contour in contours:
            pts = (contour[:,0].astype(float) - ORIGIN) * CELL
            if len(pts) < 12:
                continue
            along = pts @ tangent
            across = pts @ normal
            length = np.ptp(along)
            if length < 2.2:
                continue
            if np.max(along) < 3:
                continue
            # Use the observed line's angle as well as its lateral placement.
            slope, intercept = np.polyfit(along, across, 1)
            # Oblique exits can differ from the nominal turn by over 30 degrees.
            # Measure stripe thickness perpendicular to its fitted direction.
            residuals = across - slope*along
            thickness = np.ptp(residuals) / np.hypot(1., slope)
            if abs(slope) > .84 or thickness > .95:
                continue
            # At distance the two yellow stripes can form one contour.
            if thickness > .45:
                intercept = np.quantile(residuals, .15)
            lines.append((length, slope, intercept, along.min(), along.max()))
        if not lines:
            return None
        anchor = max(lines, key=lambda line: line[0])
        _, slope, intercept, start, end = anchor
        # Compare parallel stripes over the stretch where both are visible.
        # Across increases to the left of the exit, so the inner stripe is lower.
        for _, other_slope, other_intercept, lo, hi in lines:
            overlap = np.array([max(start, lo), min(end, hi)])
            if overlap[1] - overlap[0] < 2.:
                continue
            separation = (anchor[1] - other_slope)*overlap + anchor[2] - other_intercept
            if np.all((separation > 0.) & (separation < .8)):
                midpoint = overlap.mean()
                if other_slope*midpoint + other_intercept < slope*midpoint + intercept:
                    slope, intercept = other_slope, other_intercept
        scale = np.hypot(1., slope)
        return (normal - slope*tangent)/scale, intercept/scale - self.half_width

    def far_exit_lane(self, bearing, known, stations=(0., 1., 2., 3., 4.)):
        """Estimate the receiving lane from the far kerb along the requested exit."""
        tangent = np.array([np.cos(bearing), np.sin(bearing)])
        normal = np.array([-tangent[1], tangent[0]])
        # Cast parallel rays across the receiving road. Require asphalt before
        # the lip and continuous non-road beyond it on several adjacent rays.
        distances = np.arange(-16. if bearing < 0 else -3., 18., CELL)
        edges = []
        for station in stations:
            x, y = station*tangent[:, None] - normal[:, None]*distances
            col, row = np.rint(x/CELL + ORIGIN[0]).astype(int), np.rint(y/CELL + ORIGIN[1]).astype(int)
            inside = (col >= 0) & (col < COLS) & (row >= 0) & (row < ROWS)
            col, row = col.clip(0, COLS-1), row.clip(0, ROWS-1)
            surface = np.where(inside & known[row, col], self.grid[row, col], 0)
            for i in np.flatnonzero((surface[1:] < 0) & (surface[:-1] > 0)) + 1:
                if i >= 7 and i+4 <= len(surface) and np.all(surface[i-7:i] > 0) and np.all(surface[i:i+4] < 0):
                    edges.append(distances[i])
                    break
        if len(edges) >= 3 and np.ptp(edges) < 1.2:
            return normal, self.half_width - np.median(edges)
        return None

    def observe_t_junction_kerb(self, rgb, depth_mm, bearing):
        """Anchor the outer edge of the receiving road using aligned front depth."""
        h, w = depth_mm.shape
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        road = asphalt_mask(r, g, b, self.school)
        # The far edge has road immediately below it and pavement above it.
        rows, cols = np.nonzero(road[4:-4] & road[6:-2] & road[8:]
                                & ~road[2:-6] & ~road[:-8])
        rows += 4
        z = depth_mm[rows, cols].astype(float) * .001
        tilt = math.radians(5)
        x = 1.4 + z*(math.cos(tilt) - (rows-h/2)/(w/2)*math.sin(tilt))
        y = z*(w/2-cols)/(w/2)
        along = x*np.cos(bearing) + y*np.sin(bearing)
        outward = x*np.sin(bearing) - y*np.cos(bearing)
        valid = (rows > .42*h) & (z > 1.) & (outward > 2.) & (outward < 30.)
        edges = []
        for station in np.arange(-1., 7., .5):
            values = outward[valid & (along >= station) & (along < station+.5)]
            if values.size >= 3:
                edges.append((station+.25, np.quantile(values, .8)))
        if len(edges) < 8:
            return
        stations, distances = np.array(edges).T
        # Long, transverse support rejects a single side kerb or tree shadow.
        support = np.abs(distances[:, None] - distances) < .65
        good = support[np.argmax(support.sum(axis=1))]
        if good.sum() < 7 or np.ptp(stations[good]) < 3.5:
            return
        normal_heading = self.pose[2] + bearing + np.pi/2
        normal = np.array([np.cos(normal_heading), np.sin(normal_heading)])
        offset = self.half_width - np.median(distances[good])
        point = self.pose[:2] + offset*normal
        if self.crossing_lane_point is None:
            self.crossing_lane_point = point
        else:
            # The outer road edge is stationary. Do not switch to the
            # parallel grass boundary behind the sidewalk as it comes into view.
            drift = (point - self.crossing_lane_point) @ normal
            if abs(drift) < .65:
                self.crossing_lane_point += .12*drift*normal

    def observe_island_median(self, rgb, depth_mm, bearing):
        """Locate the yellow exit stripe beyond the islands in front-camera depth."""
        h, w = depth_mm.shape
        top = int(.43*h)
        hsv = cv2.cvtColor(rgb[top:], cv2.COLOR_RGB2HSV)
        rows, cols = np.nonzero(cv2.inRange(hsv, (16, 60, 14), (40, 255, 255)))
        rows += top
        z = depth_mm[rows, cols].astype(float)*.001
        down = (rows-h/2)/(w/2)
        tilt = math.radians(5.)
        x = 1.4 + z*(math.cos(tilt)-down*math.sin(tilt))
        y = z*(w/2-cols)/(w/2)
        height = 1.2 - z*(math.sin(tilt)+down*math.cos(tilt))
        along = x*math.cos(bearing) + y*math.sin(bearing)
        across = -x*math.sin(bearing) + y*math.cos(bearing)
        if abs(bearing) < .70:
            # Once facing the exit, nearby paint gives a more precise line
            # than the distant, partly occluded median seen on the approach.
            near = (z > 1.) & (abs(height) < 1.) & (along > 2.) & (along < 10.) & (abs(across) < 4.)
            forward, lateral = along[near], across[near]
            stations, counts = np.unique(np.floor(forward/.5), return_counts=True)
            samples = []
            for station in stations[counts >= 3]:
                at_station = (forward >= station*.5) & (forward < (station+1)*.5)
                samples.append((np.median(forward[at_station]), np.quantile(lateral[at_station], .25)))
            if len(samples) >= 5:
                u, v = np.array(samples).T
                slope, intercept = np.polyfit(u, v, 1)
                if np.ptp(u) >= 2. and abs(slope) < .25 and np.max(abs(v-slope*u-intercept)) < .28:
                    heading = self.pose[2] + bearing
                    normal = np.array([-math.sin(heading), math.cos(heading)])
                    self.island_exit_line = (self.pose[:2] + intercept*normal, heading + math.atan(slope))
            return
        valid = (z > 2.) & (z < 34.) & (abs(height) < 2.) & (along > 4.) & (along < 26.)
        across = across[valid]
        stations = np.floor(along[valid]/.5).astype(int)
        # The incoming longitudinal stripe, a lamp, and a few isolated yellow
        # pixels cannot supply a continuous stripe along the requested branch.
        best_support, offset = 0, None
        for band in np.unique(np.rint(across/.3)):
            near = abs(across-band*.3) < .43
            occupied = np.unique(stations[near])
            for run in np.split(occupied, np.flatnonzero(np.diff(occupied) > 2)+1):
                if len(run) < 5 or len(run) <= best_support or run[-1]-run[0] < 5:
                    continue
                support = near & (stations >= run[0]) & (stations <= run[-1])
                if support.sum() >= 12:
                    best_support, offset = len(run), np.median(across[support])
        if offset is not None:
            angle = self.pose[2] + bearing
            normal = np.array([-math.sin(angle), math.cos(angle)])
            point = self.pose[:2] + offset*normal
            self.island_median_points.append(point)

    def island_lane_angle(self, remaining):
        """Fit a left arc from the approach to the measured outbound lane."""
        if self.island_exit_line is not None:
            point, heading = self.island_exit_line
            normal = np.array([-math.sin(heading), math.cos(heading)])
            centre = (point-self.pose[:2]) @ normal - 1.65
            return float(np.clip(wrap(heading-self.pose[2]) + math.atan2(centre, 3.5), -.43, .43))
        if len(self.island_median_points) < 3:
            return None
        angle = self.pose[2] + remaining
        normal = np.array([-math.sin(angle), math.cos(angle)])
        offsets = (np.array(self.island_median_points)-self.pose[:2]) @ normal
        median = np.median(offsets)
        if np.count_nonzero(abs(offsets-median) < 1.) < 3:
            return None
        # Use a metric lane half-width with the metric depth observations.
        # A flat-ground pixel projection shrinks the width in this junction.
        centre = median - 1.65
        if remaining <= .5:
            return float(np.clip(remaining + math.atan2(centre, 3.5), -.43, .43))
        bend = 1.-math.cos(remaining)
        distance = 1.25*math.sin(remaining) - centre
        if remaining > 1.48 and distance > 7.5*bend + .5:
            return float(np.clip(remaining-math.pi/2, -.10, .10))
        return float(np.clip(math.atan2(2.5*bend, max(.1, distance-.45*bend)), 0., .52))

    def crossroads_exit_lane(self, bearing, known, exit_line):
        """Track the receiving lane across the unpainted centre of a four-way junction."""
        normal = np.array([-np.sin(bearing), np.cos(bearing)])
        heading = self.pose[2]
        c, s = np.cos(heading), np.sin(heading)
        rotation = np.array([[c, -s], [s, c]])
        target = exit_line
        if target is None:
            # Looking straight ahead here would find the continuation of our
            # approach road. Sample the far kerb down the left branch instead.
            target = self.far_exit_lane(bearing, known, stations=(6., 7., 8., 9., 10.))
        if target is None and self.crossing_lane_point is not None:
            delta = self.crossing_lane_point - self.pose[:2]
            return normal, delta @ (rotation @ normal)
        if target is None:
            # Without exit paint or kerb, wait for the cross street to open
            # beside the front axle. Its outbound lane lies in the far half.
            patch = (X >= .5) & (X <= 2.) & (Y >= -4.) & (Y <= -2.5)
            recent = self.last_seen[patch] > monotonic() - self.epoch - 3.
            if np.mean(recent & (self.grid[patch] == 1)) < .8:
                return None
            target = normal, -(1.25 + 3.*self.half_width)
        normal, offset = target
        self.crossing_lane_point = self.pose[:2] + offset*(rotation @ normal)
        return target

    def choose(self, remaining, lane_angle, overlay=None, *, right_turn=False, wait_for_opening=False, opening_lead=0., approach_angle=None, fit_left_arc=False, use_far_kerb=False, check_exit_corridor=False):
        """Score short trajectories using camera clearance and the requested exit bearing."""
        if (monotonic() - self.seen_at > 1. or self.pose is None or
                np.linalg.norm(self.pose[:2] - self.seen_position) > 2.):
            return None
        known = self.last_seen > monotonic() - self.epoch - 1.
        road = ((self.grid > 0) & known).astype('B')
        # A thin transverse paint/shadow gap is not a pavement island.
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        clearance = cv2.distanceTransform(road, cv2.DIST_L2, 3) * CELL
        exit_line = self.exit_centre(remaining) if approach_angle is None else None
        if exit_line is not None:
            normal, offset = exit_line
            paint_bearing = np.arctan2(-normal[0], normal[1])
            if abs(wrap(paint_bearing - remaining)) > .20:
                remaining = paint_bearing
        exit_target = exit_line
        if use_far_kerb and exit_target is None and remaining > .45 and approach_angle is None:
            if self.crossing_lane_point is not None:
                normal = np.array([-np.sin(remaining), np.cos(remaining)])
                heading = self.pose[2] + remaining + np.pi/2
                world_normal = np.array([np.cos(heading), np.sin(heading)])
                exit_target = normal, (self.crossing_lane_point-self.pose[:2]) @ world_normal
            else:
                exit_target = self.far_exit_lane(remaining, known)
                if exit_target is None and remaining > 1.25:
                    approach_angle = float(np.clip(remaining - np.pi/2, -.1, .1))
        if fit_left_arc and not use_far_kerb and remaining > .45 and approach_angle is None:
            exit_target = self.crossroads_exit_lane(remaining, known, exit_line)
            if exit_target is None:
                approach_angle = float(np.clip(remaining - np.pi/2, -.1, .1))
        if check_exit_corridor and exit_target is None:
            exit_target = self.far_exit_lane(remaining, known, stations=(4., 5., 6., 7., 8., 9.))
        if check_exit_corridor and exit_target is not None:
            # The yellow stripe starts beyond the crosswalk. Carry the measured
            # outbound lane backwards through the unpainted part of the turn.
            n, offset = exit_target
            corner_margin = offset + self.half_width
        else:
            corner_margin = None
        angles = np.linspace(-.58,.58,31)
        command = angles
        entry_curvature = 0.
        lead = np.zeros((len(angles), 1))
        if check_exit_corridor and remaining < -.55:
            # A corner can require advancing a little before applying lock.
            # Score the entire manoeuvre but execute only its first command.
            # Include a gentle initial bend so the vehicle can begin rounding
            # the corner while its rear axle still needs kerb clearance.
            delays = np.array([0., 1., 2., 3., 1., 2., 3.])
            entry_angle = np.repeat([0., 0., 0., 0., -.12, -.12, -.12], len(angles))
            entry_curvature = np.tan(entry_angle[:, None]) / 2.5
            lead = np.repeat(delays, len(angles))[:, None]
            angles = np.tile(angles, len(delays))
            command = np.where(lead[:, 0] > 0., entry_angle, angles)
        curvature = np.tan(angles[:,None]) / 2.5
        travel = np.arange(1., 10., .4)
        bend_travel = np.maximum(travel - lead, 0.)
        arc = bend_travel.copy()
        remaining_bend = remaining - (entry_curvature * lead)[:, 0]
        aligned = curvature[:,0]*remaining_bend > 1e-4
        arc[aligned] = np.minimum(arc[aligned], (remaining_bend[aligned, None] / curvature[aligned]))
        if abs(remaining) < .6 and (right_turn or exit_line is not None):
            # Allow a lateral correction on the exit even after reaching its
            # bearing. A steering command needs a real arc before straightening.
            arc = np.minimum(bend_travel, np.maximum(arc, 3.))
        entry = np.minimum(travel, lead)
        entry_yaw = entry_curvature * entry
        bend_yaw = curvature * arc
        yaw = entry_yaw + bend_yaw
        chord = arc * np.sinc(bend_yaw/(2*np.pi))
        x = (entry*np.sinc(entry_yaw/np.pi) - 1.25 + chord*np.cos(entry_yaw + .5*bend_yaw)
             + (bend_travel-arc)*np.cos(yaw))
        y = (.5*entry*entry_yaw*np.sinc(entry_yaw/(2*np.pi))**2
             + chord*np.sin(entry_yaw + .5*bend_yaw) + (bend_travel-arc)*np.sin(yaw))
        # Assess both sides at the front, centre and rear, in the visible or
        # recently observed corridor. Immediately under the vehicle is blind.
        worst = np.full_like(x, 3.)
        evidence = np.zeros_like(x)
        line_margin = np.full_like(x, np.inf)
        if exit_line is not None:
            tangent = np.array([normal[1], -normal[0]])
            painted = self.yellow.astype(bool) & (abs(X*normal[0] + Y*normal[1]
                                                     - offset - self.half_width) < .25)
            along = X[painted]*tangent[0] + Y[painted]*tangent[1]
        else:
            along = np.empty(0)
        if check_exit_corridor:
            # Count the outer painted edge as well as the pavement itself.
            # Leave zebra stripes traversable. A signed distance ranks paths
            # even when the current footprint already touches an edge.
            recent = self.last_seen > monotonic() - self.epoch - 3.
            kerb = recent & ((self.grid == -1) | (self.grid == 2))
            kerb_distance = CELL * (cv2.distanceTransform((~kerb).astype('B'), cv2.DIST_L2, 3)
                                    - cv2.distanceTransform(kerb.astype('B'), cv2.DIST_L2, 3))
            kerb_margin = np.full_like(x, np.inf)
        for longitudinal in (-.8, 1.25, 3.3):
            for lateral in (-.875, .875):
                cx = x + longitudinal*np.cos(yaw) - lateral*np.sin(yaw)
                cy = y + longitudinal*np.sin(yaw) + lateral*np.cos(yaw)
                col = np.clip(np.rint(cx/CELL + ORIGIN[0]).astype(int),0,COLS-1)
                row = np.clip(np.rint(cy/CELL + ORIGIN[1]).astype(int),0,ROWS-1)
                observed = known[row,col]
                if check_exit_corridor:
                    kerb_margin = np.minimum(kerb_margin, kerb_distance[row, col])
                if along.size:
                    station = cx*tangent[0] + cy*tangent[1]
                    beside_paint = (station >= along.min()) & (station <= along.max())
                    margin = offset + self.half_width - (cx*normal[0] + cy*normal[1])
                    line_margin = np.minimum(line_margin, np.where(beside_paint, margin, np.inf))
                if corner_margin is not None:
                    # Apply the projected boundary as the car enters the exit;
                    # the approach itself can lie outside that extrapolation.
                    toward_exit = cx*n[1] - cy*n[0]
                    margin = corner_margin - cx*n[0] - cy*n[1]
                    line_margin = np.minimum(line_margin, np.where(toward_exit > 2., margin, np.inf))
                evidence += observed
                worst = np.minimum(worst,np.where(observed, clearance[row,col], 2.))
        acceptable = (evidence[:,travel<=5].sum(axis=1) >= 9)
        # Reward progress toward the requested side only where the camera
        # supports it. A turn into a kerb loses to continuing to the opening.
        score = (1.8 * np.mean(np.minimum(worst, 1.3),axis=1)
                 - 5 * np.mean(worst < .12,axis=1)
                 - 2 * np.mean((worst < .12)[:,travel<=5],axis=1)
                 - 1.2 * abs(wrap(remaining-yaw[:,-1]))
                 - .5 * abs(command-self.last_angle)
                 - .10 * np.mean(6-evidence,axis=1))
        if exit_line is not None:
            normal, offset = exit_line
            centre_error = np.abs((x+1.25*np.cos(yaw))*normal[0]
                                  + (y+1.25*np.sin(yaw))*normal[1] - offset)
            # Far paint can be visible across an intersection before near-field
            # lane pairs appear. Reward merging on the correct side of it.
            score -= 1.4 * np.mean(np.minimum(centre_error[:,travel>6], 8.),axis=1)
        if check_exit_corridor and exit_target is not None:
            lateral_error = (x + 1.25*np.cos(yaw))*n[0] + (y + 1.25*np.sin(yaw))*n[1] - offset
            score -= 2.5*np.mean(np.abs(lateral_error[:, travel > 6.]), axis=1)
        if fit_left_arc and exit_target is not None and remaining > .45:
            # Match the arc to the receiving lane. While it is still far
            # ahead, cross straight before bending into the outbound lane.
            n, offset = exit_target
            distance = -1.25*n[0] - offset
            bearing = np.arctan2(-n[0], n[1])
            sweep = 1. - np.cos(bearing)
            # Leave room for the outside front corner as the wheels turn in.
            clearance = .65
            if use_far_kerb and self.crossing_lane_point is not None:
                # The outside front corner sweeps beyond the rear axle's arc.
                radius = 7.5
                clearance = np.hypot(radius + .875, 3.3) - radius
            distance -= clearance*sweep
            target = (0. if distance > 7.5*sweep + .5 else
                      np.arctan2(2.5*sweep, max(distance, .2)))
            score -= 15.*abs(angles-target)
        if abs(remaining) < .50 and lane_angle is not None:
            score -= 8*abs(angles-lane_angle)
        acceptable &= np.mean((worst < .10)[:, travel<=5],axis=1) < .55
        if approach_angle is not None:
            acceptable &= abs(angles - approach_angle) <= .06
            score -= 8*abs(angles - approach_angle)
        if wait_for_opening and not self.corner_open:
            # Follow a patch of road seen ahead on the right until it passes
            # alongside the front axle. A distant opening alone is too early:
            # the inside rear wheel follows a tighter arc than the front wheel.
            patch = ((X >= .65 + opening_lead) & (X <= 2.1 + opening_lead)
                     & (Y >= -3.) & (Y <= -1.8))
            recent = self.last_seen[patch] > monotonic() - self.epoch - 3.
            if np.mean(recent & (self.grid[patch] == 1)) >= .8:
                self.corner_open = True
            else:
                # The approach lane can bend left around the inside kerb.
                # Keep small corrections in both directions until the opening.
                acceptable &= abs(angles) <= .12
        if right_turn and remaining < -.55 and (not wait_for_opening or self.corner_open):
            acceptable &= angles <= 0.
        if check_exit_corridor and np.any(acceptable):
            # Evaluate both hazards on the SAME steering arc before preferring
            # one for its heading. Do not discard an early safe turn merely
            # because the entire patch beside the front axle is not open yet.
            margin = np.minimum(kerb_margin.min(axis=1), line_margin.min(axis=1))
            # A straight path can have generous clearance simply because it
            # never enters the exit. Prefer a clear arc that reaches the paint
            # when both the opening and the receiving centreline are visible.
            enters_exit = acceptable & np.isfinite(line_margin.min(axis=1)) & (margin >= CELL)
            if np.any(enters_exit):
                acceptable = enters_exit
            best_margin = np.max(margin[acceptable])
            score += 2. * np.minimum(margin, .75)
            # Among clear paths, favour making progress into the bend in the
            # first three metres instead of postponing all steering to the end.
            if remaining < -.55:
                score -= 2.5*np.abs(remaining - yaw[:, travel <= 3.].mean(axis=1))
            acceptable &= margin >= min(.35, best_margin)
            # Preserve space for the inside rear wheel as it cuts across the
            # front-wheel track. Prefer this extra buffer when achievable.
            rear_room = acceptable & (kerb_margin.min(axis=1) >= .60)
            if rear_room.any():
                acceptable = rear_room
        clear = acceptable & np.all(worst[:,travel<=6] >= .10,axis=1)
        if np.any(clear):
            acceptable = clear
        if along.size:
            # Prefer turns that keep every body corner on our side of the
            # visible exit marking. If already overlapping, favour recovery.
            # The first metre of exit paint can be the only part within
            # view. Check that encounter even at the end of the horizon.
            # Averaging it with all the unpainted samples hides a wheel strike.
            paint_margin = np.min(line_margin, axis=1)
            clear_paint = acceptable & (paint_margin >= .50)
            if clear_paint.any():
                acceptable = clear_paint
            score -= 5.*np.maximum(.50-paint_margin, 0.)
        score[~acceptable] = -np.inf
        if not np.any(acceptable):
            return None
        if overlay is not None:
            # Display only endpoints of paths the planner retained.
            end_x = x[acceptable, -1] + 1.25*np.cos(yaw[acceptable, -1])
            end_y = y[acceptable, -1] + 1.25*np.sin(yaw[acceptable, -1])
            overlay.candidates.extend(zip(end_x, end_y))
        self.last_angle = float(command[np.argmax(score)])
        return self.last_angle
