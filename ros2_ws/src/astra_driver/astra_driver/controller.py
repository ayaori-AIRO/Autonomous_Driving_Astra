"""Select the next maneuver by odometer distance and steer from the camera."""
from math import asin, atan2, cos, pi, sin
from time import monotonic

import numpy as np

from . import course
from .turn import TurnView, wrap
from .vision import WaitingSignal, approach_paint_distance
from .fusion import LaneFusion
from .straight import StraightTracker


CRUISE_SPEED = 8.0
TURN_SPEED = 2.8
FINISH_APPROACH_SPEED = 3.0
FRONT_BUMPER_M = 2.05
STOP_CLEARANCE_M = 1.0


class CourseController:
    def __init__(self, scenario=False):
        self.scenario = scenario
        self.reset()

    def reset(self):
        self.fusion = LaneFusion()
        self.straight_tracker = None
        self.exit_track = None
        self.track_m = -np.inf
        self.started_at = monotonic()
        self.last_control = self.last_control_image = None
        self.feedback_limit = CRUISE_SPEED
        self.finished_at = None
        self.finish_lane_heading = self.finish_lane_point = None
        self.finish_lane_seen_m = -np.inf
        self.finish_bar_m = self.finish_bar_candidate_m = None
        self.progress = 0.
        self.previous = self.heading = None
        self.speed = self.pitch = 0.
        self.local_position = np.zeros(2)
        self.turn_view = TurnView(school=self.scenario)
        self.turn_index = self.exit_frames = self.entry_frames = 0
        self.turn_active = self.wait = self.done = False
        self.last_grade_distance = -np.inf
        self.turn_on_grade = False
        self.approach_paint_end_m = -np.inf
        self.turn_angle = self.visual_angle = None
        self.lane = self.line = self.light = None
        self.signal_station = self.observed_bar_m = None
        self.sixth_paint_m = self.sixth_candidate_m = None
        self.waiting_signal = None
        self.saw_near_lamp = False
        self.crossed_until = self.straight_until = -1.
        self.approach_heading = None
        self.divided_angle = None
        self.gap_active = False
        self.gap_angle = None
        self.yellow_lane_width = None
        self.last_yellow_m = -np.inf
        self.opposite_offset = None
        self.opposite_at = -np.inf

    @property
    def elapsed_text(self):
        end = monotonic() if self.finished_at is None else self.finished_at
        minutes, tenths = divmod(int((end - self.started_at) * 10), 600)
        return f'{minutes:02d}:{tenths // 10:02d}.{tenths % 10}'

    def orientation(self, q):
        self.heading = atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        self.pitch = asin(np.clip(2*(q.w*q.y - q.z*q.x), -1., 1.))

    def wheel_motion(self, x, y, speed):
        current = np.array([x, y])
        if self.previous is not None:
            step = np.linalg.norm(current - self.previous)
            if step > 2 and np.linalg.norm(current) < 1:
                self.reset()
            elif step < 3:
                self.progress += step
                if self.heading is not None:
                    forward = np.array([cos(self.heading), sin(self.heading)])
                    self.local_position += forward * np.copysign(step, speed) * cos(self.pitch)
        self.speed = speed
        self.previous = current

    def observe_finish_lane(self, gap):
        # Use only rows with both inner yellow and right white markings.
        # The crosswalk beyond the stop bar is not part of the approach lane.
        samples = [(x, right + width/2) for x, right, width in gap.right_stripe
                   if np.isfinite(width) and (self.line is None or x < self.line - .4)]
        if len(samples) < 6:
            return
        x, centre = np.asarray(samples).T
        if np.ptp(x) < 1.5:
            return
        slope, intercept = np.polyfit(x, centre, 1)
        if abs(slope) > .45 or np.max(abs(centre - slope*x - intercept)) > .15:
            return
        self.remember_finish_lane(slope, intercept)

    def remember_finish_lane(self, slope, intercept):
        self.finish_lane_heading = self.heading + atan2(slope, 1.)
        left = np.array([-sin(self.heading), cos(self.heading)])
        self.finish_lane_point = self.local_position + intercept*left
        self.finish_lane_seen_m = self.progress

    def finish_lane_errors(self):
        if self.finish_lane_point is None or self.progress - self.finish_lane_seen_m > 12.:
            return None
        normal = np.array([-sin(self.finish_lane_heading), cos(self.finish_lane_heading)])
        offset = (self.finish_lane_point - self.local_position) @ normal
        return offset, wrap(self.finish_lane_heading - self.heading)

    def observe_finish_bar(self):
        # Only the outbound straight after the last turn leads to the finish.
        if self.turn_index != len(course.TURNS) or self.line is None or not 2. < self.line < 18.:
            self.finish_bar_candidate_m = None
            return
        measured = self.progress + self.line
        if self.finish_bar_m is not None:
            if abs(measured - self.finish_bar_m) < 2.:
                self.finish_bar_m = measured
        elif self.finish_bar_candidate_m is not None and abs(measured - self.finish_bar_candidate_m) < 1.:
            self.finish_bar_m = measured
        self.finish_bar_candidate_m = measured

    @property
    def finish_room(self):
        if self.finish_bar_m is not None:
            return self.finish_bar_m - self.progress - FRONT_BUMPER_M - STOP_CLEARANCE_M
        return None

    def track_exit(self, remaining):
        """Track the exit lane centre on a fixed axis perpendicular to the exit."""
        if self.progress - self.track_m > 3.:
            self.exit_track = None
        ref = self.entry_heading - pi/2
        lateral = self.local_position @ np.array([-sin(ref), cos(ref)])
        offset = self.turn_view.exit_fragment_offset(remaining)
        fresh = False
        if offset is not None:
            observation = lateral + offset
            if self.exit_track is None or abs(observation - self.exit_track) < .7:
                self.exit_track = (observation if self.exit_track is None
                                   else .78*self.exit_track + .22*observation)
                self.track_m = self.progress
                fresh = True
        if self.exit_track is None:
            return None, False
        return self.exit_track - lateral, fresh

    def observe_turn(self, rgb, width=None, overlay=None, gap=None, depth_mm=None):
        if self.heading is None:
            return
        self.observe_finish_bar()
        if self.turn_index == len(course.TURNS) and gap is not None:
            self.observe_finish_lane(gap)
        if gap is not None and gap.local_road_plane:
            self.last_grade_distance = self.progress
        if not self.turn_active and self.turn_index < len(course.TURNS):
            distance, direction = course.TURNS[self.turn_index]
            at_entry = self.progress >= distance - 2. and self.visual_angle is None
            self.entry_frames = self.entry_frames + 1 if at_entry else 0
            if self.entry_frames >= 3 or self.progress >= distance + (0. if direction == 'right' else 6.):
                self.entry_frames = 0
                self.turn_active = True
                self.yellow_lane_width = None
                self.opposite_offset = None
                self.turn_on_grade = (self.progress - self.last_grade_distance < 8.
                                      or abs(self.pitch) > np.deg2rad(3.))
                self.exit_frames = 0
                self.turn_view.corner_open = False
                self.turn_view.crossing_lane_point = None
                self.entry_heading = self.heading
                self.turn_sign = 1 if direction == 'left' else -1

        # Keep the plane confirmed by the approach markings through the
        # intersection, where the markings disappear. Otherwise the projected
        # opening shrinks downhill and the planner keeps selecting straight.
        local_turn = self.turn_active and self.turn_on_grade
        self.turn_view.update(rgb, 0. if local_turn else self.pitch, self.local_position, self.heading)
        island_turn = self.turn_index == 7
        if (island_turn and depth_mm is not None and not self.turn_active
                and abs(self.progress-course.TURNS[7][0]) < 15.):
            self.turn_view.observe_island_median(rgb, depth_mm, pi/2)
        protected_left = self.turn_index in (1, 4, 7)
        guard_entry_paint = protected_left or self.turn_index == 5
        if (guard_entry_paint and abs(self.progress - course.TURNS[self.turn_index][0]) <= 12.
                and (not self.turn_active or abs(wrap(self.heading-self.entry_heading)) < .15)):
            end = self.turn_view.approach_paint_end()
            if end is not None:
                self.approach_paint_end_m = self.progress + end
        if local_turn and overlay is not None:
            overlay.candidates.clear()
            overlay.local_turn_plane = True
        self.gap_active = False
        if self.at_divided_crossing():
            approach = self.visual_angle
            if self.progress < course.SIGNAL_METRES[1] + 8 and approach is None:
                approach = wrap(self.approach_heading-self.heading) if self.approach_heading is not None else 0.
            self.divided_angle = self.turn_view.divided_lane_angle(
                overlay, approach, inside_crossing=self.progress >= course.SIGNAL_METRES[1] + 8.)
            if self.scenario and self.divided_angle is None:
                # The median can first appear across a change in grade. Check
                # its visible corridor on the vehicle's local road plane too.
                local_view = TurnView(school=True)
                local_view.update(rgb, 0., self.local_position, self.heading)
                self.divided_angle = local_view.divided_lane_angle(
                    approach_angle=approach, inside_crossing=self.progress >= course.SIGNAL_METRES[1] + 8.)
            if (self.scenario and self.divided_angle is None and self.progress > course.SIGNAL_METRES[1] + 12
                    and self.lane is not None):
                # Alongside the median the opposite carriageway can leave
                # view. A measured near-lane centre still guides the exit.
                self.divided_angle = self.visual_angle
                if self.divided_angle is None:
                    self.divided_angle = float(np.clip(atan2(5*self.lane, 4.5**2+self.lane**2), -.35, .35))
        elif not self.turn_active and gap is not None:
            recent = self.progress - self.last_yellow_m < 40.
            measured, centres = gap.through_lane(self.yellow_lane_width if recent else None)
            recent_offset = self.opposite_offset if self.progress-self.opposite_at < 40. else None
            offset_measure, opposite = gap.opposite_lane(recent_offset)
            if offset_measure is not None:
                self.opposite_offset = offset_measure
                self.opposite_at = self.progress
            if centres is None:
                centres = opposite
            if measured is not None:
                self.yellow_lane_width = measured
                self.last_yellow_m = self.progress
            target = gap.target() if centres is None else None
            if centres is not None:
                lookahead = 4.5
                offset = np.interp(lookahead, centres[:, 0], centres[:, 1])
                self.gap_active = True
                self.gap_angle = float(np.clip(atan2(5*offset, lookahead**2+offset**2), -.35, .35))
                if overlay is not None:
                    overlay.local_turn_plane = True
                    overlay.candidates.clear()
                    overlay.entry_path = np.vstack(([0., 0.], centres))
            if target is not None:
                self.gap_active = True
                self.gap_angle = self.turn_view.gap_angle(gap, target, overlay)
        if width is not None and self.visual_angle is not None:
            self.turn_view.half_width = .85*self.turn_view.half_width + .15*width/2
        if not self.turn_active:
            if (self.progress > self.straight_until and self.line is not None
                    and self.line < 12 and self.light is not None
                    and any(abs(m - self.progress - self.line) < 12. for m in course.SIGNAL_METRES)):
                # Hold the approach lane across a straight junction until
                # the far carriageway is visible beyond the median nose.
                self.approach_heading = self.heading
                self.approach_position = self.local_position.copy()
                self.straight_until = self.progress + self.line + 19.
            return

        rotated = wrap(self.heading - self.entry_heading)
        station, _ = course.TURNS[self.turn_index]
        turn_size = np.deg2rad(course.OBLIQUE_TURN_DEGREES.get(station, 90.))
        remaining = wrap(self.turn_sign*turn_size - rotated)
        if self.turn_index == 1 and depth_mm is not None and abs(rotated) < .35:
            self.turn_view.observe_t_junction_kerb(rgb, depth_mm, remaining)
        lane_found = (self.turn_sign*rotated > .65 and self.visual_angle is not None
                      and self.lane is not None)
        exit_observed = lane_found and abs(remaining) < .60
        follow_exit_borders = protected_left or self.turn_sign < 0 or turn_size < pi/2
        island_angle = None
        if island_turn:
            if depth_mm is not None and (abs(rotated) < .65 or abs(remaining) < .70):
                self.turn_view.observe_island_median(rgb, depth_mm, remaining)
            island_angle = self.turn_view.island_lane_angle(remaining)
        entry_steer = None
        if self.turn_index == 6 and gap is not None and abs(rotated) < .30:
            entry_steer = gap.straight_right_edge(rotated, self.turn_view.half_width)
        final_lane = None
        if self.turn_index == 8 and abs(remaining) < .55 and gap is not None:
            # A continuous right edge fixes the lane centre even before the
            # yellow stripe resumes on the far side of the crossing.
            self.observe_finish_lane(gap)
            if self.finish_lane_seen_m != self.progress:
                _, centres = gap.through_lane(2*self.turn_view.half_width)
                if centres is not None:
                    slope, intercept = np.polyfit(centres[:, 0], centres[:, 1], 1)
                    self.remember_finish_lane(slope, intercept)
            final_lane = self.finish_lane_errors()
        if self.scenario and self.turn_index == 0 and -.95 < remaining < .40:
            # In glare a right white stripe can vanish while the receiving
            # median is already visible. Follow its tangent and half-width.
            stripe = self.turn_view.exit_centre(remaining)
            if stripe is not None:
                normal, offset = stripe
                final_lane = (offset, atan2(-normal[0], normal[1]))
        tracked_offset, fresh = None, False
        if (self.scenario and self.turn_index == 0 and -.83 < remaining < .4
                and (self.fusion.glare or self.progress - self.track_m < 4.)):
            tracked_offset, fresh = self.track_exit(remaining)
            if tracked_offset is not None:
                final_lane = (tracked_offset, remaining)
        if final_lane is not None:
            offset, heading_error = final_lane
            self.turn_angle = float(np.clip(1.1*heading_error + atan2(offset, 3.), -.38, .38))
            if tracked_offset is not None:
                last = self.turn_view.last_angle
                self.turn_angle = float(np.clip(self.turn_angle, last - .055, last + .055))
            self.turn_view.last_angle = self.turn_angle
        elif entry_steer is not None:
            self.turn_angle = self.turn_view.last_angle = entry_steer
        elif guard_entry_paint and self.progress < self.approach_paint_end_m + 1.25:
            # Keep our lane until the rear axle clears the measured paint tip.
            approach = self.visual_angle if self.visual_angle is not None else -rotated
            self.turn_angle = self.turn_view.choose(0., None, overlay,
                                                    approach_angle=float(np.clip(approach, -.1, .1)))
        elif exit_observed and follow_exit_borders and self.turn_index != 8:
            # Once facing the receiving lane use its measured two borders.
            # The intersection planner can otherwise keep favouring straight
            # travel on the wide pavement while straddling the centreline.
            self.turn_angle = self.visual_angle
            self.turn_view.last_angle = self.turn_angle
        elif island_angle is not None:
            self.turn_angle = self.turn_view.last_angle = island_angle
        else:
            if lane_found and self.turn_sign > 0 and not protected_left:
                remaining = float(np.clip(remaining, -.35, .35))
            self.turn_angle = self.turn_view.choose(remaining, self.visual_angle if lane_found else None, overlay,
                                                    right_turn=self.turn_sign < 0, fit_left_arc=protected_left,
                                                    use_far_kerb=self.turn_index == 1,
                                                    wait_for_opening=self.turn_index in (0, 2, 3),
                                                    check_exit_corridor=self.turn_index in (6, 8),
                                                    opening_lead=.8 if self.turn_index == 2 else 0.)
        aligned = lane_found and abs(self.visual_angle) < .12 and abs(self.lane) < .65
        if follow_exit_borders:
            aligned = aligned and exit_observed and abs(self.lane) < .25
        if (self.fusion.glare and self.turn_index == 0 and final_lane is not None
                and abs(remaining) < .2 and abs(offset) < .38 and abs(heading_error) < .12):
            aligned = True
        if tracked_offset is not None:
            # Memory can guide steering, but only fresh paint confirms alignment.
            aligned = fresh and abs(tracked_offset) < .24 and abs(remaining) < .10
        self.exit_frames = self.exit_frames + 1 if aligned else 0
        if self.exit_frames >= 4:
            self.turn_active = False
            self.turn_index += 1
            self.approach_paint_end_m = -np.inf

    def observe_glare_lane(self, gap, rear):
        enabled = (not self.turn_active and not self.at_divided_crossing()
                   and self.progress > self.straight_until
                   and self.turn_index < len(course.TURNS)
                   and self.progress < course.TURNS[self.turn_index][0] - 8.)
        self.fusion.update(self, gap, rear, enabled)
        # The long straight between the last left turn and the final right.
        if (enabled and self.scenario and self.heading is not None
                and self.turn_index == len(course.TURNS) - 1):
            if self.straight_tracker is None:
                self.straight_tracker = StraightTracker()
            self.straight_tracker.update(self, gap, rear)
        else:
            self.straight_tracker = None

    def at_divided_crossing(self):
        return course.SIGNAL_METRES[1] - 4 <= self.progress <= course.SIGNAL_METRES[1] + 30

    def observe_sixth_approach(self, yellow, depth_mm):
        station = course.SIGNAL_METRES[-1]
        if (not self.scenario or self.turn_index != course.RIGHT_TURN_AT_SIGNAL[station]
                or not -20. < station - self.progress < 28. or depth_mm is None):
            self.sixth_candidate_m = self.sixth_paint_m = None
            return
        distance = approach_paint_distance(yellow, depth_mm)
        if distance is None:
            self.sixth_candidate_m = None
            return
        candidate = self.progress + distance
        if (self.sixth_candidate_m is not None and abs(candidate - self.sixth_candidate_m) < 1.5
                and candidate < station + 20.):
            self.sixth_paint_m = candidate
        self.sixth_candidate_m = candidate

    def observe_light(self, light, near_signal, rgb, stamp_ns):
        self.light = light
        if near_signal and light is not None:
            self.saw_near_lamp = True
        # Only recover an existing stop at the estimated distance. Once the
        # overhead lamp or bar is confirmed, a distant lamp must not replace it.
        if (not near_signal or not self.wait or self.saw_near_lamp
                or self.observed_bar_m is not None or self.line is not None
                or abs(self.speed) >= .15):
            self.waiting_signal = None
            return
        if self.waiting_signal is None:
            self.waiting_signal = WaitingSignal()
        self.light = self.waiting_signal.observe(rgb, stamp_ns)

    def signal_speed(self, speed):
        if self.progress < self.crossed_until:
            return speed
        # Distance gates exclude distant or cross-traffic lamps. Near a
        # known signal the camera colour remains useful even if paint is lost.
        station = next((m for m in course.SIGNAL_METRES
                        if -3. <= m - self.progress < 32.), None)
        # A measured stripe can lie beyond the approximate station window.
        tracking_bar = (self.scenario and self.observed_bar_m is not None
                        and self.progress <= self.observed_bar_m + 1.)
        if (self.wait or tracking_bar) and self.signal_station is not None:
            station = self.signal_station
        if station != self.signal_station:
            self.signal_station = station
            self.waiting_signal = None
            self.saw_near_lamp = False
            self.observed_bar_m = None
        if station is None:
            return speed
        gap = station - self.progress
        sixth = self.scenario and station == course.SIGNAL_METRES[-1]
        # The confirmed approach paint can extend beyond the nominal odometer
        # window. Accept a bar near the end of that paint even on a long lap.
        near_paint = (sixth and self.sixth_paint_m is not None and self.line is not None
                      and abs(self.progress + self.line - self.sixth_paint_m) < 5.)
        if self.line is not None and (abs(self.line - gap) < 12. or near_paint):
            measured = self.progress + self.line
            if self.observed_bar_m is None or abs(measured - self.observed_bar_m) < 3.:
                self.observed_bar_m = measured
        # Keep the last camera observation as the stripe passes below the
        # bonnet. Wheel travel measures how much of that gap remains.
        distance = gap if self.observed_bar_m is None else self.observed_bar_m - self.progress
        if self.scenario:
            # Do not commit on green before reaching the measured bar.
            # Without paint, keep watching through the entire station window.
            if self.observed_bar_m is not None and distance <= 0. and not self.wait:
                self.crossed_until = self.progress + 12.
                return speed
            if (self.observed_bar_m is None and gap <= 10.
                    and course.RIGHT_TURN_AT_SIGNAL.get(station) == self.turn_index):
                speed = min(speed, TURN_SPEED)
        if self.light == 'green':
            self.wait = False
            if not self.scenario and gap < 5. and distance <= 5.:
                self.crossed_until = self.progress + 12.
        elif self.light in ('red', 'yellow'):
            self.wait = self.scenario or course.RIGHT_TURN_AT_SIGNAL.get(station) != self.turn_index
        if self.wait:
            if station == course.SIGNAL_METRES[0] and self.progress < .5:
                return 0.
            # Without a visual fix the course station is only approximate.
            target = 7. if self.observed_bar_m is None else FRONT_BUMPER_M + STOP_CLEARANCE_M
            room = distance - target
            if sixth and self.observed_bar_m is None and self.sixth_paint_m is not None:
                # Creep only as far as confirmed paint. A measured stop bar
                # always takes precedence, including after it leaves the image.
                room = max(room, self.sixth_paint_m - self.progress
                           - FRONT_BUMPER_M - STOP_CLEARANCE_M)
                speed = min(speed, TURN_SPEED)
            braking = .10*self.speed**2 + .10*abs(self.speed)
            if room <= max(.15, braking):
                return 0.
            return min(speed, 4., max(.65, room*.55))
        return speed

    def limit_for_feedback(self, speed, now, image_time, capture_delay=0.):
        """Bound requested travel per steering update when processing stalls."""
        interval = 0. if self.last_control is None else now - self.last_control
        self.last_control = now
        if not np.isfinite(image_time):
            return 0.
        # A fresh image after a long gap, a reused image, and a late timer
        # are all cases where the previous steering was held too long.
        gap = max(interval, now - image_time)
        # Do not penalize normal bridge latency. When frames queue up,
        # limit travel over the full time since capture, not just CPU time.
        age = now - image_time + capture_delay
        if age > .30:
            gap = max(gap, age)
        if self.last_control_image is not None:
            gap = max(gap, image_time - self.last_control_image)
        self.last_control_image = image_time

        # Normal 20 Hz at 8 m/s gives 0.4 m per update. During lag aim for
        # at most 0.7 m, then restore the cap at 2 m/s² without catch-up.
        target = .70 / gap if gap > .14 else CRUISE_SPEED
        self.feedback_limit = min(target, self.feedback_limit + 2. * min(.1, interval))
        return min(speed, self.feedback_limit)

    def drive(self, overlay=None):
        remaining = course.FINISH_M - self.progress
        if self.done:
            return 0., 0.
        alignment = self.finish_lane_errors() if self.turn_index == len(course.TURNS) else None
        room = self.finish_room
        if room is not None:
            if room <= max(.15, .10*self.speed**2 + .10*abs(self.speed)):
                centred = alignment is not None and abs(alignment[0]) <= .30 and abs(alignment[1]) <= np.deg2rad(6.)
                if abs(self.speed) < .15 and -.5 <= room <= .2 and centred:
                    self.finished_at = monotonic()
                    self.done = True
                return 0., 0.
            finish_speed = min(FINISH_APPROACH_SPEED, max(.65, .55*room))
        else:
            # The odometer only locates the search area. Approach slowly if
            # the stop bar is still ahead at the nominal finish distance.
            if remaining < -25.:
                return 0., 0.
            finish_speed = (FINISH_APPROACH_SPEED if self.turn_index == len(course.TURNS)
                            else max(1.2, .4*remaining))
        if self.turn_active:
            angle = self.turn_angle
            speed = TURN_SPEED
        elif alignment is not None:
            offset, heading_error = alignment
            angle = float(np.clip(1.1*heading_error + atan2(offset, 3.), -.32, .32))
            speed = FINISH_APPROACH_SPEED
            if overlay is not None:
                overlay.entry_path = None
                overlay.selected = [(4., (offset + 4.*sin(heading_error))/max(.1, cos(heading_error)))]
        elif self.at_divided_crossing():
            angle, speed = self.divided_angle, 3.0
            if overlay is not None:
                overlay.selected = overlay.divided_centres
        elif self.fusion.angle is not None:
            angle = self.fusion.angle
            speed = self.straight_tracker.speed_limit if self.straight_tracker else 3.
            if overlay is not None:
                overlay.entry_path = None
                overlay.selected = [(4.5, self.fusion.target)]
        elif self.gap_active:
            angle, speed = self.gap_angle, 3.0
        elif self.progress <= self.straight_until and self.approach_heading is not None:
            normal = np.array([-sin(self.approach_heading), cos(self.approach_heading)])
            lateral = (self.local_position - self.approach_position) @ normal
            error = wrap(self.approach_heading - self.heading)
            angle = float(np.clip(.85*error - .16*lateral, -.25, .25))
            speed = 3.5
        else:
            angle = self.visual_angle
            if overlay is not None and angle is not None:
                overlay.selected = overlay.lane_centres
            if angle is None and self.lane is not None:
                if overlay is not None:
                    overlay.selected = [(4.5, self.lane)]
                angle = float(np.clip(atan2(5*self.lane, 4.5**2+self.lane**2), -.58, .58))
            if angle is None:
                angle = self.turn_view.choose(0., None, overlay)
                speed = 2.
            else:
                speed = CRUISE_SPEED/(1 + 4*abs(angle))
        if angle is None:
            return 0., 0.
        if not self.turn_active and self.turn_index < len(course.TURNS):
            distance, _ = course.TURNS[self.turn_index]
            # The motor takes several metres to slow down before either turn.
            speed = min(speed, TURN_SPEED + .3*max(0., distance - self.progress - 2.))
        return float(self.signal_speed(min(speed, finish_speed))), float(angle)
