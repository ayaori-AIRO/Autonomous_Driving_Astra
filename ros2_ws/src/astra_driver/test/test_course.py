import numpy as np
import pytest

from astra_driver import course
from astra_driver.controller import CourseController


def test_distance_integrates_path_length_and_reset():
    c = CourseController()
    for x, y in [(0, 0), (1, 0), (1, 2), (2, 2)]:
        c.wheel_motion(x, y, 1.)
    assert c.progress == 4.
    c.wheel_motion(0, 0, 0.)
    assert c.progress == 0.
    assert c.turn_index == 0


@pytest.mark.parametrize('heading', [-2.3, .2])
def test_turn_starts_at_odometer_reading_in_any_orientation(heading):
    c = CourseController()
    c.heading = heading
    frame = np.zeros((240, 320, 3), np.uint8)
    c.progress = course.TURNS[0][0] - 3.
    c.observe_turn(frame)
    assert not c.turn_active
    c.progress += 3.
    for _ in range(3):
        c.observe_turn(frame)
    assert c.turn_active and c.turn_sign == -1
    assert c.drive() == (0., 0.)  # turn needs a visible corridor
    c.progress = course.FINISH_M
    assert c.drive() == (0., 0.) and not c.done


def test_straight_crossing_rejects_left_branch():
    c = CourseController()
    c.heading = .3
    c.line, c.light = 8., 'green'
    c.observe_turn(np.zeros((240, 320, 3), np.uint8))
    c.progress = 10.
    c.heading += .1
    c.visual_angle = .4
    speed, angle = c.drive()
    assert speed > 0 and angle < 0


def test_wait_for_green_even_if_red_disappears():
    c = CourseController()
    c.visual_angle = .03
    c.line = 4.
    for c.light, speed in [('red', 0.), (None, 0.), ('green', 8./1.12)]:
        assert c.drive()[0] == pytest.approx(speed)


def test_second_signal_targets_the_offset_lane_to_the_right_of_the_median():
    from time import monotonic
    from astra_driver.turn import X, Y

    c = CourseController()
    view = c.turn_view
    view.seen_at = monotonic()
    view.last_seen.fill(view.seen_at - view.epoch)
    c.progress = course.SIGNAL_METRES[1] + 12.
    for centre, expected_sign in [(-1., -1), (0., 0), (.5, 1)]:
        road = (X < 6.) | (abs(Y-centre) < 1.5) | (abs(Y-centre-5) < 1.5)
        view.grid[:] = np.where(road, 1, -1)
        c.divided_angle = view.divided_lane_angle()
        speed, angle = c.drive()
        assert speed == 3.0 and angle is not None
        assert abs(angle) < .02 if not expected_sign else expected_sign*angle > .03
    view.grid.fill(-1)
    c.divided_angle = view.divided_lane_angle()
    assert c.drive() == (0., 0.)


def test_fourth_stop_rejects_early_bar_and_turns_on_yellow():
    c = CourseController()
    c.progress, c.turn_index, c.heading = 711.5, 2, 0.
    c.visual_angle, c.light, c.line = .1, 'green', 3.2
    c.observe_turn(np.zeros((240, 320, 3), np.uint8))
    assert c.approach_heading is None and c.drive()[1] == .1

    c.progress = course.SIGNAL_METRES[3] - 6.
    c.light, c.line = 'yellow', None
    assert c.drive()[0] > 0.


def test_red_approach_keeps_camera_distance_until_green():
    station = course.SIGNAL_METRES[1]
    c = CourseController()
    c.progress = station - 9.
    c.light, c.line, c.speed = 'red', 7., 1.5
    assert 0. < c.signal_speed(8.) < 4.
    c.progress += 4.
    c.light, c.line = None, None
    assert c.signal_speed(8.) == 0.
    c.speed = 0.
    assert c.signal_speed(8.) == 0.
    c.light = 'green'
    assert c.signal_speed(8.) == 8.


def test_fast_red_approach_brakes_before_slow_one():
    c = CourseController()
    c.progress = course.SIGNAL_METRES[1] - 8.
    c.light, c.line, c.speed = 'red', 8., 8.
    assert c.signal_speed(8.) == 0.
    c.speed = 2.
    assert c.signal_speed(8.) > 0.

def test_finish_waits_for_confirmed_camera_line_and_actual_stop():
    c = CourseController()
    c.turn_index = len(course.TURNS)
    c.progress = course.FINISH_M
    c.visual_angle = .01
    c.light = 'red'
    c.heading = 0.
    from astra_driver.vision import LaneGap
    gap = LaneGap()
    gap.right_stripe = [(x, -1.65, 3.3) for x in np.linspace(3., 8., 20)]
    c.observe_finish_lane(gap)
    assert c.drive()[0] == 3.0 and not c.done
    c.line = 10.
    c.observe_finish_bar()
    assert c.finish_room is None
    c.observe_finish_bar()
    assert c.finish_room == pytest.approx(6.95)
    c.line = None
    c.observe_finish_bar()
    c.progress += 4.
    assert 0. < c.drive()[0] < 3.
    c.progress += 3.
    c.speed = 1.
    assert c.drive() == (0., 0.) and not c.done
    c.speed = 0.
    c.local_position[1] = .55
    assert c.drive() == (0., 0.) and not c.done
    c.local_position[1] = 0.
    assert c.drive() == (0., 0.) and c.done

@pytest.mark.parametrize('signal,turn', [(2, 0), (3, 2), (4, 3), (5, 8)])
@pytest.mark.parametrize('active', [False, True])
def test_signalled_right_turn_can_proceed_on_all_colours(signal, turn, active):
    c = CourseController()
    c.progress = course.SIGNAL_METRES[signal] - 3.
    c.turn_index, c.turn_active = turn, active
    c.turn_angle = c.visual_angle = -.1
    for c.light in ('yellow', 'red', 'green'):
        speed, angle = c.drive()
        assert speed > 0. and angle == -.1 and not c.wait


@pytest.mark.parametrize('station', course.SIGNAL_METRES[:2])
def test_straight_signal_waits_on_yellow(station):
    c = CourseController()
    c.progress = station - 3.
    c.light = 'yellow'
    assert c.signal_speed(3.) == 0. and c.wait


def test_first_scenario_turn_tracks_exit_median_with_right_stripe_missing(monkeypatch):
    c = CourseController(scenario=True)
    c.progress = course.TURNS[0][0] + 15.
    c.turn_active, c.turn_sign = True, -1
    c.entry_heading, c.heading = 0., -1.3
    monkeypatch.setattr(c.turn_view, 'exit_centre', lambda bearing: (np.array([0., 1.]), -.85))
    c.observe_turn(np.zeros((240, 320, 3), np.uint8))
    assert c.visual_angle is None
    assert c.drive()[1] < -.2


@pytest.mark.parametrize('light', ['yellow', 'red'])
@pytest.mark.parametrize('station', course.SIGNAL_METRES)
def test_scenario_green_does_not_commit_before_measured_bar(station, light):
    c = CourseController(scenario=True)
    c.progress = station - 4.
    c.light, c.line = 'green', 4.
    assert c.signal_speed(2.8) == 2.8
    c.progress += 1.
    c.light, c.line = light, None
    assert c.signal_speed(2.8) == 0. and c.wait
    c.light = None
    assert c.signal_speed(2.8) == 0.
    c.light = 'green'
    assert c.signal_speed(2.8) == 2.8 and not c.wait
    c.progress = station + .1
    c.light = 'red'
    assert c.signal_speed(2.8) == 2.8 and not c.wait


def test_third_signal_without_paint_changes_after_estimated_station():
    c = CourseController(scenario=True)
    c.progress, c.light = 288., 'green'
    assert c.signal_speed(6.) == 2.8
    c.progress = 293.
    assert c.signal_speed(4.) == 2.8
    c.progress, c.light = 298.25, 'yellow'
    assert c.signal_speed(2.8) == 0. and c.wait
    c.light = 'green'
    assert c.signal_speed(2.8) == 2.8 and not c.wait


def test_observed_bar_beyond_signal_window_still_controls_braking():
    c = CourseController(scenario=True)
    c.progress, c.light, c.line = 295., 'green', 8.
    assert c.signal_speed(2.8) == 2.8
    c.progress, c.light, c.line = 300.5, 'yellow', None
    assert c.signal_speed(2.8) == 0. and c.wait


def test_late_control_cannot_accelerate_on_fresh_images():
    c = CourseController()
    assert c.limit_for_feedback(8., 1., .99) == 8.
    assert c.limit_for_feedback(8., 1.05, 1.04) == 8.
    assert c.limit_for_feedback(8., 1.45, 1.44) == pytest.approx(1.75)
    assert c.limit_for_feedback(0., 1.5, 1.49) == 0.
    assert c.limit_for_feedback(.7, 1.55, 1.54) == .7
    assert c.limit_for_feedback(8., 1.6, 1.59) == pytest.approx(2.05)
    for t in np.arange(1.65, 5., .05):
        speed = c.limit_for_feedback(8., t, t-.01)
    assert speed == 8.


def test_slow_perception_and_frozen_camera_limit_speed():
    c = CourseController()
    assert c.limit_for_feedback(8., 0., -np.inf) == 0.
    assert c.limit_for_feedback(8., .28, .0) == pytest.approx(2.5)
    for t in np.arange(.30, .46, .05):
        speed = c.limit_for_feedback(8., t, .0)
    assert speed == pytest.approx(.7/.45)
    assert c.limit_for_feedback(8., .5, .49) == pytest.approx(.7/.49)
    c.reset()
    assert c.limit_for_feedback(8., 1., 1.) == 8.


def test_partial_recovery_after_long_stall():
    c = CourseController()
    c.limit_for_feedback(8., 0., 0.)
    assert c.limit_for_feedback(0., 5., 5.) == 0.
    for i in range(1, 21):
        t = 5. + i*.25
        speed = c.limit_for_feedback(8., t, t)
        if i == 1:
            assert speed == pytest.approx(.34)
    assert speed == pytest.approx(2.8)


def test_queued_camera_frames_slow_even_when_callback_is_fast():
    c = CourseController()
    assert c.limit_for_feedback(8., 1., .98, .15) == 8.
    assert c.limit_for_feedback(8., 1.05, 1.03, .98) == pytest.approx(.7)
    assert c.limit_for_feedback(0., 1.1, 1.08, .98) == 0.
    assert c.limit_for_feedback(8., 1.15, 1.13, .1) == pytest.approx(.8)


def _small_signal_frame(color, shift=0):
    import cv2

    hsv = np.full((480, 640, 3), (0, 0, 230), np.uint8)
    hsv[177:182, 314+shift:328+shift] = (0, 0, 62)
    if color:
        x, hue = {'red': (316, 0), 'yellow': (320, 30), 'green': (325, 78)}[color]
        hsv[178:181, x+shift-1:x+shift+2] = (hue, 170, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


@pytest.mark.parametrize('station', course.SIGNAL_METRES)
def test_waiting_for_three_distinct_green_frames_at_same_housing(station):
    from astra_driver.vision import measure

    c = CourseController(scenario=True)
    c.progress = max(0., station-7.)
    c.light = 'red'
    assert c.signal_speed(8.) == 0. and c.wait
    for i, color in enumerate(['red', 'green', 'green', 'green']):
        frame = _small_signal_frame(color)
        light = measure(frame, school=True, near_signal=True)[2]
        assert light is None
        c.observe_light(light, True, frame, i*50_000_000)
        if i < 3:
            assert c.signal_speed(8.) == 0. and c.wait
        else:
            assert c.signal_speed(8.) > 0. and not c.wait


def test_unrelated_or_intermittent_small_green_cannot_release_wait():
    c = CourseController(scenario=True)
    c.wait = True
    for i, color, shift in [(1, 'green', 0), (2, 'green', 0), (3, 'green', 0),
                            (4, 'yellow', 0), (5, 'green', 20), (6, 'green', 20),
                            (7, 'green', 20), (8, 'green', 0), (9, 'green', 0),
                            (9, 'green', 0), (10, None, 0), (11, 'green', 0),
                            (12, 'green', 0), (24, 'green', 0)]:
        c.observe_light(None, True, _small_signal_frame(color, shift), i*50_000_000)
        assert c.light is None


@pytest.mark.parametrize('blocked', ['bar', 'overhead', 'moving', 'outside', 'not_waiting'])
def test_small_lamps_never_replace_confirmed_near_signal_or_start_wait(blocked):
    c = CourseController(scenario=True)
    c.wait = blocked != 'not_waiting'
    if blocked == 'bar':
        c.observed_bar_m = 297.
    if blocked == 'moving':
        c.speed = 1.
    if blocked == 'overhead':
        c.observe_light('red', True, None, 1)
    for i, color in enumerate(['red', 'green', 'green', 'green']):
        c.observe_light(None, blocked != 'outside', _small_signal_frame(color), i*50_000_000)
        assert c.light is None


def sixth_approach_image():
    # Project a continuous stripe 1.1 m to the left onto the front camera.
    yellow = np.zeros((480, 640), np.uint8)
    depth = np.zeros_like(yellow, dtype=np.uint16)
    tilt = np.deg2rad(5.)
    for row in range(236, 425):
        z = 1.2/(np.sin(tilt) + (row-240)/320*np.cos(tilt))
        u = round(320 - 320*1.1/z)
        yellow[row, u:u+4] = 255
        depth[row, u:u+4] = round(z*1000)
    return yellow, depth


@pytest.mark.parametrize('light', ['yellow', 'red'])
def test_sixth_approaches_confirmed_paint_then_brakes_at_bar(light):
    c = CourseController(scenario=True)
    c.turn_index = 8
    c.progress = 2797.
    c.light = light
    yellow, depth = sixth_approach_image()
    c.observe_sixth_approach(yellow, depth)
    assert c.signal_speed(6.) == 0.
    c.observe_sixth_approach(yellow, depth)
    assert 0. < c.signal_speed(6.) <= 2.8
    assert c.wait
    # At 2801 m the stop bar is still 16 m ahead, outside the old gate.
    c.progress = 2801.
    c.line = 16.
    assert c.signal_speed(6.) > 0.
    assert c.observed_bar_m == 2817.
    c.progress = 2813.95
    c.line = None
    assert c.signal_speed(6.) == 0.
    c.light = 'green'
    assert c.signal_speed(6.) > 0. and not c.wait


def test_sixth_no_advance_on_missing_depth_or_isolated_distant_paint():
    c = CourseController(scenario=True)
    c.turn_index, c.progress, c.light = 8, 2797., 'red'
    yellow, depth = sixth_approach_image()
    for image in (np.zeros_like(depth), np.where(depth > 8000, depth, 0)):
        for _ in range(3):
            c.observe_sixth_approach(yellow, image)
            assert c.signal_speed(6.) == 0.
            assert c.sixth_paint_m is None


@pytest.mark.parametrize('idx', range(5))
def test_earlier_signals_keep_original_fallback(idx):
    c = CourseController(scenario=True)
    c.turn_index = course.RIGHT_TURN_AT_SIGNAL.get(course.SIGNAL_METRES[idx], 0)
    c.progress = max(0., course.SIGNAL_METRES[idx] - 7.)
    c.light = 'red'
    yellow, depth = sixth_approach_image()
    for _ in range(3):
        c.observe_sixth_approach(yellow, depth)
        assert c.sixth_paint_m is None
        assert c.signal_speed(6.) == 0.
