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


def test_fourth_stop_rejects_early_bar_but_brakes_without_paint_on_red():
    c = CourseController()
    c.progress, c.turn_index, c.heading = 711.5, 2, 0.
    c.visual_angle, c.light, c.line = .1, 'green', 3.2
    c.observe_turn(np.zeros((240, 320, 3), np.uint8))
    assert c.approach_heading is None and c.drive()[1] == .1

    c.progress = course.SIGNAL_METRES[3] - 6.
    c.light, c.line = 'red', None
    assert c.drive()[0] == 0.


@pytest.mark.parametrize('station', course.SIGNAL_METRES[1:])
def test_red_approach_keeps_camera_distance_until_green(station):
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
    c.progress = course.SIGNAL_METRES[2] - 8.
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
    assert c.drive()[0] > 0 and not c.done
    c.line = 10.
    c.observe_finish_bar()
    assert c.finish_room is None
    c.observe_finish_bar()
    assert c.finish_room == pytest.approx(6.95)
    c.line = None
    c.observe_finish_bar()
    c.progress += 7.
    c.speed = 1.
    assert c.drive() == (0., 0.) and not c.done
    c.speed = 0.
    assert c.drive() == (0., 0.) and c.done
