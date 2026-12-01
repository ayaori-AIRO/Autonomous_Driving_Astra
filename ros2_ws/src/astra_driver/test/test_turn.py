from time import monotonic

import numpy as np
import pytest

from astra_driver.turn import X, Y, TurnView
from astra_driver.controller import CourseController
from astra_driver.course import TURNS


def observed_view(road):
    view = TurnView()
    view.grid[:] = np.where(road, 1, -1)
    view.last_seen.fill(0)
    view.pose = np.zeros(3)
    view.seen_at = monotonic()
    return view


def test_direction_does_not_command_turn_through_closed_kerb():
    corridor = np.abs(Y) < 1.7
    for sign in (-1, 1):
        blocked = observed_view(corridor)
        assert abs(blocked.choose(sign * np.pi/2, None)) < .15
        opening = corridor | ((X > 1) & (X < 9) & (sign * Y > -1.7))
        visible = observed_view(opening)
        assert sign * visible.choose(sign * np.pi/2, None) > .15


def test_blind_prediction_expires_in_time_or_distance():
    view = observed_view(np.abs(Y) < 2)
    assert view.choose(.2, None) is not None
    view.pose[0] = 2.1
    assert view.choose(.2, None) is None
    view.pose[0] = 0.
    view.seen_at -= 1.1
    assert view.choose(.2, None) is None


def test_open_junction_with_kerb_only_in_far_field():
    view = TurnView()
    frame = np.full((240, 320, 3), (80, 82, 88), np.uint8)
    frame[:133] = (155, 154, 145)
    view.update(frame, -.096, [0, 0], 0.)
    assert view.choose(1.2, None) > 0.


def test_no_map_steering_when_turn_image_is_missing():
    c = CourseController()
    c.progress = TURNS[0][0] + 2
    c.heading = 0.
    assert c.drive() == (0., 0.)
    c.turn_active = True
    c.turn_angle = -.36
    assert c.drive()[1] == -.36


def test_exit_target_is_on_right_of_visible_yellow_in_both_turns():
    for bearing in (-1.1, 1.1):
        view = TurnView()
        along = X*np.cos(bearing) + Y*np.sin(bearing)
        across = -X*np.sin(bearing) + Y*np.cos(bearing)
        view.yellow[:] = (abs(across-2.) < .18) & (along > 3) & (along < 10)
        view.yellow[(abs(across-2.65) < .13) & (along > 2) & (along < 12)] = 1
        _, offset = view.exit_centre(bearing)
        assert abs(offset - (2. - view.half_width)) < .1


def test_missing_paint_transforms_previous_boundary_with_odom_and_imu():
    from astra_driver.turn import CELL, ORIGIN

    view = TurnView()
    view.pose = np.zeros(3)
    # A remembered obstacle 4.8 m ahead, 1.6 m left of the original car.
    column, row = ORIGIN + [30, 10]
    view.grid[row, column] = -1
    view.last_seen[row, column] = 0.
    # Move 1.6 m forward, then face left: the same point is now 1.6 m
    # forward, 3.2 m right. A blank frame provides no new observations.
    view.update(np.zeros((240, 320, 3), np.uint8), 0., [10*CELL, 0], np.pi/2)
    column, row = ORIGIN + [10, -20]
    assert view.grid[row, column] == -1
    assert view.last_seen[row, column] == 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_median_entry_bends_around_near_kerb_before_joining_straight_exit(side):
    from astra_driver.overlay import LaneOverlay

    road = (X < 8.) | (abs(Y) < 1.6) | (abs(Y-5) < 1.6)
    tongue = (X >= 5) & (X <= 6) & (side*Y > .65)
    view = observed_view(road & ~tongue)
    overlay = LaneOverlay()
    angle = view.divided_lane_angle(overlay)
    assert angle is not None and side*angle < 0.
    path = overlay.entry_path
    assert side*path[np.argmin(abs(path[:, 0]-5.5)), 1] < -.3
    assert abs(path[-1, 1]) < .5

    # Keep the same identifiable exit but close every near-field route.
    view.grid[(X > 4) & (X < 5)] = -1
    assert view.divided_lane_angle(approach_angle=0.) is None
