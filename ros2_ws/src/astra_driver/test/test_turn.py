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


def test_inside_median_tracks_own_lane_with_only_part_of_opposite_road_visible():
    centre = .28*X - .3
    view = observed_view((abs(Y-centre) < 1.6) | (abs(Y-centre-6.5) < 1.6))
    # The far edge of the opposing carriageway is outside the camera view.
    view.last_seen[(Y > centre+6.) | (X < 2.)] = -10.
    assert view.divided_lane_angle() is None
    assert view.divided_lane_angle(inside_crossing=True) > 0.
    view.grid[(X > 4) & (X < 5)] = -1
    assert view.divided_lane_angle(inside_crossing=True) is None


def test_right_turn_approach_and_exit_follow_the_visible_lane():
    c = CourseController()
    c.heading = 0.
    c.progress = TURNS[0][0] - .5
    c.lane, c.visual_angle = -.3, -.09
    assert c.drive() == (2.8, -.09)

    frame = np.zeros((240, 320, 3), np.uint8)
    c.progress = TURNS[0][0]
    c.observe_turn(frame)
    assert c.turn_active
    c.heading = -np.pi/2
    c.lane, c.visual_angle = -.7, -.15
    c.observe_turn(frame)
    assert c.turn_active and c.drive() == (2.8, -.15)


def test_right_turn_waits_for_observed_road_beside_front_axle():
    view = observed_view(np.ones_like(X, dtype=bool))
    beside = (X < 2.2) & (Y < -1.7)
    view.grid[beside] = -1
    assert abs(view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True)) <= .12
    assert not view.corner_open
    view.grid[beside] = 1
    view.last_seen[beside] = -10.
    view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True)
    assert not view.corner_open
    view.last_seen[beside] = monotonic() - view.epoch
    assert view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True) < -.12
    assert view.corner_open


def test_fourth_turn_can_start_while_third_still_waits_for_nearer_pavement():
    view = observed_view(np.ones_like(X, dtype=bool))
    view.grid[(X <= 1.45) & (Y < -1.7)] = -1
    view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True)
    assert not view.corner_open
    angle = view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True, opening_lead=.8)
    assert view.corner_open and angle < -.12


@pytest.mark.parametrize("turn_index", [0, 3, 6, 8], ids=["signal3", "signal5", "oblique", "signal6"])
def test_right_turn_uses_its_intersection_clearance_check(turn_index):
    from unittest.mock import patch

    c = CourseController()
    c.turn_index = turn_index
    c.progress, c.heading = TURNS[turn_index][0], 0.
    with patch.object(c.turn_view, 'choose', return_value=0.) as choose:
        c.observe_turn(np.zeros((240, 320, 3), np.uint8))
    assert c.turn_active
    assert choose.call_args.kwargs == dict(right_turn=True, wait_for_opening=turn_index in (0, 3), check_exit_corridor=turn_index in (6, 8), opening_lead=0., fit_left_arc=False, use_far_kerb=False)


@pytest.mark.parametrize("index", [1, 4, 5, 7])
def test_left_turn_tracks_longitudinal_paint_tip_past_camera_blind_spot(index):
    from unittest.mock import patch

    c = CourseController()
    c.turn_index = index
    c.progress, c.heading = TURNS[index][0], 0.
    view = observed_view(np.ones_like(X, dtype=bool))
    c.turn_view = view
    view.yellow[(X > 3) & (X <= 6.) & (abs(Y-1.1) < .1)] = 1
    view.yellow[(Y > 1.) & (Y < 4.) & (abs(X-8.) < .1)] = 1
    frame = np.zeros((240, 320, 3), np.uint8)
    c.progress += 6.
    with patch.object(view, 'update'), patch.object(view, 'choose', wraps=view.choose) as choose:
        c.observe_turn(frame)
        assert c.turn_active and abs(c.approach_paint_end_m-c.progress-6.) < .2
        view.yellow.fill(0)
        c.progress = c.approach_paint_end_m + .5
        c.observe_turn(frame)
        assert choose.call_args.kwargs['approach_angle'] == 0.
        c.progress += 1.
        c.observe_turn(frame)
        assert 'approach_angle' not in choose.call_args.kwargs


def test_right_turn_corner_clearance_to_painted_exit():
    view = observed_view(np.ones_like(X, dtype=bool))
    bearing = -.8
    along = X*np.cos(bearing) + Y*np.sin(bearing)
    across = -X*np.sin(bearing) + Y*np.cos(bearing)
    view.yellow[:] = (abs(across-3.) < .16) & (along > 1) & (along < 12)
    angle = view.choose(bearing, None, right_turn=True)
    # Predict the front left corner through the next six metres.
    travel = np.arange(1., 6., .4)
    curvature = np.tan(angle)/2.5
    arc = np.minimum(travel, bearing/curvature)
    yaw = arc*curvature
    x = np.sin(yaw)/curvature - 1.25 + (travel-arc+3.3)*np.cos(yaw) - .875*np.sin(yaw)
    y = (1.-np.cos(yaw))/curvature + (travel-arc+3.3)*np.sin(yaw) + .875*np.cos(yaw)
    assert np.max(-x*np.sin(bearing) + y*np.cos(bearing)) < 3.-.1


def test_almost_parallel_to_yellow_still_steers_back_into_right_lane():
    view = observed_view((Y < 4.) & (Y > -2.))
    # The left side of the car is 0.875 m from its centre. Almost finishing
    # the heading change still leaves a lateral correction to make.
    view.yellow[:] = (abs(Y-.8) < .15) & (X > 2.5) & (X < 12.)
    assert view.choose(-.06, None, right_turn=True) < -.04


def test_turn_uses_recent_approach_plane_after_paint_disappears():
    from unittest.mock import patch
    from astra_driver.vision import LaneGap

    c = CourseController()
    c.heading, c.pitch, c.turn_index = 0., .08, 2
    frame = np.zeros((240, 320, 3), np.uint8)
    c.progress = TURNS[2][0] - 3.
    gap = LaneGap()
    gap.local_road_plane = True
    with patch.object(c.turn_view, 'update', wraps=c.turn_view.update) as update:
        c.observe_turn(frame, gap=gap)
        assert update.call_args.args[1] == .08
        c.progress = TURNS[2][0]
        c.observe_turn(frame, gap=LaneGap())
        assert c.turn_active and update.call_args.args[1] == 0.
        c.progress += 12.
        c.observe_turn(frame, gap=LaneGap())
        assert update.call_args.args[1] == 0.


@pytest.mark.parametrize("sign", [-1, 1])
def test_oblique_exit_uses_measured_heading_and_metric_lane_offset(sign):
    view = TurnView()
    actual = sign * np.deg2rad(58.)
    tangent = np.array([np.cos(actual), np.sin(actual)])
    normal = np.array([-tangent[1], tangent[0]])
    along = X*tangent[0] + Y*tangent[1]
    across = X*normal[0] + Y*normal[1]
    view.yellow[:] = (abs(across - 1.2) < .15) & (along > 3.) & (along < 12.)
    estimated, centre = view.exit_centre(sign * np.pi/2)
    assert estimated == pytest.approx(normal, abs=.02)
    assert centre == pytest.approx(1.2 - view.half_width, abs=.12)


@pytest.mark.parametrize("turn_index,heading", [(4, 70.), (5, 45.), (6, -45.), (7, 70.)])
def test_turn_reacquires_paired_exit_borders(turn_index, heading):
    c = CourseController()
    c.turn_index = turn_index
    c.heading = 0.
    c.progress = TURNS[turn_index][0] + 6.
    frame = np.zeros((240, 320, 3), np.uint8)
    c.observe_turn(frame)
    c.heading = np.deg2rad(heading)
    c.lane, c.visual_angle = -.7, -.15
    c.observe_turn(frame)
    assert c.turn_active and c.drive() == (2.8, -.15)
    c.lane, c.visual_angle = -.1, -.02
    for _ in range(4):
        c.observe_turn(frame)
    assert not c.turn_active and c.turn_index == turn_index + 1


def test_left_t_junction_uses_far_kerb_only_with_visible_road_edge():
    view = TurnView()
    view.grid[:] = np.where(X < 10., 1, -1)
    known = np.ones_like(view.grid, dtype=bool)
    normal, centre = view.far_exit_lane(np.pi/2, known)
    assert normal == pytest.approx([-1., 0.])
    assert centre == pytest.approx(view.half_width-10., abs=.2)
    known[X > 10.] = False
    assert view.far_exit_lane(np.pi/2, known) is None


def test_first_left_crosses_toward_receiving_lane_before_bending():
    far = observed_view(X < 14.)
    near = observed_view(X < 7.)
    assert abs(far.choose(np.pi/2, None, fit_left_arc=True, use_far_kerb=True)) < .08
    assert near.choose(np.pi/2, None, fit_left_arc=True, use_far_kerb=True) > .25


def test_crossroads_left_uses_branch_kerb_with_open_road_ahead():
    # Through road remains open beyond the junction. Its edge cannot locate
    # the receiving lane, but the far kerb in the left branch can.
    view = observed_view((abs(Y) < 3.5) | ((X > 6.) & (X < 13.)))
    bearing = np.pi/2
    assert view.far_exit_lane(bearing, np.ones_like(X, bool)) is None
    angle = view.choose(bearing, None, fit_left_arc=True)
    assert abs(angle) < .08
    assert view.crossing_lane_point[0] == pytest.approx(13.-view.half_width, abs=.25)

    # The camera loses that kerb once the car enters the wide asphalt area.
    view.grid.fill(1)
    view.pose[0] = 7.
    view.seen_position = view.pose[:2].copy()
    assert view.choose(bearing, None, fit_left_arc=True) > .25


def test_crossroads_left_holds_heading_before_side_road_opens():
    view = observed_view(abs(Y) < 2.)
    assert abs(view.choose(np.pi/2, None, fit_left_arc=True)) < .05
    assert view.crossing_lane_point is None


@pytest.mark.parametrize("centreline", [5., 6., 8.])
def test_final_right_turn_clears_inside_kerb_and_receiving_centreline(centreline):
    view = TurnView()
    x, y, heading = -3., 0., 0.
    step = .1
    lengths, sides = np.meshgrid(np.linspace(-2.05, 2.05, 15), np.linspace(-.875, .875, 9))
    for _ in range(240):
        c, s = np.cos(heading), np.sin(heading)
        world_x, world_y = x + c*X - s*Y, y + s*X + c*Y
        exit_road = (world_x > 1.) & (world_x < centreline + 4.) & (world_y <= 0.)
        view.grid[:] = np.where((abs(world_y) < 2.) | exit_road, 1, -1)
        view.yellow[:] = (abs(world_x - centreline) < .14) & (world_y < -3.)
        view.pose = np.array([x, y, heading])
        view.seen_position = view.pose[:2].copy()
        view.seen_at = monotonic()
        view.last_seen.fill(view.seen_at - view.epoch)

        # Measure actual footprint in this synthetic junction after each command.
        body_x, body_y = x + c*lengths - s*sides, y + s*lengths + c*sides
        assert np.all((body_x > 1.) | (body_y > -2.))
        assert np.all(body_x[body_y < -3.] < centreline - .14)
        if y < -9.:
            return
        angle = view.choose(-np.pi/2 - heading, None, right_turn=True, check_exit_corridor=True)
        assert angle is not None
        delta = step*np.tan(angle)/2.5
        x += step*np.cos(heading + delta/2) + 1.25*(np.cos(heading + delta) - c)
        y += step*np.sin(heading + delta/2) + 1.25*(np.sin(heading + delta) - s)
        heading += delta
    pytest.fail("vehicle did not enter the exit lane")


def test_final_exit_uses_right_edge_across_unpainted_gap():
    from unittest.mock import patch
    from astra_driver.vision import LaneGap

    control = CourseController()
    control.turn_index, control.turn_active, control.turn_sign = 8, True, -1
    control.entry_heading, control.heading = 0., -np.pi/2
    control.progress = TURNS[8][0] + 15.
    gap = LaneGap()
    # Vehicle is on the projected centreline. The continuous outer stripe
    # puts the centre of the correct lane well to its right.
    gap.right_stripe = [(d, -3.2, np.nan) for d in np.linspace(8., 3., 25)]
    frame = np.zeros((240, 320, 3), np.uint8)
    with patch.object(control.turn_view, 'update'):
        control.observe_turn(frame, gap=gap)
    assert control.turn_active and control.turn_angle < -.2
    assert control.finish_lane_errors()[0] == pytest.approx(-1.55)


def test_final_turn_can_begin_gently_before_the_kerb_is_alongside():
    approach = abs(Y) < 2.
    exit_road = (X > 2.5) & (X < 10.5) & (Y < 0.)
    view = observed_view(approach | exit_road)
    view.yellow[:] = (abs(X - 6.5) < .14) & (Y < -3.)
    angle = view.choose(-np.pi/2, None, right_turn=True, check_exit_corridor=True)
    assert -.2 < angle < -.05

    closed = observed_view(approach)
    assert abs(closed.choose(-np.pi/2, None, right_turn=True, check_exit_corridor=True)) < .05


def test_first_left_uses_depth_of_transverse_kerb_and_rejects_missing_ranges():
    height, width = 480, 640
    rows = np.arange(height)[:, None]
    tilt = np.deg2rad(5.)
    ray = (rows-height/2)/(width/2)
    z = 1.2 / np.maximum(.001, np.sin(tilt) + ray*np.cos(tilt))
    x = 1.4 + z*(np.cos(tilt)-ray*np.sin(tilt))
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = np.where((x < 14.)[:, :, None], [42, 44, 55], [75, 72, 70])
    depth = np.broadcast_to(np.minimum(z*1000, 65535), (height, width)).astype('uint16')
    view = TurnView()
    view.update(rgb, 0., np.zeros(2), 0.)
    view.observe_t_junction_kerb(rgb, np.zeros_like(depth), np.pi/2)
    assert view.crossing_lane_point is None
    view.observe_t_junction_kerb(rgb, depth, np.pi/2)
    assert view.crossing_lane_point == pytest.approx([14.-view.half_width, 0.], abs=.5)
    first_edge = view.crossing_lane_point.copy()
    # A parallel edge behind the pavement cannot replace the established kerb.
    rgb[:] = np.where((x < 18.)[:, :, None], [42, 44, 55], [75, 72, 70])
    view.observe_t_junction_kerb(rgb, depth, np.pi/2)
    np.testing.assert_allclose(view.crossing_lane_point, first_edge)


def test_first_left_does_not_apply_lock_before_receiving_lane_is_visible():
    view = observed_view(np.ones_like(X, dtype=bool))
    assert abs(view.choose(np.pi/2, None, fit_left_arc=True, use_far_kerb=True)) <= .06


def test_first_left_allows_room_for_outside_front_corner():
    view = observed_view(np.ones_like(X, dtype=bool))
    view.crossing_lane_point = np.array([8., 0.])
    assert view.choose(np.pi/2, None, fit_left_arc=True, use_far_kerb=True) > .2


def test_oblique_right_follows_straight_entry_edge_until_it_bends():
    from astra_driver.vision import LaneGap

    gap = LaneGap()
    x = np.linspace(5.74, 3.01, 48)
    # The right edge points towards the image centre when the car has
    # started drifting right. It can disappear from the detector beyond 5.74 m.
    gap.right_stripe = list(zip(x, .08*x-.52, np.full_like(x, np.nan)))
    assert gap.straight_right_edge(-.08, 1.08) > 0.
    gap.right_stripe = list(zip(x, np.full_like(x, -1.08), np.full_like(x, 2.16)))
    assert gap.straight_right_edge(0., 1.08) == pytest.approx(0.)
    gap.right_stripe = list(zip(x, -.5*x+1., np.full_like(x, np.nan)))
    assert gap.straight_right_edge(0., 1.08) is None
    gap.right_stripe = gap.right_stripe[:3]
    assert gap.straight_right_edge(0., 1.08) is None


def test_island_turn_tracks_dim_exit_median_across_unmarked_pavement():
    view = TurnView()
    view.pose = np.zeros(3)
    rows, cols = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    down = (rows-240.)/320.
    z = 1.2/np.maximum(.001, np.sin(tilt)+down*np.cos(tilt))
    x = 1.4 + z*(np.cos(tilt)-down*np.sin(tilt))
    y = z*(320.-cols)/320.
    depth = np.minimum(65535, z*1000).astype('uint16')
    rgb = np.full((480, 640, 3), 24, np.uint8)
    rgb[(x < 14.) & (abs(y-1.5) < .12)] = (50, 46, 8)
    for _ in range(3):
        view.observe_island_median(rgb, depth, np.pi/2)
    assert view.island_lane_angle(np.pi/2) is None

    # The dim transverse paint beyond the island is visible on the left branch.
    rgb[(abs(x-13.) < .22) & (y > 4.) & (y < 11.)] = (50, 46, 8)
    for _ in range(3):
        view.observe_island_median(rgb, depth, np.pi/2)
    assert abs(view.island_lane_angle(np.pi/2)) < .05
    view.pose[0] = 9.
    view.observe_island_median(rgb, np.zeros_like(depth), np.pi/2)
    assert .3 < view.island_lane_angle(np.pi/2) < .52
    view.pose = np.array([14.65, 10., np.pi/2])
    assert abs(view.island_lane_angle(0.)) < .1


def test_island_exit_uses_near_paint_to_correct_lateral_drift():
    view = TurnView()
    view.pose = np.zeros(3)
    rows, cols = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    down = (rows-240.)/320.
    z = 1.2/np.maximum(.001, np.sin(tilt)+down*np.cos(tilt))
    y = z*(320.-cols)/320.
    rgb = np.full((480, 640, 3), 24, np.uint8)
    # Aligned with the exit but only half a metre to the right of its median.
    rgb[(abs(y-.5) < .10) & (z > 3.) & (z < 9.)] = (50, 46, 8)
    depth = np.minimum(65535, z*1000).astype('uint16')
    view.observe_island_median(rgb, depth, 0.)
    assert view.island_lane_angle(0.) < -.2
    view.pose[1] -= 1.2
    view.observe_island_median(rgb, np.zeros_like(depth), 0.)
    assert abs(view.island_lane_angle(0.)) < .05


def test_right_turn_can_follow_left_bending_approach_before_opening():
    # The near right kerb projects into the straight path at the crossing.
    view = observed_view(abs(Y - .18*X) < 1.45)
    view.last_seen[X < 2.8] = -10.
    angle = view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True)
    assert not view.corner_open
    assert 0. < angle <= .12

    # A blocked approach must still stop rather than forcing a correction.
    view.grid[:] = -1
    assert view.choose(-np.pi/2, None, right_turn=True, wait_for_opening=True) is None
