from unittest.mock import patch

import numpy as np

from astra_driver.controller import CourseController
from astra_driver.fusion import LaneFusion, glare_region
from astra_driver.vision import LaneGap


def test_glare_requires_sustained_road_reflection():
    image = np.zeros((480, 640, 3), np.uint8)
    image[:235] = 255
    image[250:, 300:310] = 255
    image[360:374, 150:500] = 255
    image[250:, 500:] = 255
    assert glare_region(image) is None
    image[245:310, 300:340] = 255
    f = LaneFusion()
    f.detect(image, 1.)
    f.detect(image, 1.05)
    assert not f.glare
    f.detect(image, 1.1)
    assert f.glare
    image[:] = 0
    f.detect(image, 1.25)
    assert f.glare
    f.detect(image, 1.45)
    f.detect(image, 1.5)
    assert not f.glare


def stripe(y):
    gap = LaneGap()
    gap.yellow_stripe = [(x, 1.65+y) for x in np.arange(3., 8., .1)]
    return gap


def test_rear_requires_glare_weak_front_and_consistency():
    c = CourseController(scenario=True)
    c.heading = 0.
    c.progress = 200.
    f = c.fusion
    f.last_frame = 1.
    with patch('astra_driver.fusion.rear_markings', return_value=(stripe(.3), None)) as rear:
        c.observe_glare_lane(stripe(.1), object())
        f.glare = True
        c.visual_angle = .01
        c.observe_glare_lane(stripe(.1), object())
        rear.assert_not_called()
        assert f.angle is None
        c.visual_angle = None
        c.observe_glare_lane(stripe(.1), object())
        assert 'REAR' in f.mode and .1 < f.target < .3
        rear.return_value = stripe(-1.), None
        c.observe_glare_lane(stripe(.1), object())
        assert 'REAR' not in f.mode
        c.turn_active = True
        c.observe_glare_lane(stripe(.1), object())
        assert f.angle is None and not f.history


def test_memory_moves_with_vehicle_and_expires():
    c = CourseController(scenario=True)
    c.progress = 200.
    c.heading = np.pi/2
    f = c.fusion
    f.glare = True
    f.last_frame = 10.
    c.observe_glare_lane(stripe(.3), None)
    c.local_position[:] = [-.1, 1.]
    f.last_frame += .2
    c.observe_glare_lane(LaneGap(), None)
    assert f.mode == 'MEMORY' and np.isclose(f.target, .2)
    f.last_frame += .7
    c.observe_glare_lane(LaneGap(), None)
    assert not f.history and f.angle is None
    assert f.panel(846, None).shape == (846, 320, 3)


def test_turn_exit_needs_four_aligned_frames_in_glare(monkeypatch):
    c = CourseController(scenario=True)
    c.progress = 330.
    c.turn_active, c.turn_sign = True, -1
    c.entry_heading, c.heading = 0., -np.pi/2
    image = np.zeros((240, 320, 3), np.uint8)
    monkeypatch.setattr(c.turn_view, 'exit_centre', lambda bearing: (np.array([0., 1.]), .1))
    for _ in range(5):
        c.observe_turn(image)
    assert c.turn_active
    c.fusion.glare = True
    for _ in range(3):
        c.observe_turn(image)
    assert c.turn_active
    c.observe_turn(image)
    assert not c.turn_active and c.turn_index == 1


def test_exit_fragments_follow_motion_reject_jumps_and_expire():
    from astra_driver.turn import X, Y

    c = CourseController(scenario=True)
    c.progress = 315.
    c.entry_heading = np.pi/2
    view = c.turn_view
    pieces = ((X > 3.) & (X < 4.)) | ((X > 5.) & (X < 6.))
    view.yellow[:] = pieces & (abs(Y - 1.6) < .05)
    offset, fresh = c.track_exit(0.)
    assert fresh and np.isclose(offset, 1.6 - view.half_width)
    c.local_position[1] += .2
    c.progress += 1.
    view.yellow[:] = pieces & (abs(Y - 2.88) < .05)
    predicted, fresh = c.track_exit(0.)
    assert not fresh and np.isclose(predicted, offset - .2)
    view.yellow.fill(0)
    c.progress += 2.1
    assert c.track_exit(0.) == (None, False)


def test_glare_exit_limits_steering_and_requires_fresh_paint(monkeypatch):
    c = CourseController(scenario=True)
    c.progress = 316.
    c.turn_active, c.turn_sign = True, -1
    c.entry_heading, c.heading = 0., -np.pi/2
    c.fusion.glare = True
    c.turn_view.last_angle = -.25
    image = np.zeros((240, 320, 3), np.uint8)
    samples = iter([.1, None, None, None, .1, .1, .1, .1])
    monkeypatch.setattr(c.turn_view, 'exit_fragment_offset', lambda bearing: next(samples))
    c.observe_turn(image)
    assert np.isclose(c.turn_angle, -.195)
    for _ in range(6):
        c.observe_turn(image)
    assert c.turn_active and c.exit_frames == 3
    c.observe_turn(image)
    assert not c.turn_active and c.turn_index == 1


def straight_course():
    c = CourseController(scenario=True)
    c.heading = 0.
    c.turn_index = 8
    c.progress = 2500.
    c.visual_angle = 0.
    for _ in range(8):
        c.observe_glare_lane(stripe(0.), None)
    assert c.fusion.angle is None
    c.visual_angle = None
    c.fusion.glare = True
    return c


def test_straight_prediction_slows_and_stops_without_observations():
    c = straight_course()
    c.local_position[1] = .1
    for distance in range(1, 24):
        c.local_position[0] = distance
        c.progress += 1.
        c.observe_glare_lane(LaneGap(), None)
        assert c.fusion.mode == 'KF PREDICT'
        speed, angle = c.drive()
        assert angle < 0
        assert speed == (3. if distance <= 7 else 1.6 if distance <= 22 else 0.)


def test_straight_rejects_outlier_and_recovers_from_partial_right_edge():
    c = straight_course()
    c.observe_glare_lane(stripe(.98), None)
    assert c.fusion.mode == 'KF PREDICT'
    assert abs(c.fusion.angle) < .001
    gap = LaneGap()
    gap.right_stripe = [(x, -1.65, np.nan) for x in np.arange(3., 5., .1)]
    gap.right_stripe.append((5., -.02, np.nan))
    c.observe_glare_lane(gap, None)
    assert c.fusion.mode == 'KF FRONT'
    assert abs(c.fusion.angle) < .001


def test_straight_hands_back_after_consistent_frames_and_resets_on_turn():
    c = straight_course()
    c.observe_glare_lane(LaneGap(), None)
    c.fusion.glare = False
    c.visual_angle = 0.
    for _ in range(11):
        c.progress += 1.
        c.observe_glare_lane(stripe(0.), None)
    assert c.fusion.angle is None
    c.turn_active = True
    c.observe_glare_lane(LaneGap(), None)
    assert c.straight_tracker is None
