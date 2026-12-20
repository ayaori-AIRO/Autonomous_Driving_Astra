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
