import numpy as np
import pytest

from astra_driver.missions import MissionControl, Obstacle


def frame(distance=None, lateral=0., width=.55, height=1.6, school=False, vehicle=False):
    rows, cols = np.indices((480, 640))
    y = (rows-240)/320.
    x = (cols-320)/320.
    tilt = np.deg2rad(5)
    down = np.sin(tilt) + y*np.cos(tilt)
    z = 1.2/np.maximum(down, .001)
    z[z > 65.] = 0
    rgb = np.full((480, 640, 3), (110, 42, 38) if school else (78, 82, 90), np.uint8)
    if distance is not None:
        face = ((abs(x*distance-lateral) <= width/2)
                & (down*distance >= 1.2-height) & (down*distance <= 1.2))
        rgb[face] = (180, 65, 43) if vehicle else (85, 84, 86)
        z[face] = distance
    return rgb, (z*1000).astype('<u2')


@pytest.mark.parametrize('side,reason', [(0., 'yield'), (3.0, 'clear')])
def test_pedestrian_on_road_or_waiting_on_sidewalk(side, reason):
    mission = MissionControl()
    mission.observe(*frame(8., side), 100., 0., 0., 1.)
    assert mission.reason == reason
    if reason == 'yield':
        assert mission.speed_limit == 0.


def test_parked_or_in_lane_vehicle_and_restarting_leader():
    mission = MissionControl()
    mission.observe(*frame(14., 3., 1.8, 1.4, vehicle=True), 40., 0., 0., 1.)
    assert mission.reason == 'roadside obstacle'
    mission.observe(*frame(4., 0., 1.8, 1.4, vehicle=True), 50., 0., 0., 2.)
    assert mission.speed_limit == 0.
    mission.observe(*frame(12., 0., 1.8, 1.4, vehicle=True), 50., 0., 0., 3.)
    assert 0. < mission.speed_limit < 8.


def test_cone_stops_within_removal_radius_and_releases_after_clear_frames():
    mission = MissionControl()
    mission.observe(*frame(4., .55, .45, .65, vehicle=True), 150., 0., 0., 1.)
    assert mission.reason == 'vehicle/cone' and mission.speed_limit == 0.
    mission.observe(*frame(), 150., 0., 0., 1.1)
    assert mission.speed_limit == 0.
    mission.observe(*frame(), 150., 0., 0., 2.)
    assert np.isinf(mission.speed_limit)


def test_crossing_motion_predicts_entry_before_person_reaches_vehicle():
    mission = MissionControl()
    mission.limit([Obstacle(10., 2.8, .5, False)], 10., 0., 0., 1.)
    mission.limit([Obstacle(10., 2.4, .5, False)], 10., 0., 0., 1.3)
    assert mission.reason == 'yield' and mission.speed_limit == 0.


@pytest.mark.parametrize('paint', [(110, 42, 38), (53, 18, 16), (228, 127, 120), (255, 175, 170)])
def test_school_surface_slows_before_entry_and_clears_after_last_seen_pavement(paint):
    mission = MissionControl()
    rgb, depth = frame(school=True)
    rgb[:] = paint
    mission.observe(rgb, depth, 200., 0., 0., 1.)
    assert mission.reason == 'school' and mission.speed_limit <= 2.78
    mission.observe(*frame(), 201., 0., 0., 2.)
    assert mission.reason == 'school'
    mission.observe(*frame(), 222., 0., 0., 3.)
    assert np.isinf(mission.speed_limit)


@pytest.mark.parametrize('light', ['yellow', 'red'])
def test_scenario_right_turn_waits_before_the_stop_bar(light):
    from astra_driver import course
    from astra_driver.controller import CourseController

    driver = CourseController(scenario=True)
    station = course.SIGNAL_METRES[4]
    driver.turn_index = course.RIGHT_TURN_AT_SIGNAL[station]
    driver.progress = station - 3.1
    driver.light, driver.line = light, 3.1
    assert driver.signal_speed(2.8) == 0.
    driver.light = 'green'
    assert driver.signal_speed(2.8) == 2.8


def test_shoulder_vehicle_outside_observed_paint_slows_without_blocking_a_turn():
    mission = MissionControl()
    shoulder = Obstacle(6., .7, 2.5, True, outside_lane=True)
    mission.limit([shoulder], 200., .18, .5, 1.)
    assert mission.speed_limit == 3. and mission.reason == 'roadside obstacle'
    # The same geometry with part of the vehicle inside the stripe blocks us.
    shoulder.outside_lane = False
    mission.limit([shoulder], 200., .18, .5, 1.1)
    assert mission.speed_limit == 0.


def test_low_sun_road_correction_preserves_lamp_pixels():
    from astra_driver.vision import recover_shaded_paint

    rgb = np.full((480, 640, 3), (21, 22, 26), dtype=np.uint8)
    rgb[100, 300] = (218, 12, 8)
    rgb[350, 260] = (85, 90, 100)
    restored = recover_shaded_paint(rgb)
    assert np.array_equal(restored[:216], rgb[:216])
    assert restored[350, 260].min() >= 195


@pytest.mark.parametrize('index,color,hue', [(0, 'red', 0), (1, 'yellow', 30), (2, 'green', 90)])
def test_sunlit_lamp_needs_the_neighbouring_unlit_lenses(index, color, hue):
    import cv2
    from astra_driver.vision import signal_color

    hsv = np.full((240, 320, 3), (0, 0, 175), np.uint8)
    centres = [(140, 65), (152, 65), (164, 65)]
    cv2.circle(hsv, centres[index], 4, (hue, 105, 255), -1)
    assert signal_color(hsv, sunlit=True) is None
    for i, centre in enumerate(centres):
        if i != index:
            cv2.circle(hsv, centre, 4, (0, 0, 81), -1)
    assert signal_color(hsv, sunlit=True) == color


def test_upright_red_vehicle_is_not_school_pavement():
    mission = MissionControl()
    rgb, depth = frame(4., 0., 1.8, 1.4, vehicle=True)
    rgb[rgb[:, :, 0] == 180] = (228, 127, 120)
    mission.observe(rgb, depth, 40., 0., 0., 1.)
    assert mission.school_until == -np.inf
    assert mission.reason == 'vehicle/cone' and mission.speed_limit == 0.


@pytest.mark.parametrize('paint', [(53, 18, 16), (93, 58, 56), (173, 112, 110),
                                   (179, 117, 115), (180, 118, 116), (255, 207, 203)])
def test_red_pavement_under_changing_illumination(paint):
    mission = MissionControl()
    rgb, depth = frame()
    rgb[:] = paint
    mission.observe(rgb, depth, 100., 0., 0., 1.)
    assert mission.reason == 'school'
    rgb[:] = 255
    end = mission.school_until
    mission.observe(rgb, depth, end - .1, 0., 0., 2.)
    assert mission.reason == 'school'
    mission.observe(rgb, depth, end + .1, 0., 0., 3.)
    assert mission.reason == 'clear'


@pytest.mark.parametrize('paint', [(255, 245, 244), (255, 208, 48), (24, 16, 13),
                                   (245, 163, 105), (106, 105, 103)])
def test_non_red_ground_does_not_trigger_school_zone(paint):
    mission = MissionControl()
    rgb, depth = frame()
    rgb[:] = paint
    mission.observe(rgb, depth, 100., 0., 0., 1.)
    assert mission.reason == 'clear'


def test_small_red_patch_in_glare_is_not_a_school_zone():
    mission = MissionControl()
    rgb, depth = frame()
    rgb[:] = 255
    rgb[:, 314:326] = (243, 140, 135)
    mission.observe(rgb, depth, 100., 0., 0., 1.)
    assert mission.reason == 'clear'
