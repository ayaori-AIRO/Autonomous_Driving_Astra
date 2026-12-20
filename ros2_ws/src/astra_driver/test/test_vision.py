from pathlib import Path

import cv2
import pytest

from astra_driver.vision import measure


@pytest.mark.parametrize(('scene', 'expected'), [
    ('late-crosser', 'red'),
    ('crosswalk-waiter', 'green'),
])
def test_signal_color_in_handout_camera_frames(scene, expected):
    root = Path(__file__).resolve().parents[4]
    frame = cv2.imread(str(root / 'docs' / 'assignment' / 'events' / (scene + '.jpg')))
    assert measure(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))[2] == expected


def test_sunlit_asphalt_and_distant_lane_boundary():
    import numpy as np

    # A vehicle parallel to the road, 6 m right of the double yellow line.
    # The line appears only in the far field. Asphalt brightens toward the hood.
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    for row in range(218, 457):
        down = np.sin(np.deg2rad(5)) + (row - 240)/320 * np.cos(np.deg2rad(5))
        depth = 1.2 / down
        col = int(320 - 6 * 320/depth)
        image[row, 100:550] = 140 + (row-218)//8
        if 0 <= col < 639:
            image[row, col:col+2] = [255, 220, 0]
    lane, bar, *_ = measure(image)
    assert bar is None
    assert lane == pytest.approx(6 - 1.65, abs=.25)


def test_lane_target_uses_both_edges_and_rejects_a_fork():
    import numpy as np
    from astra_driver.vision import lane_steering

    forward = np.linspace(3.2, 8., 20)
    for centre in (-.6, 0., .6):
        edges = [(x, centre + 1.65, centre - 1.65) for x in forward]
        angle = lane_steering(edges)
        assert angle == pytest.approx(np.arctan2(5*centre, 25+centre**2), abs=.081)
    assert lane_steering([(x, x*.35, -1.65) for x in forward]) is None
    assert lane_steering([]) is None


@pytest.mark.parametrize('centre', [-.2, .2])
def test_divided_road_pairs_paint_and_steers_back_from_small_offset(centre):
    import numpy as np
    from astra_driver.overlay import LaneOverlay

    row, column = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    down = np.sin(tilt) + (row-240)/320 * np.cos(tilt)
    lateral = (320-column)/320 * 1.2/np.maximum(.01, down)
    offset = np.abs(lateral-centre)
    frame = np.full((480, 640, 3), (177, 174, 171), np.uint8)
    frame[offset < 1.5] = (80, 83, 90)
    frame[np.abs(offset-1.54) < .08] = (225, 230, 226)  # bright kerb
    paint = np.abs(offset-1.1) < .045
    frame[paint] = 255
    overlay = LaneOverlay()
    lane, _, _, _, _, steer, width = measure(frame, overlay=overlay)
    assert lane == pytest.approx(centre, abs=.025)
    assert width == pytest.approx(2.2, abs=.04)
    assert all(abs(y-centre) < .04 for _, y in overlay.candidates)
    assert np.sign(centre)*steer > .015

    # Losing one stripe must not promote the parallel kerb to a lane marking.
    frame[paint & (lateral > centre)] = (80, 83, 90)
    lane, _, _, _, _, steer, width = measure(frame)
    assert (lane, steer, width) == (None, None, None)


@pytest.mark.parametrize('white_visible', [True, False])
def test_double_yellow_uses_inner_stripe(white_visible):
    import numpy as np

    row, column = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    down = np.sin(tilt) + (row-240)/320*np.cos(tilt)
    lateral = (320-column)/320*1.2/np.maximum(.01, down)
    frame = np.full((480, 640, 3), (80, 83, 90), np.uint8)
    # Make the outer marking wider so a median across both would favour it.
    frame[(abs(lateral-1.9) < .08) | (abs(lateral-1.5) < .05)] = (255, 220, 0)
    if white_visible:
        frame[abs(lateral+1.5) < .05] = 255
    lane, _, _, _, _, _, width = measure(frame)
    assert lane == pytest.approx(0. if white_visible else -.15, abs=.025)
    if white_visible:
        assert width == pytest.approx(3., abs=.04)


@pytest.mark.parametrize('left_colour', [(255, 255, 255), (255, 210, 0)])
@pytest.mark.parametrize('shift', [-.5, .5])
def test_gap_connects_to_offset_lane_and_releases_on_reacquisition(left_colour, shift):
    import numpy as np
    from astra_driver.controller import CourseController
    from astra_driver.overlay import LaneOverlay
    from astra_driver.vision import LaneGap

    row, col = np.indices((480, 640))
    tilt = np.deg2rad(5)
    ray = (row-240)/320
    depth = 1.2/np.maximum(.01, np.sin(tilt)+ray*np.cos(tilt))
    x = 1.4 + depth*(np.cos(tilt)-ray*np.sin(tilt))
    y = (320-col)/320*depth
    centre = shift*np.clip((x-3.)/4., 0., 1.)
    left = abs(y-centre-1.55) < .065
    right = abs(y-centre+1.55) < .065
    image = np.full((480, 640, 3), (178, 175, 172), np.uint8)
    image[abs(y-centre) < 2.] = (80, 83, 90)
    image[right] = 255
    image[left & ((x < 4.) | (x >= 7.))] = left_colour

    c = CourseController()
    c.heading, c.progress = 0., 115.
    def observe(frame, overlay=None):
        gap = LaneGap()
        c.lane, _, _, _, _, c.visual_angle, width = measure(frame, gap=gap)
        c.observe_turn(frame, width, overlay, gap)
        return c.drive(overlay)

    overlay = LaneOverlay()
    speed, steer = observe(image, overlay)
    assert c.gap_active and speed == 3.0
    path = overlay.entry_path
    assert path is not None and path[-1, 0] > 7.5
    assert abs(path[-1, 1]-shift) < .4
    assert abs(steer) <= .36
    assert observe(image) == pytest.approx((speed, steer))

    blocked = image.copy()
    blocked[(x > 4.5) & (x < 5.5) & (abs(y-centre) < 1.2)] = (178, 175, 172)
    assert observe(blocked) == (0., 0.)
    assert c.gap_active

    image[left] = left_colour
    assert observe(image)[0] > 0
    assert not c.gap_active


def test_gap_requires_the_same_right_boundary_on_approach_and_exit():
    import numpy as np
    from astra_driver.vision import LaneGap

    gap = LaneGap()
    for x in np.arange(11., 3., -.25):
        # A new pair across a lateral jump belongs to another road.
        gap.rows.append((x, 2.8 if x >= 7. else np.nan, -.4 if x >= 7. else -1.55))
    assert gap.target() is None


@pytest.mark.parametrize('pitch', [-.08, 0., .08])
def test_stop_bar_has_bounded_thickness_and_asphalt_on_both_sides(pitch):
    import numpy as np

    row, col = np.indices((480, 640))
    tilt = np.deg2rad(5) + pitch
    ray = (row-240)/320
    depth = 1.2 / np.maximum(.001, np.sin(tilt) + ray*np.cos(tilt))
    forward = 1.4 + depth*(np.cos(tilt)-ray*np.sin(tilt))
    lateral = (320-col)/320*depth
    road = np.full((480, 640, 3), (80, 83, 90), np.uint8)
    band = (forward >= 6.) & (forward < 6.4) & (abs(lateral) < 1.6)
    road[band] = 255
    assert measure(road, pitch)[1] == pytest.approx(6., abs=.18)

    # A bright sidewalk can span a lane's width but extends along the road.
    bright = road.copy()
    bright[(forward > 2.) & (forward < 10.) & (abs(lateral) < 1.6)] = 230
    assert measure(bright, pitch)[1] is None

    # Even a thin bright strip at the lip of a sidewalk lacks road beyond it.
    road[(forward >= 6.4) & (abs(lateral) < 1.8)] = (170, 168, 161)
    assert measure(road, pitch)[1] is None


@pytest.mark.parametrize('pitch', [.08, .15])
def test_downhill_keeps_inner_painted_pair_while_approaching_right_kerb(pitch):
    import numpy as np

    row, col = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    ray = (row-240)/320
    y = (320-col)/320 * 1.2/np.maximum(.01, np.sin(tilt)+ray*np.cos(tilt))
    frame = np.full((480, 640, 3), (88, 90, 100), np.uint8)
    frame[(abs(y-1.9) < .05) | (abs(y-2.15) < .05)] = (255, 220, 0)
    frame[abs(y+.3) < .05] = 255
    frame[(y < -.6) & (y > -1.6)] = (230, 227, 219)  # sidewalk
    frame[abs(y+2.1) < .06] = 255  # parking marking

    from astra_driver.vision import LaneGap

    gap = LaneGap()
    lane, _, _, _, _, angle, width = measure(frame, pitch, gap=gap)
    assert gap.local_road_plane
    assert lane == pytest.approx(.8, abs=.05)
    assert width == pytest.approx(2.2, abs=.06)
    assert angle > .06

    # Loss of the right stripe must not yield a pair across the sidewalk.
    frame[abs(y+.3) < .05] = (88, 90, 100)
    assert measure(frame, pitch)[5:] == (None, None)


def test_two_continuous_close_borders_keep_straight_lane_centred():
    import numpy as np

    row, col = np.indices((480, 640))
    tilt = np.deg2rad(5.)
    down = np.sin(tilt) + (row-240)/320 * np.cos(tilt)
    lateral = (320-col)/320 * 1.2/np.maximum(.01, down)
    frame = np.full((480, 640, 3), (88, 90, 100), np.uint8)
    frame[abs(lateral-1.) < .05] = (255, 220, 0)
    frame[abs(lateral+1.) < .05] = 255
    lane, _, _, _, _, angle, width = measure(frame)
    assert abs(lane) < .02 and abs(angle) < .02
    assert width == pytest.approx(2., abs=.04)
    # A white line across sidewalk does not corroborate a narrow lane.
    frame[(lateral > -.8) & (lateral < -.2)] = (220, 205, 190)
    assert measure(frame)[5] is None


def test_missing_yellow_follows_continuous_right_paint_past_a_side_road():
    import numpy as np
    from astra_driver.controller import CourseController
    from astra_driver.vision import LaneGap

    row, col = np.indices((480, 640))
    tilt = np.deg2rad(5)
    ray = (row-240)/320
    depth = 1.2/np.maximum(.01, np.sin(tilt)+ray*np.cos(tilt))
    forward = 1.4 + depth*(np.cos(tilt)-ray*np.sin(tilt))
    lateral = (320-col)/320*depth
    right = -1.1 + .06*(forward-4.)
    frame = np.full((480, 640, 3), (80, 83, 90), np.uint8)
    frame[abs(lateral-right) < .06] = 255
    yellow = abs(lateral-right-2.2) < .06
    frame[yellow] = (255, 210, 0)
    c = CourseController()
    c.heading, c.progress = 0., 120.
    def observe():
        g = LaneGap()
        c.lane, _, _, _, _, c.visual_angle, width = measure(frame, gap=g)
        c.observe_turn(frame, width, gap=g)
        return c.drive()

    observe()
    frame[yellow] = (80, 83, 90)
    frame[(forward > 4.) & (forward < 6.) & (abs(lateral-2.9) < .07)] = 255
    speed, steer = observe()
    assert c.gap_active and speed > 0 and abs(steer) < .05


def test_opposite_edge_guides_only_after_its_offset_has_been_measured():
    import numpy as np
    from astra_driver.vision import LaneGap

    gap = LaneGap()
    for x in np.arange(8., 4., -.2):
        gap.opposite_stripe.append((x, 3.2 + .03*x, np.nan))
    assert gap.opposite_lane(None) == (None, None)
    _, centres = gap.opposite_lane(3.2)
    assert np.allclose(centres[:, 1], .03*centres[:, 0])
    gap.opposite_stripe[5] = (7., 4.4, np.nan)
    assert gap.opposite_lane(3.2) == (None, None)


def test_stop_bar_on_road_sloping_with_vehicle():
    import numpy as np

    row, col = np.indices((240, 320))
    tilt = np.deg2rad(5.)
    ray = (row-120)/160
    depth = 1.2 / np.maximum(.001, np.sin(tilt) + ray*np.cos(tilt))
    forward = 1.4 + depth*(np.cos(tilt)-ray*np.sin(tilt))
    road = np.full((240, 320, 3), (80, 83, 90), np.uint8)
    lateral = (160-col)*depth/160
    road[(forward >= 7.) & (forward < 7.4) & (abs(lateral) < 1.4)] = 255
    assert measure(road, pitch=.15)[1] == pytest.approx(7., abs=.2)


def test_low_contrast_yellow_and_white_paint_remain_visible_in_glare():
    import numpy as np

    rgb = np.full((240, 320, 3), (105, 107, 112), np.uint8)
    rgb[130:, 115:119] = (182, 180, 155)  # desaturated yellow
    rgb[130:, 215:219] = (153, 155, 160)  # shaded right stripe
    rgb[130:, 70:100] = (222, 223, 224)  # neutral reflection
    _, _, _, yellow, white, *_ = measure(rgb, school=True)
    assert yellow[170, 117] and white[170, 217]
    assert not yellow[170, 84] and not white[170, 170]


def test_clipped_overhead_green_is_not_replaced_by_distant_yellow():
    import numpy as np
    from astra_driver.vision import signal_color

    hsv = np.zeros((480, 640, 3), np.uint8)
    hsv[203:207, 319:322] = (30, 210, 255)
    assert signal_color(hsv, sunlit=True) == 'yellow'
    assert signal_color(hsv, sunlit=True, near_signal=True) is None
    cv2.circle(hsv, (315, 0), 10, (76, 182, 255), -1)
    assert signal_color(hsv, sunlit=True, near_signal=True) == 'green'


def test_white_stripes_keep_blank_rows_and_both_image_edges():
    import numpy as np
    from astra_driver.vision import _white_stripes

    white = np.zeros((5, 12), dtype=np.uint8)
    white[0, :2] = white[0, -2:] = white[4, 5:7] = 255
    rows = np.array([0, 2, 4])
    scale = np.full(3, .1)
    road = np.ones_like(white, dtype=bool)
    first, empty, last = _white_stripes(white, rows, scale, road)
    assert first[1].tolist() == [0, 10] and first[2].tolist() == [2, 12]
    assert not first[4].size  # pavement cannot be verified outside the image
    assert empty[0] == 2 and empty[1].size == 0
    assert last[4].tolist() == [0.]
