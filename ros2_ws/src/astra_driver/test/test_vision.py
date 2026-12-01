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
