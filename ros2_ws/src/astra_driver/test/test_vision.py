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
