"""Exercise the complete route, including the shared outbound/return junction."""
from math import cos, radians, sin, tan

import numpy as np
import pytest

from astra_driver.course import PATH, SAMPLES, SIGNALS, project
from astra_driver.controller import CourseController


@pytest.mark.parametrize("wheel_scale", [1., 0.997, 1.003])
def test_course_with_braking_and_wheel_error(wheel_scale):
    state = CourseController()
    state.heading = radians(208)
    actual = PATH[0].copy()
    actual_progress = 0.
    stopped_on_red = False
    for tick in range(30_000):  # 1500 s at 20 Hz
        state.progress = SAMPLES[project(state.position, state.progress)]
        actual_progress = SAMPLES[project(actual, actual_progress)]
        gap = SIGNALS[state.signal] - actual_progress if state.signal < len(SIGNALS) else np.inf
        state.light = ('red' if tick % 600 < 180 else 'green') if -1 < gap < 24 else None
        state.line = gap if 2.5 < gap < 20 else None
        speed, steering = state.drive()
        stopped_on_red |= state.light == 'red' and speed == 0 and state.speed < .15
        state.speed += np.clip(speed - state.speed, -.33, .15)
        state.heading += state.speed * tan(steering) * .05 / 2.5
        step = state.speed * .05 * np.array([cos(state.heading), sin(state.heading)])
        actual += step
        state.position += step * wheel_scale
        if state.done and state.speed < .15:
            break
    assert stopped_on_red
    assert state.done
    assert state.signal == len(SIGNALS)
    assert np.linalg.norm(actual - PATH[-1]) < 5


def test_green_entry_ignores_cross_traffic_light_and_rearms_at_next_signal():
    state = CourseController()
    state.progress = SIGNALS[0] - 3.8
    state.line = 3.8
    state.light = 'green'
    assert state.signal_speed(6., 0., 0.) == 6.
    state.light = 'red'
    state.line = None
    assert state.signal_speed(6., 0., 0.) == 6.
    state.progress = SIGNALS[0] + 4
    state.signal_speed(6., 0., 0.)
    state.progress = SIGNALS[1] - 3
    assert state.signal_speed(6., 0., 0.) == 0.
