"""Project the front camera's lane observations and published steering onto RGB."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .course import TURNS


@dataclass
class LaneOverlay:
    candidates: list = field(default_factory=list)
    lane_centres: list = field(default_factory=list)
    divided_centres: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    entry_path: np.ndarray | None = None
    local_turn_plane: bool = False

    def draw(self, rgb, pitch, course, speed, steer):
        raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = raw.shape[:2]
        tilt = (0. if self.local_turn_plane else pitch) + np.deg2rad(5)
        c, s = np.cos(tilt), np.sin(tilt)

        def project(points):
            if not len(points):
                return np.empty((0, 2), np.int32), np.empty(0)
            x, y = np.asarray(points).T
            depth = np.maximum(.01, (x-1.4)*c + 1.2*s)
            u = w/2 - w/2*y/depth
            v = h/2 + w/2*(1.2*c - (x-1.4)*s)/depth
            visible = (x > 1.4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            return np.column_stack((u[visible], v[visible])).astype(np.int32), x[visible]

        green = (0, 255, 0)
        cyan = (255, 255, 0)
        if speed > 0:
            # Vehicle centre predicted with the command held constant.
            travel = np.arange(.5, 10., .2)
            yaw = travel * np.tan(steer) / 2.5
            x = travel*np.sinc(yaw/np.pi) + 1.25*(np.cos(yaw)-1)
            y = .5*travel*yaw*np.sinc(yaw/(2*np.pi))**2 + 1.25*np.sin(yaw)
            path = self.entry_path if self.entry_path is not None else np.column_stack((x, y))
            line, _ = project(path)
            if len(line) >= 2:
                cv2.polylines(raw, [line], False, green, 4, cv2.LINE_AA)

        for points, colour, radius in ((self.candidates, cyan, 3), (self.selected, green, 2)):
            pixels, distances = project(points)
            for pt in pixels:
                cv2.circle(raw, tuple(pt), radius, colour, -1)
            # Label representative forwards distances rather than every image row.
            prev_y = None
            for i in np.argsort(distances):
                u, v = pixels[i]
                if prev_y is None or abs(v-prev_y) >= 38:
                    offset = 7 if colour == green else -60
                    cv2.putText(raw, f'{distances[i]:.1f} m', (max(0,u+offset), v),
                                0, .43, colour, 1, cv2.LINE_AA)
                    prev_y = v

        if course.turn_index < len(TURNS):
            at, direction = TURNS[course.turn_index]
            turn = (f'Turning {direction}' if course.turn_active else
                    f'{direction.upper()} in {max(0., at-course.progress):.1f} m')
        elif course.done:
            turn = 'Finished'
        elif course.finish_room is None:
            turn = 'Looking for finish stop line'
        else:
            turn = f'Finish in {max(0., course.finish_room):.1f} m'
        cv2.putText(raw, f'{course.progress:.1f} m | {turn}', (10, 26), 0, .68, (0, 210, 255), 2)
        cv2.putText(raw, f'{course.light or "--"} | {course.speed:.1f} m/s | cmd {speed:.1f} m/s',
                    (10, 51), 0, .55, (0, 210, 255), 1)
        cv2.putText(raw, f'Time {course.elapsed_text}', (10, 76), 0, .62,
                    (0, 210, 255), 2, cv2.LINE_AA)
        return raw
