"""Live, fixed-scale visualization of the aligned front camera pair."""
import cv2
import numpy as np

from .dashboard import header


# Index the sensor's millimetre readings directly. A fixed scale lets the
# same colour mean the same distance even as the scene changes.
_MAX_MM = 25000
_mm = np.arange(65536, dtype=np.int32)
_indices = (255 - np.minimum(_mm, _MAX_MM) * 255 // _MAX_MM).astype(np.uint8)
_COLOURS = cv2.applyColorMap(_indices.reshape(256, 256), cv2.COLORMAP_TURBO).reshape(-1, 3)
_COLOURS[0] = 0  # missing return


def live_view(rgb, enhanced_lanes, legacy_lanes, depth_mm):
    # Two rows keep all camera panels readable at their native aspect ratio.
    height, width = rgb.shape[:2]
    w = min(width, 480)
    h = round(height * w / width)
    row_height = h + 30
    canvas = np.empty((2*row_height + 66, 2*w, 3), np.uint8)
    # A single native fill avoids broadcasting a Python colour over 800k pixels.
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1]-1, canvas.shape[0]-1), (40, 28, 18), -1)

    def label(text, x, y, size=.55):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (242, 242, 242), 1, cv2.LINE_AA)

    def panel(image, row, column, interpolation):
        top = row*row_height + 30
        target = canvas[top:top+h, column*w:(column+1)*w]
        cv2.resize(image, (w, h), dst=target, interpolation=interpolation)

    panel(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0, 0, cv2.INTER_AREA)
    panel(enhanced_lanes, 0, 1, cv2.INTER_AREA)
    panel(legacy_lanes, 1, 0, cv2.INTER_AREA)
    canvas[:30, :w] = header(w, '전방 카메라', 'FRONT RGB')
    canvas[:30, w:] = header(w, '차선 검출 · 밝기 보정', 'ENHANCED', True)
    canvas[row_height:row_height+30, :w] = header(w, '차선 검출 · 기존', 'LEGACY')
    canvas[row_height:row_height+30, w:] = header(w, '전방 깊이', 'DEPTH')
    for x, name, colour in ((14, 'Yellow', (0, 255, 255)), (118, 'White', (255, 255, 255)),
                            (216, 'Path', (0, 255, 0)), (310, 'Glare', (50, 180, 255))):
        cv2.line(canvas, (x, 2*row_height+31), (x+18, 2*row_height+31), colour, 3)
        label(name, x+24, 2*row_height+36, .45)
    if depth_mm is None:
        label('Waiting for depth', w+10, row_height+30+h//2)
    else:
        # Nearest-neighbour sampling commutes with the colour lookup.
        small = cv2.resize(depth_mm, (w, h), interpolation=cv2.INTER_NEAREST)
        canvas[row_height+30:2*row_height, w:2*w] = _COLOURS[small]
    left, right = w+18, 2*w-30
    ramp = np.linspace(1, _MAX_MM, right-left+1).astype(np.uint16)
    canvas[2*row_height+10:2*row_height+21, left:right+1] = _COLOURS[ramp]
    for metres in range(0, 26, 5):
        x = left + round((right-left) * metres / 25)
        label(f'{metres} m' + ('+' if metres == 25 else ''), x-12, 2*row_height+40, .43)
    label('Warm = near   |   Black = no return', left, 2*row_height+59, .43)
    return canvas
