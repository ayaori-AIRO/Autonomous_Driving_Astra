"""Blue right-lane path digitized from docs/assignment/course-map.png.

Pixel coordinates retain the source landmarks for comparison with the handout.
The grid spans 256.5 pixels per 200 metres. World axes are east and north.
"""
import numpy as np

PIXELS = [
    (992.5, 101.8), (938, 131), (918, 142), (911, 143), (645, 281), (639, 284),
    (636, 284), (634, 281), (542, 101), (539, 98), (536, 97), (457, 138),
    (448, 144), (425, 161), (398, 188), (394, 197), (386, 242), (385, 253),
    (386, 278), (389, 297), (394, 310), (431, 385), (433, 391), (431, 395),
    (414, 405), (198, 518), (184, 526), (171, 538), (162, 552), (157, 567),
    (155, 580), (156, 595), (160, 608), (367, 1026), (375, 1038), (388, 1051),
    (411, 1068), (432, 1079), (451, 1084), (478, 1087), (501, 1087),
    (522, 1084), (549, 1074), (731, 981), (736, 981), (739, 984), (795, 1089),
    (798, 1093), (802, 1093), (921, 1031), (926, 1027), (927, 1023),
    (933, 883), (934, 879), (937, 876), (1212, 725), (1215, 722),
    (1215, 719), (925, 153), (923, 148), (924, 144), (928, 140), (976, 115)
]
METRES_PER_PIXEL = np.array([1., -1.]) / 1.2825
POINTS = (np.array(PIXELS) - PIXELS[0]) * METRES_PER_PIXEL
LENGTHS = np.linalg.norm(np.diff(POINTS, axis=0), axis=1)
DIST = np.r_[0., np.cumsum(LENGTHS)]
SAMPLES = np.r_[np.arange(0., DIST[-1], 0.5), DIST[-1]]
PATH = np.column_stack([np.interp(SAMPLES, DIST, axis) for axis in POINTS.T])


def project(position, last):
    # The first and last legs share a junction; search only the current leg.
    lo, hi = np.searchsorted(SAMPLES, [max(0, last - 6), last + 15])
    return lo + np.argmin(np.linalg.norm(PATH[lo:hi] - position, axis=1))


def target(s):
    return PATH[min(len(PATH) - 1, np.searchsorted(SAMPLES, s))]


# Measured signal locations on the corresponding legs of the printed map.
def landmark(pixel, approx):
    point = (np.asarray(pixel) - PIXELS[0]) * METRES_PER_PIXEL
    indexes = np.flatnonzero(abs(SAMPLES - approx) < 50)
    return SAMPLES[indexes[np.argmin(np.linalg.norm(PATH[indexes] - point, axis=1))]]


SIGNALS = [4., landmark((934, 133), 60), landmark((651, 276), 300),
           landmark((428, 378), 760), landmark((722, 986), 1750),
           landmark((928, 160), 2820)]
