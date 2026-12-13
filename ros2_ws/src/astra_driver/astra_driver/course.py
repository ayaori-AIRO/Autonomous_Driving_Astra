"""Cumulative wheel odometer readings in metres from the start of the measured lap."""

# Enter camera turn mode at these readings; the wheels can turn later at the opening.
TURNS = (
    (299.5, 'right'),
    (453.8, 'left'),
    (743.0, 'right'),
    (1723.2, 'right'),
    (1827.8, 'left'),
    (1938.5, 'left'),
    (2052.8, 'right'),
    (2302.5, 'left'),
    (2807.5, 'right'),
)
# Relative heading changes measured with the IMU between the approach and exit
# lanes. Other maneuvers on this lap are quarter turns.
OBLIQUE_TURN_DEGREES = {1938.5: 60., 2052.8: 60.}
FINISH_M = 2863.0

# Approximate stop-line neighbourhoods observed in the same lap.
SIGNAL_METRES = (4., 50., 297., 754., 1732., 2804.)

# Stop-line station -> corresponding index in TURNS for signalled right turns.
RIGHT_TURN_AT_SIGNAL = dict(zip(SIGNAL_METRES[2:], (0, 2, 3, 8)))
