import numpy as np

from mouthlingo.vision.decision import dtw_distance


def test_dtw_identical_is_zero():
    a = np.array([0.0, 1.0, 2.0])
    assert dtw_distance(a, a) == 0.0
