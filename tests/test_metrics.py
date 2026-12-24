import numpy as np
import pytest
from studentlife_stress.metrics.classification import f1, measures, toa_metrics


def test_metric_macro_f1():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 0, 2])
    expected = (.5 + .8 + 2/3) / 3
    assert f1(y, p) == pytest.approx(expected)
    assert measures(y, p, np.eye(3)[p])["macro_f1"] == pytest.approx(expected)
    assert toa_metrics(y, p, np.eye(3)[p])["macro_f1"] == pytest.approx(expected)
