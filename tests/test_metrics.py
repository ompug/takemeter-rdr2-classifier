import numpy as np

from takemeter.metrics import classification_metrics, expected_calibration_error


def test_perfect_metrics():
    labels = ["analysis", "hot_take", "reaction"]
    metrics = classification_metrics(labels, labels)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_ece_bounds():
    ece, bins = expected_calibration_error(
        np.array([0.5, 0.8, 0.9]), np.array([False, True, True])
    )
    assert 0 <= ece <= 1
    assert sum(item["count"] for item in bins) == 3

