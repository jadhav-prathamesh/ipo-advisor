import pytest
from features.allotment_probability import retail_allotment_probability


def test_undersubscribed_returns_one():
    assert retail_allotment_probability(0.8) == 1.0


def test_exactly_one_returns_one():
    assert retail_allotment_probability(1.0) == 1.0


def test_four_times_subscribed():
    assert retail_allotment_probability(4.0) == pytest.approx(0.25)


def test_ten_times_subscribed():
    assert retail_allotment_probability(10.0) == pytest.approx(0.1)


def test_negative_raises():
    with pytest.raises(ValueError):
        retail_allotment_probability(-1.0)
