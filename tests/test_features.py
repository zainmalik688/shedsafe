"""Tests the failure predictor's features."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "master"))

from features import FEATURES, make_features  # noqa: E402


def beat(sim_min, battery, grid_on=False, delay_s=2.0, cpu=0.8):
    return {"sim_min": sim_min, "battery": battery, "grid_on": grid_on, "cpu": cpu, "delay_s": delay_s}


def test_one_value_per_feature():
    assert len(make_features([beat(2, 90)], 120)) == len(FEATURES) == 8


def test_drain_rate_is_battery_change_per_minute():
    history = [beat(t, 100 - t) for t in range(0, 20, 2)]  # loses 1% per minute
    features = dict(zip(FEATURES, make_features(history, 45)))
    assert features["drain_per_min"] == -1.0
    assert features["min_to_scheduled_cut"] == 45 and features["grid_on"] == 0


def test_outages_are_found_from_late_heartbeats():
    history = [beat(2, 90), beat(4, 89), beat(40, 60, delay_s=36), beat(42, 59), beat(700, 99, delay_s=658), beat(702, 99)]
    features = dict(zip(FEATURES, make_features(history, 0)))
    assert features["min_since_outage"] == 2  # back at minute 700
    assert features["outages_recent"] == 1  # the return at minute 40 is more than 600 minutes ago


def test_no_outage_yet_counts_from_the_start():
    features = dict(zip(FEATURES, make_features([beat(2, 90), beat(4, 89)], 10)))
    assert features["min_since_outage"] == 4 and features["outages_recent"] == 0
