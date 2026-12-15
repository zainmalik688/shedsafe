"""Tests the simulated power supply."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))

from power import build_timeline, minutes_to_next_scheduled_cut, scheduled_cut, state  # noqa: E402

DAY = 24 * 60


def test_same_seed_gives_the_same_power_cuts():
    assert build_timeline(1, 7, "normal", DAY) == build_timeline(1, 7, "normal", DAY)
    assert build_timeline(1, 7, "normal", DAY).online != build_timeline(1, 8, "normal", DAY).online


def test_battery_stays_between_0_and_100():
    for seed in range(5):
        timeline = build_timeline(4, seed, "heavy", DAY)
        assert all(0 <= level <= 100 for level in timeline.battery)


def test_battery_charges_on_grid_and_drains_without_it():
    timeline = build_timeline(3, 1, "normal", DAY)
    for t in range(1, DAY):
        change = timeline.battery[t] - timeline.battery[t - 1]
        if timeline.grid[t]:
            assert change >= 0
        else:
            assert change <= 0


def test_worker_goes_offline_when_battery_is_empty_without_grid():
    for seed in range(10):
        timeline = build_timeline(4, seed, "heavy", DAY)  # smallest battery
        for t in range(DAY):
            if timeline.battery[t] == 0 and not timeline.grid[t]:
                assert not timeline.online[t]


def test_worker_needs_time_to_start_after_power_returns():
    timeline = build_timeline(4, 2, "heavy", DAY)
    for t in range(1, DAY):
        dead_before = timeline.battery[t - 1] == 0 and not timeline.grid[t - 1]
        if dead_before and timeline.grid[t]:
            assert not timeline.online[t]  # still booting


def test_groups_have_different_load_shedding_slots():
    assert scheduled_cut("A", 30, 2) and not scheduled_cut("B", 30, 2)
    assert scheduled_cut("B", 150, 2) and scheduled_cut("C", 270, 2)
    assert scheduled_cut("A", 6 * 60 + 30, 2)  # repeats every 6 hours


def test_heavier_scenarios_cut_more_power():
    def offline_minutes(scenario):
        return sum(not on for seed in range(5) for w in range(1, 6) for on in build_timeline(w, seed, scenario, DAY).online)

    assert offline_minutes("light") < offline_minutes("normal") < offline_minutes("heavy")


def test_no_power_cuts_in_the_none_scenario():
    for worker in range(1, 6):
        timeline = build_timeline(worker, 3, "none", DAY)
        assert all(timeline.online) and all(timeline.grid)


def test_time_to_next_scheduled_cut():
    timeline = build_timeline(1, 0, "normal", DAY)
    for minute in range(0, DAY, 37):
        ahead = minutes_to_next_scheduled_cut(timeline, minute)
        clock = (timeline.day_start_min + minute + ahead) % 1440
        assert scheduled_cut("A", clock, 2)
        if ahead > 0:
            assert not scheduled_cut("A", (clock - 1) % 1440, 2)


def test_state_after_the_end_repeats_the_last_minute():
    timeline = build_timeline(2, 3, "light", 60)
    assert state(timeline, 500) == state(timeline, 59)
