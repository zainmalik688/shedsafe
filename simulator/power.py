"""Simulated power supply of each worker: load-shedding, battery drain and random outages.

The whole timeline is computed in advance from a seed, so every strategy faces exactly
the same power cuts for the same seed. Time is counted in simulated minutes, and
1 real second = 1 simulated minute (1 simulated hour = 1 real minute).
"""
import random
from dataclasses import dataclass

SIM_MINUTES_PER_SECOND = 1
GROUP = {1: "A", 2: "A", 3: "B", 4: "B", 5: "C"}  # load-shedding area of each worker
GROUP_OFFSET_H = {"A": 0, "B": 2, "C": 4}  # each group's cuts start at this hour, then every 6 hours
BATTERY_HOURS = {1: 2.0, 2: 1.5, 3: 2.5, 4: 1.0, 5: 3.0}  # full battery life under work load
CHARGE_PER_MIN = 100 / 120  # an empty battery is full after 2 hours on the grid
BOOT_MIN = 3  # minutes a worker needs to start again after its power returns
SCENARIOS = {
    "none": {"slot_h": 0, "grid_faults_per_day": 0, "crashes_per_day": 0},  # no power cuts (speedup tests)
    "light": {"slot_h": 1, "grid_faults_per_day": 2, "crashes_per_day": 0.5},
    "normal": {"slot_h": 2, "grid_faults_per_day": 4, "crashes_per_day": 1},
    "heavy": {"slot_h": 3, "grid_faults_per_day": 8, "crashes_per_day": 2},
}


@dataclass
class Timeline:
    """One worker's power state for every simulated minute of a run."""
    grid: list  # True when the grid supplies power
    battery: list  # battery charge in percent
    online: list  # True when the worker is running
    day_start_min: int  # time of day (minutes after midnight) when the run starts
    group: str
    slot_h: int


def scheduled_cut(group, minute_of_day, slot_h):
    """True during the group's published load-shedding slot."""
    hours_into_cycle = (minute_of_day / 60 - GROUP_OFFSET_H[group]) % 6
    return hours_into_cycle < slot_h


def random_intervals(rng, per_day, min_len, max_len, minutes):
    """Random outage windows: on average `per_day` starts per 1,440 minutes."""
    busy = [False] * minutes
    chance = per_day / 1440
    t = 0
    while t < minutes:
        if rng.random() < chance:
            length = rng.randint(min_len, max_len)
            for i in range(t, min(t + length, minutes)):
                busy[i] = True
            t += length
        else:
            t += 1
    return busy


def build_timeline(worker, seed, scenario, minutes):
    params = SCENARIOS[scenario]
    group = GROUP[worker]
    day_start = random.Random(f"{seed}-day").randint(0, 1439)  # same clock for every worker in a run
    group_faults = random_intervals(random.Random(f"{seed}-{group}-faults"), params["grid_faults_per_day"], 30, 90, minutes)
    rng = random.Random(f"{seed}-worker-{worker}")
    crashes = random_intervals(rng, params["crashes_per_day"], 5, 15, minutes)
    drain_per_min = 100 / (BATTERY_HOURS[worker] * 60)

    battery = rng.uniform(30, 100)
    dead = False  # battery ran out
    boot_left = 0
    grid, levels, online = [], [], []
    for t in range(minutes):
        grid_on = not group_faults[t] and not scheduled_cut(group, (day_start + t) % 1440, params["slot_h"])
        if grid_on:
            battery = min(100.0, battery + CHARGE_PER_MIN)
            if dead:
                dead, boot_left = False, BOOT_MIN
        elif not dead and not crashes[t]:  # a crashed machine is off and uses no battery
            battery = max(0.0, battery - drain_per_min * rng.uniform(0.9, 1.1))
            if battery == 0:
                dead = True
        running = not dead and not crashes[t] and boot_left == 0
        boot_left = max(0, boot_left - 1)
        grid.append(grid_on)
        levels.append(round(battery, 2))
        online.append(running)
    return Timeline(grid, levels, online, day_start, group, params["slot_h"])


def state(timeline, minute):
    """Power state at a simulated minute (the last minute is repeated after the end)."""
    t = min(max(int(minute), 0), len(timeline.online) - 1)
    return {"grid_on": timeline.grid[t], "battery": timeline.battery[t], "online": timeline.online[t]}


def minutes_to_next_scheduled_cut(timeline, minute):
    """Minutes until the group's next published slot starts (0 if one is happening now)."""
    for ahead in range(0, 6 * 60 + 1):
        if scheduled_cut(timeline.group, (timeline.day_start_min + int(minute) + ahead) % 1440, timeline.slot_h):
            return ahead
    return 6 * 60
