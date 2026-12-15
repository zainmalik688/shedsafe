"""The 8 features the failure predictor sees, computed from one worker's heartbeats.

The master uses this live (strategy S3) and the training script uses it on recorded
heartbeats, so training and use always compute the features the same way.
"""
OFFLINE_AFTER_S = 6  # a heartbeat that arrives after a longer silence means the worker was offline
RECENT_MIN = 600  # "recent" outages: the last 10 real minutes = 600 simulated minutes
DRAIN_WINDOW = 5  # compare the battery with the heartbeat this many beats earlier
FEATURES = [
    "battery", "drain_per_min", "grid_on", "min_to_scheduled_cut",
    "min_since_outage", "outages_recent", "heartbeat_delay_s", "cpu",
]


def make_features(history, min_to_scheduled_cut):
    """history: this worker's heartbeats so far, oldest first, as dicts with
    sim_min, battery, grid_on, cpu and delay_s. Returns the features of the newest one."""
    now = history[-1]
    old = history[max(0, len(history) - 1 - DRAIN_WINDOW)]
    span = now["sim_min"] - old["sim_min"]
    drain = (now["battery"] - old["battery"]) / span if span > 0 else 0.0
    returns = [h["sim_min"] for h in history if h["delay_s"] > OFFLINE_AFTER_S]  # back after an outage
    since = now["sim_min"] - returns[-1] if returns else now["sim_min"]
    recent = sum(1 for t in returns if now["sim_min"] - t <= RECENT_MIN)
    return [
        now["battery"], round(drain, 4), int(now["grid_on"]), min_to_scheduled_cut,
        round(since, 1), recent, now["delay_s"], now["cpu"],
    ]
