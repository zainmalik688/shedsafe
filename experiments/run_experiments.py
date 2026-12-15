"""Runs batches of cluster runs one after another (Python standard library only).

    python experiments/run_experiments.py data      6 runs that record heartbeats for the failure predictor
    python experiments/run_experiments.py main      2 scenarios x 4 strategies x 3 seeds = 24 runs
    python experiments/run_experiments.py speedup   1 to 5 workers without power cuts

Each run's files end up in data/logs/<run name>/. A run that already has a summary.json is
skipped, so an interrupted batch continues where it stopped.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "data", "logs")
STATUS_URL = "http://127.0.0.1:8100/status"
WORKERS = [f"worker-{n}" for n in range(1, 6)]

DATA_SEEDS = range(100, 106)  # never used in the main experiments
DATA_SCENARIOS = ("light", "normal", "heavy")
DATA_MINUTES = 15
MAIN_SEEDS = range(3)
MAIN_STRATEGIES = ("S0", "S1", "S2", "S3")
MAIN_SCENARIOS = ("normal", "heavy")  # light has about one cut a day: too few to compare strategies
MAIN_VIEWS = 30  # about 4-5 minutes per run
SPEEDUP_VIEWS = 10  # only the timing matters here
MAX_MINUTES = 45  # a run that has not finished by then is stopped and recorded as unfinished


def compose(*args, env=None):
    subprocess.run(["docker", "compose", *args], cwd=ROOT, env={**os.environ, **(env or {})}, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def status():
    try:
        with urllib.request.urlopen(STATUS_URL, timeout=5) as response:
            return json.load(response)
    except OSError:
        return None


def run(name, strategy, seed, scenario, views, workers=WORKERS, minutes=MAX_MINUTES, stop_when_done=True):
    summary_path = os.path.join(LOGS, name, "summary.json")
    if os.path.exists(summary_path):
        print(f"{name}: already done, skipped", flush=True)
        return
    env = {"STRATEGY": strategy, "SEED": str(seed), "SCENARIO": scenario, "VIEWS": str(views), "RUN_NAME": name}
    compose("down")
    compose("up", "-d", "master", *workers, env=env)
    started = time.monotonic()
    last = None
    while time.monotonic() - started < minutes * 60:
        time.sleep(5)
        last = status() or last
        if stop_when_done and last and last["finished"]:
            break
    last = status() or last
    compose("down")
    if not os.path.exists(summary_path):  # stopped by the time limit: keep what was measured
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump({**(last or {}), "stopped_after_min": minutes}, f, indent=2)
    print(f"{name}: finished={last and last['finished']}, {time.monotonic() - started:.0f} s", flush=True)


def main(batch):
    subprocess.run(["docker", "compose", "build"], cwd=ROOT, check=True)
    if batch == "data":
        for i, seed in enumerate(DATA_SEEDS):
            scenario = DATA_SCENARIOS[i % len(DATA_SCENARIOS)]
            # the job never ends within 15 minutes at 162 views, so every run records 15 minutes of heartbeats
            run(f"data-{scenario}-seed{seed}", "S1", seed, scenario, 162, minutes=DATA_MINUTES, stop_when_done=False)
    elif batch == "main":
        for seed in MAIN_SEEDS:
            for scenario in MAIN_SCENARIOS:
                for strategy in MAIN_STRATEGIES:
                    run(f"main-{scenario}-{strategy}-seed{seed}", strategy, seed, scenario, MAIN_VIEWS)
    elif batch == "speedup":
        for count in range(1, 6):
            run(f"speedup-{count}-workers", "S1", 0, "none", SPEEDUP_VIEWS, workers=WORKERS[:count])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
