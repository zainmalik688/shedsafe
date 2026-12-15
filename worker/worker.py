"""Worker: asks the master for tasks, classifies them in batches, sends heartbeats and obeys its power supply."""
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from classify import classify, make_pool

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulator"))
from power import SIM_MINUTES_PER_SECOND, build_timeline, state  # noqa: E402

MASTER_URL = os.environ.get("MASTER_URL", "http://master:8000")
IMAGES_PATH = os.environ.get("IMAGES_PATH", "/data/cifar10/test_images.npy")
PROCESSES = int(os.environ.get("PROCESSES", "4"))
WORKER_ID = os.environ.get("WORKER_ID") or socket.gethostname()
BATCH = 10  # images classified between two progress checks
HEARTBEAT_S = 2
TIMELINE_MINUTES = 48 * 60


class Status:
    """What the heartbeat thread reports about the main loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.task_id = None
        self.unsaved = 0
        self.busy_s = 0.0
        self.migrate = False


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(MASTER_URL + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def wait_for_master():
    while True:
        try:
            return request("/run")
        except (urllib.error.URLError, OSError):
            time.sleep(1)


class Power:
    def __init__(self, run):
        number = int(re.search(r"(\d+)$", WORKER_ID).group(1))
        self.timeline = build_timeline(number, run["seed"], run["scenario"], TIMELINE_MINUTES)
        self.clock_start = run["clock_start"]

    def now(self):
        return state(self.timeline, (time.time() - self.clock_start) * SIM_MINUTES_PER_SECOND)


def heartbeat_loop(power, status):
    last_time, last_busy = time.monotonic(), 0.0
    while True:
        time.sleep(HEARTBEAT_S)
        now = power.now()
        if not now["online"]:
            continue  # a machine without power sends nothing
        with status.lock:
            elapsed = time.monotonic() - last_time
            cpu = min(1.0, (status.busy_s - last_busy) / elapsed)
            last_time, last_busy = time.monotonic(), status.busy_s
            body = {"worker": WORKER_ID, "battery": now["battery"], "grid_on": now["grid_on"], "cpu": round(cpu, 2),
                    "task_id": status.task_id, "unsaved": status.unsaved}
        try:
            reply = request("/heartbeat", body)
        except (urllib.error.URLError, OSError):
            continue
        if reply["action"] == "migrate":
            with status.lock:
                status.migrate = True


def run_task(pool, images, task, run, power, status):
    """Classify one task. Returns early if the power fails or the master asks to move the work."""
    task_id, pos, end = task["task_id"], task["start"], task["end"]
    unsaved = []
    last_save = time.monotonic()
    with status.lock:
        status.task_id, status.unsaved, status.migrate = task_id, 0, False
    try:
        while pos < end:
            if not power.now()["online"]:
                print(f"{WORKER_ID}: power lost, {len(unsaved)} unsaved labels lost", flush=True)
                return
            if status.migrate:
                request(f"/tasks/{task_id}/release", {"worker": WORKER_ID, "labels": unsaved})
                print(f"{WORKER_ID}: moved task {task_id} away before the power fails", flush=True)
                return
            started = time.monotonic()
            labels = classify(pool, np.asarray(images[pos:min(pos + BATCH, end)]), PROCESSES, run["views"])
            unsaved += labels
            pos += len(labels)
            with status.lock:
                status.busy_s += time.monotonic() - started
                status.unsaved = len(unsaved)
            every = run["checkpoint_every_s"]
            if every and pos < end and time.monotonic() - last_save >= every:
                request(f"/tasks/{task_id}/checkpoint", {"worker": WORKER_ID, "labels": unsaved})
                unsaved, last_save = [], time.monotonic()
                with status.lock:
                    status.unsaved = 0
        if power.now()["online"]:
            request(f"/tasks/{task_id}/result", {"worker": WORKER_ID, "labels": unsaved})
    except urllib.error.HTTPError as error:
        if error.code != 409:
            raise
        print(f"{WORKER_ID}: task {task_id} was given to another worker", flush=True)  # we were marked offline
    finally:
        with status.lock:
            status.task_id, status.unsaved = None, 0


def main():
    images = np.load(IMAGES_PATH, mmap_mode="r")
    run = wait_for_master()
    power, status = Power(run), Status()
    threading.Thread(target=heartbeat_loop, args=(power, status), daemon=True).start()
    pool, done = None, 0
    print(f"{WORKER_ID}: started, strategy {run['strategy']}, seed {run['seed']}, {run['scenario']} scenario, {run['views']} views", flush=True)
    while True:
        if not power.now()["online"]:
            if pool is not None:  # power cut: the processes and everything in memory are gone
                pool.terminate()
                pool = None
            time.sleep(0.2)
            continue
        if pool is None:
            pool = make_pool(PROCESSES)  # (re)start after the power returns
        try:
            reply = request("/tasks/next", {"worker": WORKER_ID})
        except (urllib.error.URLError, OSError):
            time.sleep(1)
            continue
        if reply["status"] == "done":
            break
        if reply["status"] == "wait":
            time.sleep(1)
            continue
        run_task(pool, images, reply, run, power, status)
        done += 1
    pool.close()
    pool.join()
    print(f"{WORKER_ID}: job finished, {done} tasks handled here", flush=True)


if __name__ == "__main__":
    main()
