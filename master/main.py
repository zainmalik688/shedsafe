"""Master node: hands out tasks, watches worker heartbeats and applies the recovery strategy."""
import asyncio
import csv
import json
import os
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulator"))
from features import make_features  # noqa: E402
from power import GROUP, SIM_MINUTES_PER_SECOND, build_timeline, minutes_to_next_scheduled_cut  # noqa: E402
from power import state as power_now  # noqa: E402
from results import Results  # noqa: E402
from scheduler import Job  # noqa: E402

LABELS_PATH = os.environ.get("LABELS_PATH", "/data/cifar10/test_labels.npy")
LOG_DIR = os.environ.get("LOG_DIR", "/data/logs")
TASK_SIZE = int(os.environ.get("TASK_SIZE", "100"))
STRATEGY = os.environ.get("STRATEGY", "S1")  # S0 none, S1 periodic checkpoints, S2 battery rule, S3 predictor
SEED = int(os.environ.get("SEED", "0"))
SCENARIO = os.environ.get("SCENARIO", "normal")
VIEWS = int(os.environ.get("VIEWS", "1"))  # test-time augmentation views per image (work per task)
RUN_NAME = os.environ.get("RUN_NAME") or datetime.now(timezone.utc).strftime("run_%Y%m%d-%H%M%S")

OFFLINE_AFTER_S = 6  # 3 missed heartbeats of 2 s
CHECKPOINT_EVERY_S = 20  # S1 only
LOW_BATTERY = 20  # S2: move work when on battery below this percent
PREDICTOR_PATH = os.environ.get("PREDICTOR_PATH", "/predictor/predictor.joblib")  # S3
UNNEEDED_WINDOW_MIN = 60  # a migration was unnecessary if the worker stayed online this long after it
TIMELINE_MINUTES = 48 * 60
STRATEGIES = ("S0", "S1", "S2", "S3")
EVENTS_KEPT = 40  # latest events shown on the dashboard
POWER_PAST_MIN, POWER_AHEAD_MIN = 4 * 60, 2 * 60  # the dashboard power chart: 4 hours back, 2 ahead
STREAM_CHECK_S = 0.05  # the live stream looks for changes this often
STREAM_IDLE_S = 1  # and sends anyway after this long, so clocks keep moving

lock = threading.Lock()  # FastAPI runs the endpoints in a thread pool
state = {}


def worker_number(name):
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else None


def load_predictor():
    import joblib  # only S3 needs scikit-learn

    return joblib.load(PREDICTOR_PATH)


def reset(total_images, task_size, true_labels=None, strategy=STRATEGY, log_dir=None, predictor=None):
    """Start a new job. Also used by the tests."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy}")
    run_dir = log_dir or os.path.join(LOG_DIR, RUN_NAME)
    os.makedirs(run_dir, exist_ok=True)
    state.update(
        job=Job(total_images, task_size),
        results=Results(total_images),
        true_labels=true_labels,
        strategy=strategy,
        run_dir=run_dir,
        clock_start=time.time(),  # simulated minute 0 for every worker
        started_at=None,
        finished_at=None,
        per_worker={},
        workers={},  # worker -> last heartbeat details
        history={},  # worker -> its heartbeats, for the predictor features
        predictor=predictor or (load_predictor() if strategy == "S3" else None),
        counts={"lost_images": 0, "checkpoints": 0, "checkpoint_images": 0, "offline_events": 0},
        migrations=[],  # (simulated minute, worker)
        events=[],  # the latest events, newest last, for the dashboard
        version=0,  # goes up on every change, so the live stream knows when to send
        timelines={n: build_timeline(n, SEED, SCENARIO, TIMELINE_MINUTES) for n in range(1, 6)},
    )
    for name, header in (("heartbeats.csv", ["real_s", "sim_min", "worker", "battery", "grid_on", "cpu", "delay_s",
                                             "task_id", "unsaved", "risk"]),
                         ("events.csv", ["real_s", "sim_min", "worker", "event", "task_id", "images"])):
        with open(os.path.join(run_dir, name), "w", newline="") as f:
            csv.writer(f).writerow(header)


def now_times():
    real = time.time() - state["clock_start"]
    return round(real, 2), round(real * SIM_MINUTES_PER_SECOND, 1)


def log_row(name, row):
    with open(os.path.join(state["run_dir"], name), "a", newline="") as f:
        csv.writer(f).writerow(list(now_times()) + row)


def changed():
    state["version"] += 1


def note(worker, event, task_id="", images=0):
    """Add an event to the dashboard feed (not to events.csv)."""
    real_s, sim_min = now_times()
    state["events"] = (state["events"] + [{"real_s": real_s, "sim_min": sim_min, "worker": worker, "event": event,
                                           "task_id": task_id, "images": images}])[-EVENTS_KEPT:]
    changed()


def log_event(worker, event, task_id="", images=0):
    log_row("events.csv", [worker, event, task_id, images])
    note(worker, event, task_id, images)


def should_migrate(info):
    """True when the strategy says the worker is about to lose power."""
    if state["strategy"] == "S2":
        return not info["grid_on"] and info["battery"] < LOW_BATTERY
    if state["strategy"] == "S3":
        return info["risk"] >= state["predictor"]["threshold"]
    return False


def predict_risk(worker, sim_min):
    """Chance (0 to 1) that the worker goes offline within 30 minutes, from its heartbeats so far."""
    timeline = state["timelines"].get(worker_number(worker))
    if timeline is None:
        return 0.0
    features = make_features(state["history"][worker], minutes_to_next_scheduled_cut(timeline, sim_min))
    return float(state["predictor"]["model"].predict_proba([features])[0, 1])


def check_offline(now=None):
    """Mark workers without a heartbeat for 6 s offline and put their tasks back in the queue."""
    now = time.monotonic() if now is None else now
    with lock:
        job = state["job"]
        if job.finished:
            return  # the workers stop when the job is done; that is not a power cut
        for name, info in state["workers"].items():
            if info["online"] and now - info["last_seen"] > OFFLINE_AFTER_S:
                info["online"] = False
                state["counts"]["offline_events"] += 1
                log_event(name, "offline")
                for task_id in job.tasks_of(name):
                    lost = info["unsaved"] if info["task_id"] == task_id else 0
                    state["counts"]["lost_images"] += lost
                    job.release(task_id)
                    log_event(name, "task_lost", task_id, lost)


def watch_workers():
    while True:
        time.sleep(0.5)
        check_offline()


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=watch_workers, daemon=True).start()
    yield


app = FastAPI(title="ShedSafe master", lifespan=lifespan)
DASHBOARD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


class WorkerRequest(BaseModel):
    worker: str = Field(min_length=1, max_length=40)


class Heartbeat(WorkerRequest):
    battery: float = Field(ge=0, le=100)
    grid_on: bool
    cpu: float = Field(ge=0, le=1)
    task_id: int | None = None
    unsaved: int = Field(ge=0)  # images classified in the current task but not saved yet


class LabelsIn(WorkerRequest):
    labels: list[int] = Field(min_length=1)


class ReleaseIn(WorkerRequest):
    labels: list[int] = []  # finished labels handed over with the task (may be empty)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/run")
def run_info():
    return {
        "seed": SEED, "scenario": SCENARIO, "strategy": state["strategy"], "views": VIEWS,
        "clock_start": state["clock_start"],
        "checkpoint_every_s": CHECKPOINT_EVERY_S if state["strategy"] == "S1" else None,
    }


@app.post("/heartbeat")
def heartbeat(body: Heartbeat):
    with lock:
        now = time.monotonic()
        info = state["workers"].get(body.worker)
        delay = round(now - info["last_seen"], 2) if info else 0.0
        if info and not info["online"]:
            log_event(body.worker, "back")
        sim_min = now_times()[1]
        state["history"].setdefault(body.worker, []).append(
            {"sim_min": sim_min, "battery": body.battery, "grid_on": body.grid_on, "cpu": body.cpu, "delay_s": delay})
        risk = predict_risk(body.worker, sim_min) if state["strategy"] == "S3" else None
        info = state["workers"][body.worker] = {**body.model_dump(), "last_seen": now, "online": True, "risk": risk}
        log_row("heartbeats.csv", [body.worker, body.battery, int(body.grid_on), body.cpu, delay,
                                   "" if body.task_id is None else body.task_id, body.unsaved,
                                   "" if risk is None else round(risk, 4)])
        migrate = should_migrate(info) and body.task_id is not None and state["job"].owns(body.task_id, body.worker)
        changed()
        return {"action": "migrate" if migrate else "run"}


@app.post("/tasks/next")
def next_task(body: WorkerRequest):
    with lock:
        job = state["job"]
        if job.finished:
            return {"status": "done"}
        info = state["workers"].get(body.worker)
        if info and should_migrate(info):
            return {"status": "wait"}  # do not give new work to a worker about to lose power
        task_id = job.next_task(body.worker)
        if task_id is None:
            return {"status": "wait"}
        if state["started_at"] is None:
            state["started_at"] = time.monotonic()
        note(body.worker, "start", task_id, job.progress[task_id] - job.tasks[task_id][0])  # images already saved
        return {"status": "task", "task_id": task_id, "start": job.progress[task_id], "end": job.tasks[task_id][1]}


def owned_task(task_id, worker):
    job = state["job"]
    if task_id not in job.tasks:
        raise HTTPException(404, "Unknown task")
    if not job.owns(task_id, worker):
        raise HTTPException(409, "Task is not assigned to this worker")
    return job


def save_labels(job, task_id, worker, labels):
    if not all(0 <= label <= 9 for label in labels):
        raise HTTPException(422, "Labels must be 0 to 9")
    start = job.progress[task_id]
    if start + len(labels) > job.tasks[task_id][1]:
        raise HTTPException(422, "More labels than images left in the task")
    state["results"].add(start, labels)
    job.save_progress(task_id, worker, len(labels))


@app.post("/tasks/{task_id}/checkpoint")
def checkpoint(task_id: int, body: LabelsIn):
    with lock:
        job = owned_task(task_id, body.worker)
        save_labels(job, task_id, body.worker, body.labels)
        state["counts"]["checkpoints"] += 1
        state["counts"]["checkpoint_images"] += len(body.labels)
        note(body.worker, "checkpoint", task_id, len(body.labels))
        return {"status": "saved"}


@app.post("/tasks/{task_id}/release")
def release(task_id: int, body: ReleaseIn):
    """A worker hands its task back before its power fails (migration)."""
    with lock:
        job = owned_task(task_id, body.worker)
        if body.labels:
            save_labels(job, task_id, body.worker, body.labels)
        job.release(task_id)
        state["migrations"].append((now_times()[1], body.worker))
        log_event(body.worker, "migrate", task_id, len(body.labels))
        return {"status": "released"}


@app.post("/tasks/{task_id}/result")
def submit_result(task_id: int, body: LabelsIn):
    with lock:
        job = owned_task(task_id, body.worker)
        if len(body.labels) != job.tasks[task_id][1] - job.progress[task_id]:
            raise HTTPException(422, "Labels do not match the rest of the task")
        save_labels(job, task_id, body.worker, body.labels)
        job.complete(task_id, body.worker)
        state["per_worker"][body.worker] = state["per_worker"].get(body.worker, 0) + 1
        note(body.worker, "done", task_id, len(body.labels))
        if job.finished:
            state["finished_at"] = time.monotonic()
            note("master", "finished")
            with open(os.path.join(state["run_dir"], "summary.json"), "w") as f:
                json.dump(summary(), f, indent=2)
        return {"status": "accepted"}


def unnecessary_migrations():
    """Migrations after which the worker did not go offline within 60 simulated minutes."""
    count = 0
    for minute, worker in state["migrations"]:
        timeline = state["timelines"].get(worker_number(worker))
        if timeline is None:
            continue
        window = timeline.online[int(minute):int(minute) + UNNEEDED_WINDOW_MIN]
        if all(window):
            count += 1
    return count


def summary():
    job, results = state["job"], state["results"]
    elapsed = None
    if state["started_at"] is not None:
        end = state["finished_at"] or time.monotonic()
        elapsed = round(end - state["started_at"], 2)
    accuracy = None
    if job.finished and state["true_labels"] is not None:
        accuracy = round(results.accuracy(state["true_labels"]), 4)
    return {
        "run": os.path.basename(state["run_dir"]),
        "strategy": state["strategy"], "seed": SEED, "scenario": SCENARIO, "views": VIEWS,
        "finished": job.finished,
        "tasks_total": len(job.tasks),
        "tasks_done": len(job.done),
        "tasks_in_progress": len(job.assigned),
        "elapsed_s": elapsed,
        "tasks_per_worker": dict(sorted(state["per_worker"].items())),
        **state["counts"],
        "migrations": len(state["migrations"]),
        "unnecessary_migrations": unnecessary_migrations(),
        "workers_online": sorted(name for name, info in state["workers"].items() if info["online"]),
        "check": results.check(),
        "accuracy": accuracy,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    """Serve the live cluster dashboard."""
    with open(DASHBOARD_PATH, encoding="utf-8") as page:
        return page.read()


def power_window(now_min):
    """Each worker's simulated power from 4 hours back to 2 hours ahead, as [start, end, "grid"|"battery"|"off"]."""
    start = max(0, int(now_min) - POWER_PAST_MIN)
    end = start + POWER_PAST_MIN + POWER_AHEAD_MIN
    workers = {}
    for number, timeline in sorted(state["timelines"].items()):
        segments = []
        for minute in range(start, min(end, len(timeline.online))):
            kind = "off" if not timeline.online[minute] else "grid" if timeline.grid[minute] else "battery"
            if segments and segments[-1][2] == kind:
                segments[-1][1] = minute + 1
            else:
                segments.append([minute, minute + 1, kind])
        workers[f"worker-{number}"] = segments
    return {"start": start, "end": end, "workers": workers,
            "migrations": [[minute, worker] for minute, worker in state["migrations"] if minute >= start]}


def task_view():
    """Every task with its state, its worker and how many of its images are labelled."""
    job, tasks = state["job"], []
    for task_id, (first, last) in job.tasks.items():
        worker = job.assigned.get(task_id) or job.done.get(task_id)
        saved = job.progress[task_id] - first
        unsaved = 0
        info = state["workers"].get(worker)
        if task_id in job.assigned and info and info["task_id"] == task_id:
            unsaved = info["unsaved"]
        status = "done" if task_id in job.done else "working" if task_id in job.assigned else "waiting"
        tasks.append({"id": task_id, "status": status, "worker": worker, "size": last - first,
                      "saved": saved, "unsaved": unsaved})
    return tasks


def worker_view(name, sim_min, now):
    """What the master knows about one worker, plus its simulated power right now."""
    number = worker_number(name)
    timeline = state["timelines"].get(number)
    info = state["workers"].get(name)
    view = {"name": name, "group": GROUP.get(number), "seen": info is not None,
            "tasks_done": state["per_worker"].get(name, 0),
            "power_now": power_now(timeline, sim_min) if timeline else None}
    if info:
        task_id = next(iter(state["job"].tasks_of(name)), None)  # the master's own record, not the last heartbeat
        view.update(online=info["online"], grid_on=info["grid_on"], battery=info["battery"], cpu=info["cpu"],
                    task_id=task_id, unsaved=info["unsaved"] if info["task_id"] == task_id else 0, risk=info["risk"],
                    at_risk=info["online"] and should_migrate(info),  # the strategy would move its work now
                    last_heartbeat_s=round(max(0, now - info["last_seen"]), 1))
    return view


@app.get("/dashboard-data")
def dashboard_data():
    """Everything the dashboard shows, in one reply."""
    with lock:
        now = time.monotonic()
        real_s, sim_min = now_times()
        names = sorted({f"worker-{n}" for n in state["timelines"]} | set(state["workers"]))
        return {
            **summary(),
            "version": state["version"],
            "real_s": real_s, "sim_minute": sim_min,
            "workers": [worker_view(name, sim_min, now) for name in names],
            "tasks": task_view(),
            "events": state["events"],
            "power": power_window(sim_min),
            "rules": {"offline_after_s": OFFLINE_AFTER_S, "heartbeat_s": 2,
                      "checkpoint_every_s": CHECKPOINT_EVERY_S if state["strategy"] == "S1" else None,
                      "low_battery": LOW_BATTERY if state["strategy"] == "S2" else None,
                      "threshold": state["predictor"]["threshold"] if state["predictor"] else None},
        }


async def snapshots(request, check_s=STREAM_CHECK_S, idle_s=STREAM_IDLE_S):
    """Server-sent events: a new snapshot as soon as anything changes, and at least once a second."""
    sent, last = None, 0.0
    while not await request.is_disconnected():
        if state["version"] != sent or time.monotonic() - last >= idle_s:
            data = dashboard_data()
            sent, last = data["version"], time.monotonic()
            yield f"data: {json.dumps(data)}\n\n"
        await asyncio.sleep(check_s)


@app.get("/stream")
def stream(request: Request):
    """Live updates for the dashboard."""
    return StreamingResponse(snapshots(request), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/status")
def status():
    with lock:
        return summary()


labels = np.load(LABELS_PATH)  # fails at startup if the labels file is missing, never later
reset(len(labels), TASK_SIZE, labels)
