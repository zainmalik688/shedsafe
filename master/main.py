"""Master node: hands out tasks, collects results and reports job status."""
import json
import os
import threading
import time
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from results import Results
from scheduler import Job

LABELS_PATH = os.environ.get("LABELS_PATH", "/data/cifar10/test_labels.npy")
LOG_DIR = os.environ.get("LOG_DIR", "/data/logs")
TASK_SIZE = int(os.environ.get("TASK_SIZE", "100"))

app = FastAPI(title="ShedSafe master")
lock = threading.Lock()  # FastAPI runs these endpoints in a thread pool
state = {}


def reset(total_images, task_size, true_labels=None):
    """Start a new job. Also used by the tests."""
    state.update(
        job=Job(total_images, task_size),
        results=Results(total_images),
        true_labels=true_labels,
        started_at=None,
        finished_at=None,
        per_worker={},
    )


def load_job():
    labels = np.load(LABELS_PATH)
    reset(len(labels), TASK_SIZE, labels)


class WorkerRequest(BaseModel):
    worker: str = Field(min_length=1, max_length=40)


class ResultIn(WorkerRequest):
    labels: list[int] = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tasks/next")
def next_task(body: WorkerRequest):
    with lock:
        job = state["job"]
        if job.finished:
            return {"status": "done"}
        task_id = job.next_task(body.worker)
        if task_id is None:
            return {"status": "wait"}
        if state["started_at"] is None:
            state["started_at"] = time.monotonic()
        start, end = job.tasks[task_id]
        return {"status": "task", "task_id": task_id, "start": start, "end": end}


@app.post("/tasks/{task_id}/result")
def submit_result(task_id: int, body: ResultIn):
    with lock:
        job = state["job"]
        if task_id not in job.tasks:
            raise HTTPException(404, "Unknown task")
        start, end = job.tasks[task_id]
        if len(body.labels) != end - start or not all(0 <= label <= 9 for label in body.labels):
            raise HTTPException(422, "Labels do not match the task")
        if not job.complete(task_id, body.worker):
            raise HTTPException(409, "Task is not assigned to this worker")
        state["results"].add(start, body.labels)
        state["per_worker"][body.worker] = state["per_worker"].get(body.worker, 0) + 1
        if job.finished:
            state["finished_at"] = time.monotonic()
            write_summary()
        return {"status": "accepted"}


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
        "finished": job.finished,
        "tasks_total": len(job.tasks),
        "tasks_done": len(job.done),
        "tasks_in_progress": len(job.assigned),
        "elapsed_s": elapsed,
        "tasks_per_worker": dict(sorted(state["per_worker"].items())),
        "check": results.check(),
        "accuracy": accuracy,
    }


def write_summary():
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(LOG_DIR, f"run_{stamp}.json"), "w") as f:
        json.dump(summary(), f, indent=2)


@app.get("/status")
def status():
    with lock:
        return summary()


load_job()  # fails at startup if the labels file is missing, never later
