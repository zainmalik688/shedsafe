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


load_job()  # fails at startup if the labels file is missing, never later
