"""Tests task splitting, assignment and the master API."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "master"))

from scheduler import Job  # noqa: E402


def test_tasks_cover_every_image_once():
    job = Job(total_images=250, task_size=100)
    assert job.tasks == {0: (0, 100), 1: (100, 200), 2: (200, 250)}


def test_each_task_goes_to_one_worker():
    job = Job(250, 100)
    assert job.next_task("w1") == 0
    assert job.next_task("w2") == 1
    assert job.next_task("w1") == 2
    assert job.next_task("w3") is None
    assert job.assigned == {0: "w1", 1: "w2", 2: "w1"}


def test_only_the_assigned_worker_can_finish_a_task_once():
    job = Job(250, 100)
    job.next_task("w1")
    assert not job.complete(0, "w2")
    assert job.complete(0, "w1")
    assert not job.complete(0, "w1")
    assert job.done == {0: "w1"}


def test_job_is_finished_when_all_tasks_are_done():
    job = Job(150, 100)
    for worker in ("w1", "w2"):
        task_id = job.next_task(worker)
        job.complete(task_id, worker)
    assert job.finished
