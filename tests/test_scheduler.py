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


def make_client():
    """Import the master app against a small temporary labels file."""
    folder = tempfile.mkdtemp()
    labels_path = os.path.join(folder, "labels.npy")
    np.save(labels_path, np.arange(250) % 10)
    os.environ.update(LABELS_PATH=labels_path, LOG_DIR=folder, TASK_SIZE="100")
    import main
    from fastapi.testclient import TestClient

    main.LOG_DIR = folder
    main.reset(250, 100, np.arange(250) % 10)
    return TestClient(main.app), folder


def test_api_runs_a_whole_job_and_reports_accuracy():
    client, folder = make_client()
    while True:
        reply = client.post("/tasks/next", json={"worker": "w1"}).json()
        if reply["status"] == "done":
            break
        labels = [i % 10 for i in range(reply["start"], reply["end"])]
        assert client.post(f"/tasks/{reply['task_id']}/result", json={"worker": "w1", "labels": labels}).status_code == 200
    status = client.get("/status").json()
    assert status["finished"] and status["accuracy"] == 1.0
    assert status["check"] == {"labelled": 250, "missing": 0, "duplicates": 0}
    assert any(name.startswith("run_") for name in os.listdir(folder))


def test_api_rejects_duplicate_wrong_worker_and_bad_labels():
    client, _ = make_client()
    task = client.post("/tasks/next", json={"worker": "w1"}).json()
    url = f"/tasks/{task['task_id']}/result"
    good = [0] * 100
    assert client.post(url, json={"worker": "w2", "labels": good}).status_code == 409
    assert client.post(url, json={"worker": "w1", "labels": [0] * 99}).status_code == 422
    assert client.post(url, json={"worker": "w1", "labels": [10] * 100}).status_code == 422
    assert client.post(url, json={"worker": "w1", "labels": good}).status_code == 200
    assert client.post(url, json={"worker": "w1", "labels": good}).status_code == 409
    assert client.post("/tasks/99/result", json={"worker": "w1", "labels": good}).status_code == 404
