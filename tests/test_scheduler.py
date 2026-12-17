"""Tests task splitting, assignment and the master API."""
import json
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


def test_saved_progress_survives_a_release():
    job = Job(250, 100)
    job.next_task("w1")
    assert job.save_progress(0, "w1", 30)
    assert not job.save_progress(0, "w2", 10)  # only the owner can save progress
    job.release(0)
    assert job.progress[0] == 30 and 0 not in job.assigned
    assert job.next_task("w2") == 0  # a released task goes first, before new tasks
    assert job.tasks_of("w2") == [0]


def make_client(strategy="S1", predictor=None):
    """Import the master app against a small temporary labels file."""
    folder = tempfile.mkdtemp()
    labels_path = os.path.join(folder, "labels.npy")
    np.save(labels_path, np.arange(250) % 10)
    os.environ.update(LABELS_PATH=labels_path, LOG_DIR=folder, TASK_SIZE="100")
    import main
    from fastapi.testclient import TestClient

    main.reset(250, 100, np.arange(250) % 10, strategy=strategy, log_dir=folder, predictor=predictor)
    return TestClient(main.app), main, folder


def true_labels(start, end):
    return [i % 10 for i in range(start, end)]


def beat(client, worker, battery=80.0, grid_on=True, task_id=None, unsaved=0):
    body = {"worker": worker, "battery": battery, "grid_on": grid_on, "cpu": 0.5, "task_id": task_id, "unsaved": unsaved}
    return client.post("/heartbeat", json=body)


def test_api_runs_a_whole_job_and_reports_accuracy():
    client, _, folder = make_client()
    while True:
        reply = client.post("/tasks/next", json={"worker": "w1"}).json()
        if reply["status"] == "done":
            break
        url = f"/tasks/{reply['task_id']}/result"
        assert client.post(url, json={"worker": "w1", "labels": true_labels(reply["start"], reply["end"])}).status_code == 200
    status = client.get("/status").json()
    assert status["finished"] and status["accuracy"] == 1.0
    assert status["check"] == {"labelled": 250, "missing": 0, "duplicates": 0}
    with open(os.path.join(folder, "summary.json")) as f:
        assert json.load(f)["accuracy"] == 1.0


def test_api_rejects_duplicate_wrong_worker_and_bad_labels():
    client, _, _ = make_client()
    task = client.post("/tasks/next", json={"worker": "w1"}).json()
    url = f"/tasks/{task['task_id']}/result"
    good = [0] * 100
    assert client.post(url, json={"worker": "w2", "labels": good}).status_code == 409
    assert client.post(url, json={"worker": "w1", "labels": [0] * 99}).status_code == 422
    assert client.post(url, json={"worker": "w1", "labels": [10] * 100}).status_code == 422
    assert client.post(url, json={"worker": "w1", "labels": good}).status_code == 200
    assert client.post(url, json={"worker": "w1", "labels": good}).status_code == 409
    assert client.post("/tasks/99/result", json={"worker": "w1", "labels": good}).status_code == 404


def test_checkpoint_then_result_labels_each_image_once():
    client, _, _ = make_client()
    task = client.post("/tasks/next", json={"worker": "w1"}).json()
    url = f"/tasks/{task['task_id']}"
    assert client.post(url + "/checkpoint", json={"worker": "w1", "labels": true_labels(0, 40)}).status_code == 200
    assert client.post(url + "/result", json={"worker": "w1", "labels": true_labels(0, 100)}).status_code == 422
    assert client.post(url + "/result", json={"worker": "w1", "labels": true_labels(40, 100)}).status_code == 200
    status = client.get("/status").json()
    assert status["checkpoints"] == 1 and status["checkpoint_images"] == 40
    assert status["check"]["duplicates"] == 0 and status["check"]["labelled"] == 100


def test_migration_hands_saved_labels_to_the_next_worker():
    client, _, _ = make_client()
    task = client.post("/tasks/next", json={"worker": "w1"}).json()
    url = f"/tasks/{task['task_id']}"
    assert client.post(url + "/release", json={"worker": "w1", "labels": true_labels(0, 70)}).status_code == 200
    moved = client.post("/tasks/next", json={"worker": "w2"}).json()
    assert moved["task_id"] == task["task_id"] and moved["start"] == 70
    assert client.post(url + "/result", json={"worker": "w2", "labels": true_labels(70, 100)}).status_code == 200
    status = client.get("/status").json()
    assert status["migrations"] == 1 and status["check"]["labelled"] == 100 and status["check"]["duplicates"] == 0


def test_worker_without_heartbeats_is_marked_offline_and_its_task_requeued():
    client, main, folder = make_client()
    task = client.post("/tasks/next", json={"worker": "w1"}).json()
    assert beat(client, "w1", task_id=task["task_id"], unsaved=35).json() == {"action": "run"}
    last_seen = main.state["workers"]["w1"]["last_seen"]
    main.check_offline(last_seen + 5)
    assert main.state["workers"]["w1"]["online"]  # 5 s is not enough
    main.check_offline(last_seen + 7)
    status = client.get("/status").json()
    assert status["offline_events"] == 1 and status["lost_images"] == 35 and status["workers_online"] == []
    assert client.post("/tasks/next", json={"worker": "w2"}).json()["task_id"] == task["task_id"]
    late = client.post(f"/tasks/{task['task_id']}/result", json={"worker": "w1", "labels": true_labels(0, 100)})
    assert late.status_code == 409  # the lost worker cannot finish it any more
    beat(client, "w1")
    assert client.get("/status").json()["workers_online"] == ["w1"]
    with open(os.path.join(folder, "events.csv")) as f:
        events = [line.split(",")[3] for line in f.read().splitlines()[1:]]
    assert events == ["offline", "task_lost", "back"]


def test_workers_that_stop_after_the_job_are_not_counted_as_power_cuts():
    client, main, _ = make_client()
    beat(client, "w1")
    for _ in range(3):
        task = client.post("/tasks/next", json={"worker": "w1"}).json()
        client.post(f"/tasks/{task['task_id']}/result", json={"worker": "w1", "labels": true_labels(task["start"], task["end"])})
    main.check_offline(main.state["workers"]["w1"]["last_seen"] + 60)  # the worker has exited
    status = client.get("/status").json()
    assert status["finished"] and status["offline_events"] == 0 and status["workers_online"] == ["w1"]


def test_battery_rule_moves_work_only_under_s2():
    for strategy, expected in (("S1", "run"), ("S2", "migrate")):
        client, _, _ = make_client(strategy)
        task = client.post("/tasks/next", json={"worker": "w1"}).json()
        assert beat(client, "w1", battery=15, grid_on=False, task_id=task["task_id"]).json()["action"] == expected
    assert client.post("/tasks/next", json={"worker": "w1"}).json()["status"] == "wait"  # no new work while at risk
    assert beat(client, "w1", battery=15, grid_on=True).json()["action"] == "run"  # charging is safe


def test_heartbeat_input_is_checked():
    client, _, _ = make_client()
    assert beat(client, "w1", battery=120).status_code == 422
    assert client.post("/heartbeat", json={"worker": "w1"}).status_code == 422


def test_only_s1_asks_workers_for_periodic_checkpoints():
    client, _, _ = make_client("S1")
    assert client.get("/run").json()["checkpoint_every_s"] == 20
    client, _, _ = make_client("S0")
    assert client.get("/run").json()["checkpoint_every_s"] is None


class FixedModel:
    """Stands in for the trained predictor: always gives the same risk."""

    def __init__(self, risk):
        self.risk = risk

    def predict_proba(self, rows):
        assert len(rows[0]) == 8  # the eight features
        return np.array([[1 - self.risk, self.risk]])


def test_predictor_moves_work_only_when_risk_reaches_the_threshold():
    for risk, expected in ((0.39, "run"), (0.4, "migrate")):
        client, main, folder = make_client("S3", {"model": FixedModel(risk), "threshold": 0.4})
        task = client.post("/tasks/next", json={"worker": "worker-1"}).json()
        assert beat(client, "worker-1", grid_on=True, task_id=task["task_id"]).json()["action"] == expected
    with open(os.path.join(folder, "heartbeats.csv")) as f:
        assert f.read().splitlines()[-1].endswith(",0.4")  # the risk is logged with each heartbeat


def test_dashboard_shows_the_job_and_each_worker():
    client, _, _ = make_client()
    beat(client, "worker-1", battery=42, grid_on=False)
    page = client.get("/").text
    assert "ShedSafe" in page and "/stream" in page and "esc(w.name)" in page  # names are escaped
    data = client.get("/dashboard-data").json()
    names = [w["name"] for w in data["workers"]]
    assert names == ["worker-1", "worker-2", "worker-3", "worker-4", "worker-5"]  # all five, even before a heartbeat
    first, second = data["workers"][0], data["workers"][1]
    assert first["seen"] and first["battery"] == 42 and first["grid_on"] is False and first["online"] is True
    assert first["group"] == "A" and set(first["power_now"]) == {"grid_on", "battery", "online"}
    assert second["seen"] is False and "battery" not in second


def test_dashboard_data_has_tasks_events_power_and_rules():
    client, main, _ = make_client("S2")
    task = client.post("/tasks/next", json={"worker": "worker-1"}).json()
    beat(client, "worker-1", battery=10, grid_on=False, task_id=task["task_id"], unsaved=7)
    url = f"/tasks/{task['task_id']}"
    client.post(url + "/checkpoint", json={"worker": "worker-1", "labels": true_labels(0, 10)})
    data = client.get("/dashboard-data").json()
    assert data["tasks"][0] == {"id": 0, "status": "working", "worker": "worker-1", "size": 100, "saved": 10, "unsaved": 7}
    assert data["tasks"][1]["status"] == "waiting" and data["tasks"][1]["worker"] is None
    assert data["workers"][0]["at_risk"] is True  # on battery below 20% under S2
    assert data["rules"]["low_battery"] == 20 and data["rules"]["threshold"] is None
    client.post(url + "/release", json={"worker": "worker-1", "labels": true_labels(10, 20)})
    data = client.get("/dashboard-data").json()
    assert [e["event"] for e in data["events"]] == ["start", "checkpoint", "migrate"]
    assert data["tasks"][0]["status"] == "waiting" and data["tasks"][0]["saved"] == 20  # resumes from image 20
    assert len(data["power"]["migrations"]) == 1
    segments = data["power"]["workers"]["worker-1"]
    assert segments and all(kind in ("grid", "battery", "off") for _, _, kind in segments)
    assert segments[0][0] == data["power"]["start"] and segments[-1][1] <= data["power"]["end"]


def test_dashboard_keeps_only_the_latest_events():
    client, main, _ = make_client()
    for i in range(main.EVENTS_KEPT + 5):
        main.log_event("worker-1", "offline", i)
    events = client.get("/dashboard-data").json()["events"]
    assert len(events) == main.EVENTS_KEPT and events[-1]["task_id"] == main.EVENTS_KEPT + 4


def test_every_change_is_pushed_to_the_live_stream_at_once():
    import asyncio

    client, main, _ = make_client()

    class Browser:  # stands in for the request; closes the stream after three messages
        def __init__(self):
            self.messages = 0

        async def is_disconnected(self):
            return self.messages >= 3

    async def read():
        browser, versions = Browser(), []
        async for message in main.snapshots(browser, check_s=0.01, idle_s=60):
            versions.append(json.loads(message.removeprefix("data: "))["version"])
            browser.messages += 1
            if browser.messages < 3:
                beat(client, "worker-1")  # a heartbeat arrives
        return versions

    versions = asyncio.run(asyncio.wait_for(read(), timeout=5))
    assert len(versions) == 3 and versions[0] < versions[1] < versions[2]  # one message per change, no waiting
