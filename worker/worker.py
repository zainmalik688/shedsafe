"""Worker loop: asks the master for a task, classifies it and sends the labels back."""
import json
import os
import socket
import time
import urllib.error
import urllib.request

import numpy as np

from classify import classify, make_pool

MASTER_URL = os.environ.get("MASTER_URL", "http://master:8000")
IMAGES_PATH = os.environ.get("IMAGES_PATH", "/data/cifar10/test_images.npy")
PROCESSES = int(os.environ.get("PROCESSES", "4"))
WORKER_ID = os.environ.get("WORKER_ID") or socket.gethostname()


def post(path, body):
    request = urllib.request.Request(
        MASTER_URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def main():
    images = np.load(IMAGES_PATH, mmap_mode="r")
    pool = make_pool(PROCESSES)
    done = 0
    print(f"{WORKER_ID}: ready with {PROCESSES} processes", flush=True)
    while True:
        try:
            reply = post("/tasks/next", {"worker": WORKER_ID})
        except (urllib.error.URLError, OSError) as error:
            print(f"{WORKER_ID}: master not reachable ({error}), retrying", flush=True)
            time.sleep(2)
            continue
        if reply["status"] == "done":
            break
        if reply["status"] == "wait":
            time.sleep(1)
            continue
        labels = classify(pool, np.asarray(images[reply["start"]:reply["end"]]), PROCESSES)
        post(f"/tasks/{reply['task_id']}/result", {"worker": WORKER_ID, "labels": labels})
        done += 1
    pool.close()
    pool.join()
    print(f"{WORKER_ID}: job finished, {done} tasks completed here", flush=True)


if __name__ == "__main__":
    main()
