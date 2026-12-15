# ShedSafe

Load-shedding-aware distributed task execution with node failure prediction.
Semester project, Parallel and Distributed Computing. The full proposal is in `document/ShedSafe-Proposal.pdf`.

A master node splits an image classification job (CIFAR-10 test set, 10,000 images) into 100 tasks and sends them to 5 worker nodes. Each worker classifies its images in parallel with 4 processes. A power simulator switches workers off according to load-shedding schedules, battery drain and random outages. A random forest on the master predicts which worker will go offline in the next 30 seconds, and the master moves that worker's saved progress to a safer worker before the power fails. Every node runs as a Docker container on one laptop.

## Status

| Week | Part | State |
| --- | --- | --- |
| 1 | Master task queue and API, worker process pool, CNN model, Docker Compose cluster, tests | In progress |
| 2 | Power simulator, heartbeats, checkpoints, strategies S0 to S2 | Not started |
| 3 | Failure predictor and strategy S3 | Not started |
| 4 | Experiments, dashboard, report | Not started |

## How to run

Only Docker Desktop is needed.

1. Train the model and prepare the images (once, about 2 hours on CPU). This downloads CIFAR-10 into `data/cifar10/` and writes `ml/cnn/model/cnn.onnx`:

   ```
   docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r ml/requirements.txt && python -u ml/cnn/train_cnn.py"
   ```

2. Start the cluster. The workers exit when the job is done:

   ```
   docker compose up --build
   ```

3. See the result at http://127.0.0.1:8000/status or in the newest `data/logs/run_*.json`.

4. Run the tests:

   ```
   docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r requirements.txt pytest httpx && python -m pytest -q tests"
   ```

5. Stop the cluster: `docker compose down`.

## Files

```
shedsafe/
├── README.md
├── Dockerfile               One image for the master and the workers
├── requirements.txt         Packages for that image
├── docker-compose.yml       Master and 5 workers on one private network
├── master/
│   ├── main.py              API: give out tasks, take results, report status
│   ├── scheduler.py         Splits the job into tasks and assigns them
│   └── results.py           Stores labels, checks each image is labelled once
├── worker/
│   ├── worker.py            Asks for a task, classifies it, sends labels back
│   └── classify.py          Classifies images with a pool of 4 processes
├── ml/
│   ├── requirements.txt     Packages for training only
│   └── cnn/train_cnn.py     Trains the CNN and exports it to ONNX
├── tests/
│   ├── test_scheduler.py
│   └── test_exactly_once.py
└── document/
    └── ShedSafe-Proposal.pdf
```

`data/` (images, run logs) and `ml/cnn/model/` (the trained model) are created when you run the project and are not stored in Git. Files for the power simulator, failure predictor and experiments are added in the week they are built.
