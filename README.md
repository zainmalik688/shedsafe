<div align="center">

# ⚡ ShedSafe

### *Splits. Predicts. Recovers.*

**Distributed image classification that sees the power cut coming:<br/>a master and 5 worker nodes, and a model that moves work off a worker before it loses power.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-master_node-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-6_containers-2496ED?logo=docker&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN_training-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_inference-005CED?logo=onnx&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-failure_predictor-F7931E?logo=scikitlearn&logoColor=white)

Semester Project · Parallel and Distributed Computing · Bahria University<br/>
Student: **Muhammad Zain Ul Abidin**

</div>

---

## 📖 Table of contents

1. [What is ShedSafe?](#-what-is-shedsafe)
2. [Project status](#-project-status)
3. [How it works](#-how-it-works)
4. [Results](#-results)
5. [Master API](#-master-api)
6. [Files](#-files)
7. [Dataset](#-dataset)
8. [How to run](#-how-to-run)
9. [Difficulties faced](#-difficulties-faced)
10. [Scope and limits](#-scope-and-limits)
11. [References](#-references)

---

## 💡 What is ShedSafe?

In Pakistan, load-shedding switches the power off on a schedule, and a computer on battery can die in the middle of a long job. When one machine in a group of computers stops, its unfinished work is lost and has to be done again.

ShedSafe runs a big job on several worker nodes and protects it from power cuts:

- 🧩 a **master** splits the job (10,000 CIFAR-10 images) into 20 tasks of 500 images and hands them out;
- ⚙️ each of the **5 workers** classifies its images in parallel with **4 processes**;
- 🔌 a **power simulator** switches workers off by load-shedding schedule, battery drain and random outages;
- 🔮 a **random forest** on the master predicts which worker will go offline in the next 30 seconds (30 simulated minutes), and the master **moves that worker's saved progress** to a safer worker in time.

Every node is a Docker container, so the whole system runs on **one laptop**.

> [!IMPORTANT]
> The power cuts are **simulated**. ShedSafe shows the idea on one laptop; it has not been tried on real machines losing real power.

---

## 📊 Project status

| Legend | Meaning |
|:---:|---|
| ✅ | Done **and tested** |
| 🟡 | Written or running, not finished |
| ⬜ | Not done |

| Week | Part | Status | Details |
|:---:|---|:---:|---|
| 1 | Job split into tasks, one worker per task | ✅ | 20 tasks of 500 images; tested |
| 1 | Exactly-once check of the labels | ✅ | Every cluster run so far: 10,000 labelled, 0 missing, 0 duplicates |
| 1 | Master API | ✅ | FastAPI; 35 tests in total pass |
| 1 | CNN model for the workers | ✅ | **90.9% test accuracy**, the same in PyTorch and ONNX |
| 1 | Worker with 4 processes | ✅ | 5 workers labelled all 10,000 images in 9 s with no power cuts |
| 1 | Docker Compose cluster (master + 5 workers) | ✅ | Runs on one laptop |
| 2 | Power simulator (schedules, battery, outages) | ✅ | Same seed = same cuts for every strategy; 10 tests |
| 2 | Heartbeats and offline detection | ✅ | Every 2 s, offline after 3 missed; checked under heavy cuts |
| 2 | Checkpoints and strategies S0, S1, S2 | ✅ | S1 and S2 checked on the cluster under heavy cuts; S0 runs in the main batch |
| 3 | Failure predictor and strategy S3 | 🟡 | Code and tests done; the heartbeat data is being recorded now |
| 4 | Experiments (3 scenarios × 4 strategies × 5 seeds, speedup) | 🟡 | Runner and analysis written; they run after the predictor |
| 4 | Live dashboard | ✅ | http://127.0.0.1:8100/ reloads every 2 s; tested |

**Changes from the proposal:**
- The CIFAR-10 files come from the official copy on Hugging Face, because the original download server did not respond.
- Each worker classifies every image **40 times** (shifted and mirrored copies) and averages the answers. Without this, the whole job took 9 seconds, far too short to meet a single power cut. It also raised the accuracy from 90.9% to 92.45%.
- Time is scaled: **1 real second = 1 simulated minute**, so a 6-minute run covers 6 hours of load-shedding.

---

## 🧱 How it works

```mermaid
flowchart TB
    subgraph LAPTOP["💻 One laptop, one private Docker network"]
        direction TB
        M["Master<br/>task queue · results check · API"]
        subgraph WORKERS["5 workers"]
            direction LR
            W1["Worker 1<br/>4 processes"]
            W2["Worker 2<br/>4 processes"]
            W3["Worker 3<br/>4 processes"]
            W4["Worker 4<br/>4 processes"]
            W5["Worker 5<br/>4 processes"]
        end
        PS["Power simulator<br/>schedules · battery · outages"]
        FP["Failure predictor<br/>random forest"]
    end

    M <-->|"tasks and labels"| WORKERS
    PS -.->|"switches off"| WORKERS
    WORKERS -.->|"heartbeats"| FP
    FP -.->|"move work in time"| M

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    classDef running fill:#d97706,stroke:#78350f,color:#ffffff
    classDef planned fill:#6b7280,stroke:#374151,color:#ffffff
    class M,W1,W2,W3,W4,W5,PS done
    class FP running
```

Green = done and tested, amber = written and tested, waiting for its data.

### One task, step by step

```mermaid
sequenceDiagram
    autonumber
    participant W as Worker
    participant P as 4 processes
    participant M as Master
    W->>M: POST /tasks/next
    M-->>W: task 7 = images 3500 to 3999
    loop every 10 images
        W->>P: split them into 4 chunks
        P-->>W: labels (ONNX Runtime)
    end
    W-)M: POST /heartbeat every 2 s (battery, grid, CPU, unsaved work)
    M--)W: "run", or "migrate" if this worker is at risk
    W->>M: POST /tasks/7/checkpoint (S1, every 20 s)
    W->>M: POST /tasks/7/result
    M-->>W: accepted (checked: right worker, right count, labels 0 to 9)
```

### The four strategies (Weeks 2 and 3)

When a worker is moved, its finished labels go to the master and the task continues on another worker from that point. A worker that dies keeps nothing: its unsaved labels are lost and redone.

| Strategy | What happens when a worker loses power |
|---|---|
| **S0** No recovery state | The whole task starts again on another worker |
| **S1** Periodic checkpoints | Progress is saved every 20 s; the task goes on from the last save |
| **S2** Battery rule | Work is moved when the worker is on battery below 20% |
| **S3** Predictive migration *(proposed)* | Work is moved when the predictor says "offline within 30 s" is likely |

---

## 📈 Results

### The CNN

| | Accuracy |
|---|:---:|
| Validation (5,000 training images held back), epoch 10 / 20 / 30 | 81.9% / 87.6% / 91.5% |
| **Test** (10,000 images, used once at the end), PyTorch | **90.9%** |
| Test, the exported ONNX model | 90.9% |
| Test, whole cluster, 5 workers, no power cuts | 90.9% in 9 s |
| Test, whole cluster, averaging 40 views per image | 92.45% |

> [!NOTE]
> The test set was used **only once** for the model, after training ended, so the accuracy is not tuned on it.

Model: 3 blocks of two 3×3 convolutions (48, 96, 192 filters), batch norm, max pooling, global average pooling. Trained with random crops and flips, label smoothing and a one-cycle learning rate for 30 epochs on the CPU. The pixel normalisation is inside the model, so the workers send raw pixels.

### First runs under heavy power cuts (seed 0)

| Run | Time | Outages | Images redone | Moved before a cut (not needed) | Missing / duplicates |
|---|:---:|:---:|:---:|:---:|:---:|
| S1, 100-image tasks | 367 s | 7 | 370 | 0 | 0 / 0 |
| S2, 500-image tasks | 356 s | 7 | 560 | 6 (1) | 0 / 0 |

These two runs only check that recovery works. The full comparison (60 runs) is being run now and will be added here.

---

## 🔌 Master API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/` | Live dashboard: job progress and each worker's power, battery, task and risk |
| `GET` | `/health` | Says the master is up |
| `GET` | `/run` | The run settings every worker uses: strategy, seed, scenario, views, start time |
| `POST` | `/heartbeat` | A worker's battery, grid, CPU and unsaved work; answers `run` or `migrate` |
| `POST` | `/tasks/next` | Gives a worker its next task (or the rest of a moved one), or says `wait` or `done` |
| `POST` | `/tasks/{id}/checkpoint` | Saves the labels finished so far (S1) |
| `POST` | `/tasks/{id}/release` | Hands a task back, with its finished labels, before a power cut (S2, S3) |
| `POST` | `/tasks/{id}/result` | Takes the rest of a task's labels; refuses a wrong worker, a wrong count, labels outside 0–9 and a second copy |
| `GET` | `/status` | Progress, time, lost work, migrations, exactly-once check, accuracy |

A worker with no heartbeat for 6 s is marked offline and its task goes back to the front of the queue. Each run writes `summary.json`, `heartbeats.csv` and `events.csv` to `data/logs/<run name>/`.

---

## 📁 Files

```text
shedsafe/
├── master/
│   ├── main.py              API, heartbeats, offline detection, strategies S0 to S3
│   ├── scheduler.py         Splits the job into tasks, tracks progress and hand-backs
│   ├── results.py           Stores labels, checks each image is labelled once
│   └── features.py          The 8 predictor features, from a worker's heartbeats
├── worker/
│   ├── worker.py            Heartbeats, tasks in batches of 10, checkpoints, power cuts
│   └── classify.py          Classifies with a pool of 4 processes, averaging shifted views
├── simulator/
│   └── power.py             Load-shedding schedule, battery and outages for each worker
├── ml/
│   ├── cnn/train_cnn.py     Trains the CNN and exports it to ONNX
│   ├── predictor/train_predictor.py   Trains and compares the failure predictors
│   └── requirements.txt     Packages for training and charts only
├── experiments/
│   ├── run_experiments.py   Runs the data, main and speedup batches
│   └── analyse.py           Makes the result tables and charts
├── tests/                   35 tests: tasks, API, strategies, power, features, views
├── document/
│   └── ShedSafe-Proposal.pdf
├── Dockerfile               One image for the master and the workers
├── requirements.txt         Packages for that image
├── docker-compose.yml       Master and 5 workers on one private network
└── data/, ml/*/model/       Images, run logs and trained models (never committed)
```

---

## 🗂️ Dataset

| Dataset | Download | Licence |
|---|---|---|
| **CIFAR-10** (Krizhevsky, 2009): 60,000 colour images of 32×32 pixels in 10 classes (50,000 training, 10,000 test) | Official copy on Hugging Face, `uoft-cs/cifar10`. `train_cnn.py` downloads it and checks the counts | No formal licence; free for research use |

The training script refuses the data unless it has exactly 50,000 training and 10,000 test images with the same number in every class.

---

## 🚀 How to run

Only **Docker Desktop** is needed. Everything else runs inside containers.

**1. Train the model and prepare the images** (once, about 2 hours on a CPU):

```powershell
docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r ml/requirements.txt && python -u ml/cnn/train_cnn.py"
```

**2. Start the master and the 5 workers.** Choose the strategy (S0 to S3), the power-cut scenario (none, light, normal, heavy) and the seed. The workers stop by themselves when the job is done:

```powershell
$env:STRATEGY="S1"; $env:SCENARIO="normal"; $env:SEED="0"; $env:VIEWS="40"; $env:RUN_NAME="my-run"; docker compose up --build
```

**3. Watch it live** at http://127.0.0.1:8100/ and see the result at http://127.0.0.1:8100/status or in `data/logs/my-run/summary.json`.

**4. Stop the cluster:**

```powershell
docker compose down
```

**All experiments** (about 13 hours, the laptop must stay awake). Python 3 on the laptop is enough for the runner:

```powershell
python experiments/run_experiments.py data
```

```powershell
docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r requirements.txt && python ml/predictor/train_predictor.py"
```

```powershell
python experiments/run_experiments.py main
```

```powershell
python experiments/run_experiments.py speedup
```

```powershell
docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r requirements.txt matplotlib && python experiments/analyse.py"
```

Run the tests:

```powershell
docker run --rm -v "C:/dev/shedsafe:/work" -w /work python:3.12-slim sh -c "pip install -q -r requirements.txt pytest httpx && python -m pytest -q tests"
```

---

## 🧗 Difficulties faced

| Problem | Cause | Fix |
|---|---|---|
| The CIFAR-10 download stopped at 0.5% | The original university server hardly responded | Switched to the official copy on Hugging Face; the script checks the image and class counts |
| The first CNN would end near 76–78% | Too small (32 filters) and too few epochs (8) for the 80%+ target | Wider model (48 filters), random crops, one-cycle learning rate, 30 epochs |
| Python on the PC could not run the project's packages | Windows Application Control blocks unsigned programs | Everything runs in Docker containers |
| Each training try reinstalled PyTorch | A fresh container every time | Built one training image with PyTorch installed once |
| Training speed was unknown | CPU only, no GPU | Timed three model sizes first and picked the one that fits in about 2 hours |
| Training slowed to hours per epoch | Other heavy containers on the laptop took the CPU, and the laptop slept | Waited; no other heavy jobs during the experiments |
| The master could not start | Port 8000 was already used by another program | The master uses port 8100 on the laptop |
| The whole job finished in 9 seconds | 10,000 small images are quick to classify | Each image is classified 40 times (shifted, mirrored) and averaged, so a run lasts about 6 minutes |
| Strategy S1 never saved a checkpoint | A 100-image task finished in about 18 s, before the 20 s checkpoint | Tasks of 500 images (about 75 s), so S1 saves 3 to 4 times per task |

---

## 🎯 Scope and limits

| We do | We do not |
|---|---|
| Run 5 worker nodes as Docker containers on one laptop | Use real separate computers |
| Simulate load-shedding, battery drain and outages | Cut real power |
| Predict a worker going offline 30 s (30 simulated minutes) ahead | Predict the master failing (it is assumed to be on UPS) |
| Count lost work from the last heartbeat (up to 2 s old) | Measure lost work exactly at the moment of the cut |
| Classify on the CPU with ONNX Runtime | Use a GPU |
| Check that every image is labelled exactly once | Guarantee the same results on other hardware |

---

## 📚 References

1. Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images*. Technical report, University of Toronto.
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12.
4. Tuli, S., Casale, G. and Jennings, N. R. (2022). PreGAN: Preemptive migration prediction network for proactive fault-tolerant edge computing. *IEEE INFOCOM 2022*.
5. Smith, L. N. and Topin, N. (2019). Super-convergence: Very fast training of neural networks using large learning rates. *SPIE Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications*.
6. Ioffe, S. and Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML 2015*.

---

<div align="center">

**ShedSafe** · Bahria University

</div>
