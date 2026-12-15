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

- 🧩 a **master** splits the job (10,000 CIFAR-10 images) into 100 small tasks and hands them out;
- ⚙️ each of the **5 workers** classifies its images in parallel with **4 processes**;
- 🔌 a **power simulator** switches workers off by load-shedding schedule, battery drain and random outages;
- 🔮 a **random forest** on the master predicts which worker will go offline in the next 30 seconds, and the master **moves that worker's saved progress** to a safer worker in time.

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
| 1 | Job split into tasks, one worker per task | ✅ | 100 tasks of 100 images; tested |
| 1 | Exactly-once check of the labels | ✅ | Counts missing and duplicate images; tested |
| 1 | Master API | ✅ | FastAPI; 9 tests pass, including a full job and bad requests |
| 1 | CNN model for the workers | 🟡 | Training now (30 epochs); see [Results](#-results) |
| 1 | Worker with 4 processes | 🟡 | Written, image builds; full run waits for the model |
| 1 | Docker Compose cluster (master + 5 workers) | 🟡 | Config checked; full run waits for the model |
| 2 | Power simulator (schedules, battery, outages) | ⬜ | |
| 2 | Heartbeats and checkpoints | ⬜ | Heartbeat every 2 s, offline after 3 missed |
| 2 | Strategies S0, S1, S2 | ⬜ | |
| 3 | Failure predictor and strategy S3 | ⬜ | Random forest vs logistic regression |
| 4 | Experiments, dashboard, report | ⬜ | 3 scenarios × 4 strategies × 5 seeds |

**Change from the proposal:** none in scope so far. The CIFAR-10 files come from the official copy on Hugging Face, because the original download server did not respond.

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
    class M done
    class W1,W2,W3,W4,W5 running
    class PS,FP planned
```

Green = done and tested, amber = written, waiting for the full run, grey = planned.

### One task, step by step

```mermaid
sequenceDiagram
    autonumber
    participant W as Worker
    participant P as 4 processes
    participant M as Master
    W->>M: POST /tasks/next
    M-->>W: task 17 = images 1700 to 1799
    W->>P: split the 100 images into 4 chunks
    P-->>W: 100 labels (ONNX Runtime)
    W->>M: POST /tasks/17/result
    M-->>W: accepted (checked: right worker, right count, labels 0 to 9)
```

### The four strategies (Weeks 2 and 3)

| Strategy | What happens when a worker loses power |
|---|---|
| **S0** No recovery state | The whole task starts again on another worker |
| **S1** Periodic checkpoints | Progress is saved every 20 s; the task restarts from the last save |
| **S2** Battery rule | Work is moved when the battery falls below 20% |
| **S3** Predictive migration *(proposed)* | Work is moved when the random forest predicts "offline within 30 s" |

---

## 📈 Results

**The CNN is still training.** The validation accuracy so far (5,000 images held back from the training set):

| Epoch | Validation accuracy |
|:---:|:---:|
| 5 / 30 | 71.0% |
| 10 / 30 | 81.9% |
| 12 / 30 | 85.2% |

> [!NOTE]
> The **test** set (10,000 images) is used **only once**, after training ends, so the final accuracy is not tuned on it. The final test accuracy and the full 5-worker run will be added here when they are measured.

Model: 3 blocks of two 3×3 convolutions (48, 96, 192 filters), batch norm, max pooling, global average pooling. Trained with random crops and flips, label smoothing and a one-cycle learning rate. The pixel normalisation is inside the model, so the workers cannot apply it differently.

---

## 🔌 Master API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Says the master is up |
| `POST` | `/tasks/next` | Gives a worker its next task, or says `wait` or `done` |
| `POST` | `/tasks/{id}/result` | Takes a task's labels; refuses a wrong worker, a wrong count, labels outside 0–9 and a second copy |
| `GET` | `/status` | Progress, time taken, tasks per worker, exactly-once check, accuracy |

When the job ends, the master also writes the summary to `data/logs/run_<time>.json`.

---

## 📁 Files

```text
shedsafe/
├── master/
│   ├── main.py              API: give out tasks, take results, report status
│   ├── scheduler.py         Splits the job into tasks and assigns them
│   └── results.py           Stores labels, checks each image is labelled once
├── worker/
│   ├── worker.py            Asks for a task, classifies it, sends labels back
│   └── classify.py          Classifies images with a pool of 4 processes
├── ml/
│   ├── cnn/train_cnn.py     Trains the CNN and exports it to ONNX
│   └── requirements.txt     Packages for training only
├── tests/
│   ├── test_scheduler.py    Task queue and API tests
│   └── test_exactly_once.py Results check tests
├── document/
│   └── ShedSafe-Proposal.pdf
├── Dockerfile               One image for the master and the workers
├── requirements.txt         Packages for that image
├── docker-compose.yml       Master and 5 workers on one private network
└── data/, ml/cnn/model/     Images, run logs and the trained model (never committed)
```

Files for the power simulator, the failure predictor and the experiments are added in the week they are built.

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

**2. Start the master and the 5 workers.** The workers stop by themselves when the job is done:

```powershell
docker compose up --build
```

**3. See the result** at http://127.0.0.1:8100/status or in `data/logs/<run name>/summary.json`.

**4. Stop the cluster:**

```powershell
docker compose down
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

---

## 🎯 Scope and limits

| We do | We do not |
|---|---|
| Run 5 worker nodes as Docker containers on one laptop | Use real separate computers |
| Simulate load-shedding, battery drain and outages | Cut real power |
| Predict a worker going offline 30 s ahead | Predict the master failing (it is assumed to be on UPS) |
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
