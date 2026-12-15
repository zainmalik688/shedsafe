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
