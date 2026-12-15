"""Classifies a slice of images in parallel with a pool of worker processes.

With test-time augmentation (views > 1), every image is classified several times,
shifted by up to 4 pixels and mirrored, and the class probabilities are averaged.
This is a standard way to make predictions more stable, and it makes each task
heavier so a run lasts long enough to meet power cuts.
"""
import os
from multiprocessing import Pool

import numpy as np
import onnxruntime as ort

MODEL_PATH = os.environ.get("MODEL_PATH", "/model/cnn.onnx")
# All 81 shifts of up to 4 pixels, smallest first, each used plain and mirrored: at most 162 views.
SHIFTS = sorted(((dy, dx) for dy in range(-4, 5) for dx in range(-4, 5)), key=lambda s: (abs(s[0]) + abs(s[1]), s))
MAX_VIEWS = 2 * len(SHIFTS)
session = None  # one ONNX session per process, created by init_process


def init_process():
    global session
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # parallelism comes from the processes, not threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])


def augmented(images, views):
    """The first `views` shifted or mirrored copies of the images."""
    padded = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    for k in range(views):
        dy, dx = SHIFTS[k // 2]
        copy = padded[:, 4 + dy:36 + dy, 4 + dx:36 + dx]
        yield copy[:, :, ::-1] if k % 2 else copy


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def predict(job):
    images, views = job
    probabilities = sum(softmax(session.run(None, {"pixels": v.astype(np.float32)})[0]) for v in augmented(images, views))
    return probabilities.argmax(axis=1)


def make_pool(processes):
    return Pool(processes, initializer=init_process)


def classify(pool, images, processes, views=1):
    """Split the images into one chunk per process and join the labels in order."""
    if not 1 <= views <= MAX_VIEWS:
        raise ValueError(f"views must be 1 to {MAX_VIEWS}")
    chunks = np.array_split(images, processes)
    return np.concatenate(pool.map(predict, [(chunk, views) for chunk in chunks])).tolist()
