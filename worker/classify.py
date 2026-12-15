"""Classifies a slice of images in parallel with a pool of worker processes."""
import os
from multiprocessing import Pool

import numpy as np
import onnxruntime as ort

MODEL_PATH = os.environ.get("MODEL_PATH", "/model/cnn.onnx")
session = None  # one ONNX session per process, created by init_process


def init_process():
    global session
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # parallelism comes from the processes, not threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])


def predict(images):
    logits = session.run(None, {"pixels": images.astype(np.float32)})[0]
    return logits.argmax(axis=1)


def make_pool(processes):
    return Pool(processes, initializer=init_process)


def classify(pool, images, processes):
    """Split the images into one chunk per process and join the labels in order."""
    chunks = np.array_split(images, processes)
    return np.concatenate(pool.map(predict, chunks)).tolist()
