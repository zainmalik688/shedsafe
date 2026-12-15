"""Collects labels from workers and checks each image is labelled exactly once."""
import numpy as np


class Results:
    def __init__(self, total_images):
        self.labels = np.full(total_images, -1, dtype=np.int64)
        self.counts = np.zeros(total_images, dtype=np.int64)

    def add(self, start, labels):
        end = start + len(labels)
        self.labels[start:end] = labels
        self.counts[start:end] += 1

    def check(self):
        return {
            "labelled": int((self.counts >= 1).sum()),
            "missing": int((self.counts == 0).sum()),
            "duplicates": int((self.counts > 1).sum()),
        }

    def accuracy(self, true_labels):
        return float((self.labels == true_labels).mean())
