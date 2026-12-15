"""Train the small CNN used by the workers and export it to ONNX (run once).

Also saves the CIFAR-10 test set as NumPy files, which the workers classify.
Preprocessing (raw pixels to normalised values) is inside the model, so the
workers only pass raw pixels and cannot apply it differently.

5,000 training images are held out for validation. The test set is used
only once, after training, so the reported test accuracy is not tuned on it.
"""
import io
import os
import time
import urllib.request

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn

# Official CIFAR-10 copy published by the University of Toronto group on Hugging Face
# (the original cs.toronto.edu download was unavailable when this was written).
SOURCE = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{}-00000-of-00001.parquet"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data", "cifar10")
MODEL_PATH = os.path.join(ROOT, "ml", "cnn", "model", "cnn.onnx")
WIDTH = 48  # filters in the first block; 48/96/192 overall
EPOCHS = 30
BATCH = 256
MAX_LR = 0.1
VAL_SIZE = 5000
MEAN = [125.3, 123.0, 113.9]  # CIFAR-10 channel means (0-255 scale)
STD = [63.0, 62.1, 66.7]


class SmallCNN(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * width, 10))

    def forward(self, x):
        # x: float32 pixels 0-255, shape (N, 32, 32, 3)
        x = x.permute(0, 3, 1, 2)
        x = (x - self.mean) / self.std
        return self.head(self.features(x))


def load_split(split, expected):
    """Download one split once and return uint8 images (N, 32, 32, 3) and labels."""
    path = os.path.join(DATA_DIR, "raw", f"{split}.parquet")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(SOURCE.format(split), path)
    table = pq.read_table(path).to_pydict()
    images = np.stack([np.array(Image.open(io.BytesIO(item["bytes"])).convert("RGB")) for item in table["img"]])
    labels = np.array(table["label"], dtype=np.int64)
    counts = np.bincount(labels, minlength=10)
    if images.shape != (expected, 32, 32, 3) or len(counts) != 10 or (counts != expected // 10).any():
        raise RuntimeError(f"Unexpected {split} split: {images.shape}, class counts {counts.tolist()}")
    return images, labels


def augment(batch):
    """Random 32x32 crop from a 4-pixel padded image, plus a random horizontal flip."""
    padded = nn.functional.pad(batch.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    out = torch.empty_like(batch)
    offsets = torch.randint(0, 9, (len(batch), 2))
    for i, (dy, dx) in enumerate(offsets.tolist()):
        out[i] = padded[i, dy:dy + 32, dx:dx + 32]
    flip = torch.rand(len(batch)) < 0.5
    out[flip] = out[flip].flip(2)
    return out


def accuracy(model, images, labels):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), 1000):
            logits = model(images[start:start + 1000])
            correct += int((logits.argmax(1) == labels[start:start + 1000]).sum())
    return correct / len(images)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    train_images, train_labels = load_split("train", 50000)
    test_images, test_labels = load_split("test", 10000)
    np.save(os.path.join(DATA_DIR, "test_images.npy"), test_images)
    np.save(os.path.join(DATA_DIR, "test_labels.npy"), test_labels)

    order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(0))
    val_idx, fit_idx = order[:VAL_SIZE], order[VAL_SIZE:]
    x_all = torch.tensor(train_images, dtype=torch.float32)
    y_all = torch.tensor(train_labels)
    x_fit, y_fit = x_all[fit_idx], y_all[fit_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    print(f"Data ready: {len(x_fit)} training, {len(x_val)} validation, {len(test_images)} test images", flush=True)

    model = SmallCNN()
    steps_per_epoch = (len(x_fit) + BATCH - 1) // BATCH
    optimiser = torch.optim.SGD(model.parameters(), lr=MAX_LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, MAX_LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(EPOCHS):
        started = time.time()
        model.train()
        shuffle = torch.randperm(len(x_fit))
        for start in range(0, len(shuffle), BATCH):
            idx = shuffle[start:start + BATCH]
            optimiser.zero_grad()
            loss = loss_fn(model(augment(x_fit[idx])), y_fit[idx])
            loss.backward()
            optimiser.step()
            schedule.step()
        val_acc = accuracy(model, x_val, y_val)
        print(f"epoch {epoch + 1}/{EPOCHS}: loss {loss.item():.3f}, validation accuracy {val_acc:.4f}, "
              f"{time.time() - started:.0f}s", flush=True)

    test_acc = accuracy(model, torch.tensor(test_images, dtype=torch.float32), torch.tensor(test_labels))
    print(f"Final test accuracy (PyTorch) {test_acc:.4f}", flush=True)

    model.eval()
    torch.onnx.export(
        model, x_val[:1], MODEL_PATH, input_names=["pixels"], output_names=["logits"],
        dynamic_axes={"pixels": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
    )
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    onnx_logits = session.run(None, {"pixels": test_images.astype(np.float32)})[0]
    onnx_acc = float((onnx_logits.argmax(1) == test_labels).mean())
    print(f"ONNX test accuracy {onnx_acc:.4f}")
    print(f"Saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH)} bytes)")


if __name__ == "__main__":
    main()
