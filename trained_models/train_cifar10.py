# RGB image classifier.
import tarfile
from pathlib import Path
from tempfile import gettempdir
from urllib.request import urlretrieve

import numpy as np

from avalanche.tensor import Tensor
from avalanche.nn import Conv2D, Flatten, Linear, MaxPool2d, ReLU, Sequential
from avalanche.optim import Adam


cache = Path(gettempdir()) / "avalanche-cifar10"
cache.mkdir(exist_ok=True)
archive = cache / "cifar-10-binary.tar.gz"
if not archive.exists():
    print("Downloading CIFAR-10...", flush=True)
    download = archive.with_suffix(".part")
    urlretrieve("https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz", download)
    download.replace(archive)

names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
batches = []
with tarfile.open(archive, "r:gz") as data:
    for name in names:
        with data.extractfile(f"cifar-10-batches-bin/{name}.bin") as file:
            batches.append(np.frombuffer(file.read(), dtype=np.uint8).reshape(10000, 3073))

train = np.concatenate(batches[:5])
test = batches[5]
# Each row has one label followed by three color grids.
train_images = train[:, 1:].reshape(-1, 3, 32, 32)
test_images = test[:, 1:].reshape(-1, 3, 32, 32)
train_labels = train[:, 0]
test_labels = test[:, 0]

np.random.seed(42)
model = Sequential(
    Conv2D(3, 16, 3, padding=1),
    ReLU(),
    MaxPool2d(2, 2),
    Conv2D(16, 32, 3, padding=1),
    ReLU(),
    MaxPool2d(2, 2),
    Flatten(),
    Linear(32 * 8 * 8, 64, he_init=True),
    ReLU(),
    Linear(64, 10),
)
optimizer = Adam(model.parameters())

epochs = 15
batch_size = 128
rng = np.random.default_rng(43)
for epoch in range(epochs):
    if epoch >= 10:
        optimizer.lr = 0.0003
    indices = rng.permutation(len(train_images))
    total_loss = 0.0

    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        images = train_images[batch_indices].astype(np.float32) / 255.0
        flip = rng.random(len(images)) < 0.5
        images[flip] = images[flip, :, :, ::-1]
        x = Tensor(images)
        y = train_labels[batch_indices]

        optimizer.zero_grad()
        loss = model(x).cross_entropy(y)
        loss.backward()
        optimizer.step()
        total_loss += loss.data.item() * len(y)

    print(f"Epoch {epoch+1}/{epochs}: loss {total_loss/len(indices):.4f}", flush=True)

correct = 0
for i in range(0, len(test_images), batch_size):
    images = test_images[i:i+batch_size].astype(np.float32) / 255.0
    predictions = model(Tensor(images)).data.argmax(axis=1)
    correct += np.sum(predictions == test_labels[i:i+batch_size])

print(f"Test accuracy: {correct/len(test_labels):.2%} ({correct}/{len(test_labels)})", flush=True)
