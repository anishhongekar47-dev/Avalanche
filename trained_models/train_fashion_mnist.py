# Grayscale clothing classifier.
import numpy as np
import mnist
from pathlib import Path
from tempfile import gettempdir

from avalanche.tensor import Tensor
from avalanche.nn import Conv2D, Flatten, Linear, MaxPool2d, ReLU, Sequential
from avalanche.optim import Adam

cache = Path(gettempdir()) / "avalanche-fashion-mnist"
cache.mkdir(exist_ok=True)
mnist.temporary_dir = lambda: str(cache)
mnist.datasets_url = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"

train_images = mnist.train_images()[:, None, :, :].astype(np.float32) / 255.0
train_labels = mnist.train_labels()
test_images = mnist.test_images()[:, None, :, :].astype(np.float32) / 255.0
test_labels = mnist.test_labels()

np.random.seed(42)
model = Sequential(
    Conv2D(1,16,3,padding=1),
    ReLU(),
    MaxPool2d(2,2),
    Conv2D(16,32,3,padding=1),
    ReLU(),
    MaxPool2d(2,2),
    Flatten(),
    Linear(32*7*7,64,he_init=True),
    ReLU(),
    Linear(64,10),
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

    for i in range(0,len(indices),batch_size):
        batch_indices = indices[i:i+batch_size]
        images = train_images[batch_indices]
        # A horizontal flip keeps the clothing label the same.
        flip = rng.random(len(images)) < 0.5
        images[flip] = images[flip,:,:,::-1]
        x = Tensor(images)
        y = train_labels[batch_indices]

        optimizer.zero_grad()
        loss = model(x).cross_entropy(y)
        loss.backward()
        optimizer.step()
        total_loss += loss.data.item() * len(y)

    print(f"Epoch {epoch+1}/{epochs}: loss {total_loss/len(indices):.4f}",flush=True)

correct = 0
for i in range(0,len(test_images),batch_size):
    logits = model(Tensor(test_images[i:i+batch_size]))
    predictions = logits.data.argmax(axis=1)
    correct += np.sum(predictions == test_labels[i:i+batch_size])

print(f"Test accuracy: {correct/len(test_labels):.2%} ({correct}/{len(test_labels)})")
