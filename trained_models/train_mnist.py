# Handwritten digit classifier.
import numpy as np
import mnist

from avalanche.tensor import Tensor
from avalanche.nn import Linear, ReLU, Sequential
from avalanche.optim import Adam

mnist.datasets_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"

X_train = mnist.train_images()
X_train = X_train.reshape(X_train.shape[0], -1) / 255.0
y_train = mnist.train_labels()

X_test = mnist.test_images()
X_test = X_test.reshape(X_test.shape[0], -1) / 255.0
y_test = mnist.test_labels()

np.random.seed(42)
model = Sequential(
    Linear(784,128,he_init=True),
    ReLU(),
    Linear(128,64,he_init=True),
    ReLU(),
    Linear(64,10),
)

optimizer = Adam(model.parameters())

epochs = 15
batch_size = 128
rng = np.random.default_rng(43)
for epo in range(epochs):
    indices = rng.permutation(X_train.shape[0]) # decided to add this to improve
    if epo >= 10:
        optimizer.lr = 0.0003
    for i in range(0,X_train.shape[0],batch_size):
        batch_indices = indices[i:i+batch_size]
        X_batch = Tensor(X_train[batch_indices],requires_grad=False)
        Y_batch = y_train[batch_indices]

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = logits.cross_entropy(Y_batch)
        loss.backward()
        optimizer.step()

logits = model(Tensor(X_test,requires_grad=False))
predictions = np.argmax(logits.data,axis=1)
accuracy = np.mean(predictions == y_test)
print(f"Test accuracy: {accuracy:.2%}")
