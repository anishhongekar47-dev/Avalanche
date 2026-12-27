import numpy as np
from avalanche.conv import conv2d_naive, conv2d_im2col, im2col
from avalanche.nn import Conv2D, Flatten, MaxPool2d
from avalanche.tensor import Tensor


def test_naive_convolution():
    image = np.arange(1, 10).reshape(3, 3)
    kernel = np.eye(2)
    np.testing.assert_allclose(conv2d_naive(image, kernel), [[6, 8], [12, 14]])


def test_convolution_stride():
    image = np.arange(1, 17).reshape(4, 4)
    kernel = np.ones((2, 2))
    np.testing.assert_allclose(conv2d_naive(image, kernel, stride=2), [[14, 22], [46, 54]])


def test_convolution_padding_and_stride():
    image = np.arange(1, 17).reshape(4, 4)
    kernel = np.ones((2, 2))
    expected = [[1, 5, 4], [14, 34, 20], [13, 29, 16]]
    np.testing.assert_allclose(conv2d_naive(image, kernel, stride=2, padding=1), expected)


def test_multichannel_convolution():
    image = np.stack([np.arange(1, 10).reshape(3, 3), np.ones((3, 3))])
    kernel = np.stack([np.eye(2), np.full((2, 2), 2)])
    np.testing.assert_allclose(conv2d_naive(image, kernel), [[14, 16], [20, 22]])


def test_im2col_convolution():
    image = np.arange(1, 25).reshape(4, 6)
    kernel = np.arange(1, 7).reshape(2, 3)
    for stride, padding in [(1, 0), (2, 0), (1, 1), (2, 1), (3, 2)]:
        expected = conv2d_naive(image, kernel, stride, padding)
        np.testing.assert_allclose(conv2d_im2col(image, kernel, stride, padding), expected)


def test_batched_im2col():
    images = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
    padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)))
    expected = [
        image[:, i:i+2, j:j+3].flatten()
        for image in padded
        for i in range(0, padded.shape[2]-1, 2)
        for j in range(0, padded.shape[3]-2, 2)
    ]
    np.testing.assert_array_equal(im2col(images, 2, 3, stride=2, padding=1), expected)
    np.testing.assert_array_equal(im2col(images[0], 2, 3, 2, 1), expected[:9])


def test_batched_convolution_with_multiple_filters():
    images = np.arange(2 * 3 * 5 * 8).reshape(2, 3, 5, 8)
    kernels = np.arange(4 * 3 * 2 * 3).reshape(4, 3, 2, 3) - 30
    expected = [
        [conv2d_naive(image, kernel, 2, 1) for kernel in kernels]
        for image in images
    ]
    np.testing.assert_allclose(conv2d_im2col(images, kernels, 2, 1), expected)


def test_convolution_backward_adds_overlapping_gradients():
    image = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    kernel = Tensor([[1, 2], [3, 4]], requires_grad=True)
    (image.conv2d(kernel) * [[2, 3]]).sum().backward()
    np.testing.assert_allclose(image.grad, [[2, 7, 6], [6, 17, 12]])
    np.testing.assert_allclose(kernel.grad, [[8, 13], [23, 28]])


def test_conv2d_layer_gradients():
    rng = np.random.default_rng(42)
    image = Tensor(rng.normal(size=(2, 2, 4, 5)), requires_grad=True)
    layer = Conv2D(2, 3, (2, 3), stride=2, padding=1)
    layer.weight.data[:] = rng.normal(size=layer.weight.shape)
    layer.bias.data[:] = rng.normal(size=layer.bias.shape)
    result = layer(image)
    upstream = rng.normal(size=result.shape).astype(np.float32)
    (result * upstream).sum().backward()

    def reference(images, kernels, bias):
        return np.array([
            [conv2d_naive(x, k, stride=2, padding=1) for k in kernels]
            for x in images
        ]) + bias

    inputs = [image, layer.weight, layer.bias]
    values = [t.data.astype(np.float64) for t in inputs]
    np.testing.assert_allclose(result.data, reference(*values), atol=1e-6)
    for i, tensor in enumerate(inputs):
        direction = rng.normal(size=tensor.shape)
        plus, minus = values.copy(), values.copy()
        eps = 1e-3
        plus[i] = values[i] + eps * direction
        minus[i] = values[i] - eps * direction
        numerical = np.sum((reference(*plus) - reference(*minus)) * upstream) / (2 * eps)
        np.testing.assert_allclose(np.sum(tensor.grad * direction), numerical, rtol=1e-5, atol=1e-5)


def test_pool_and_flatten_backward():
    image = Tensor([[[[0, 0, 0, 0], [0, 9, 0, 8], [0, 0, 0, 0]]]], requires_grad=True)
    pooled = MaxPool2d(2, 1)(image)
    flat = Flatten()(pooled)
    np.testing.assert_array_equal(flat.data, [[9, 9, 8, 9, 9, 8]])
    (flat * [[1, 2, 3, 4, 5, 6]]).sum().backward()
    np.testing.assert_array_equal(image.grad, [[[[0, 0, 0, 0], [0, 12, 0, 9], [0, 0, 0, 0]]]])
