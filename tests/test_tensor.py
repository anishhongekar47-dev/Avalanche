import numpy as np
from avalanche.tensor import Tensor


# 1. Tensor creation

def test_scalar():
    a = Tensor(5)
    assert a.shape == ()
    assert a.ndim == 0
    assert a.data == 5


def test_vector():
    a = Tensor([1, 2, 3])
    assert a.shape == (3,)
    assert a.ndim == 1
    assert a.size == 3


def test_matrix():
    a = Tensor([[1, 2], [3, 4]])
    assert a.shape == (2, 2)
    assert a.ndim == 2
    assert a.size == 4


def test_numpy_input():
    a = Tensor(np.array([1, 2, 3]))
    np.testing.assert_allclose(a.data, [1, 2, 3])


def test_dtype():
    a = Tensor([1, 2, 3])
    assert a.data.dtype == np.float32


# 2. Arithmetic operations

def test_addition():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    c = a + b

    assert isinstance(c, Tensor)
    np.testing.assert_allclose(c.data, [5, 7, 9])


def test_subtraction():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    np.testing.assert_allclose((a - b).data, [-3, -3, -3])


def test_multiplication():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    np.testing.assert_allclose((a * b).data, [4, 10, 18])


def test_division():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    np.testing.assert_allclose((a / b).data, [0.25, 0.4, 0.5])


def test_power():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((a ** 2).data, [1, 4, 9])


def test_negation():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((-a).data, [-1, -2, -3])


def test_matmul():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])

    np.testing.assert_allclose(
        (a @ b).data,
        [[19, 22], [43, 50]]
    )


# 3. Scalar operations

def test_scalar_addition():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((a + 5).data, [6, 7, 8])


def test_scalar_subtraction():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((a - 5).data, [-4, -3, -2])


def test_scalar_multiplication():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((a * 5).data, [5, 10, 15])


def test_scalar_division():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((a / 2).data, [0.5, 1, 1.5])


# 4. Reflected operations

def test_reflected_addition():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((5 + a).data, [6, 7, 8])


def test_reflected_subtraction():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((5 - a).data, [4, 3, 2])


def test_reflected_multiplication():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((5 * a).data, [5, 10, 15])


def test_reflected_division():
    a = Tensor([1, 2, 3])
    np.testing.assert_allclose((5 / a).data, [5, 2.5, 5/3])


# 5. Broadcasting

def test_broadcasting():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    b = Tensor([10, 20, 30])

    np.testing.assert_allclose(
        (a + b).data,
        [[11, 22, 33], [14, 25, 36]]
    )


# 6. Chained operations

def test_chained_operations():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    c = (a + b) * a

    assert isinstance(c, Tensor)
    np.testing.assert_allclose(c.data, [5, 14, 27])


# 7. Operations should not modify original tensors

def test_no_mutation():
    a = Tensor([1, 2, 3])
    b = a + 5

    assert a is not b
    np.testing.assert_allclose(a.data, [1, 2, 3])
    np.testing.assert_allclose(b.data, [6, 7, 8])
