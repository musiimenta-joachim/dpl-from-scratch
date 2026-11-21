"""Tests for NumPy scratch implementation. These should FAIL until you implement the TODOs."""
import numpy as np
import pytest

from src.scratch.layers import Linear, ReLU
from src.scratch.losses import mse_loss, mse_backward
from src.scratch.gradcheck import grad_check
from src.scratch.optim import SGD


def test_linear_shapes():
    np.random.seed(0)
    layer = Linear(4, 3)
    layer.W = np.random.randn(4, 3).astype(np.float64)
    layer.b = np.random.randn(3).astype(np.float64)
    x = np.random.randn(5, 4).astype(np.float64)
    y = layer.forward(x)
    assert y.shape == (5, 3)
    dout = np.random.randn(*y.shape).astype(np.float64)
    dx = layer.backward(dout)
    assert dx.shape == (5, 4)
    assert hasattr(layer, "dW") and layer.dW.shape == (4, 3)
    assert hasattr(layer, "db") and layer.db.shape == (3,)


def test_mse_gradcheck():
    np.random.seed(2)
    pred = np.random.randn(4, 3).astype(np.float64)
    target = np.random.randn(4, 3).astype(np.float64)

    def fn(p):
        loss, _cache = mse_loss(p.copy(), target)
        return loss

    loss, cache = mse_loss(pred, target)
    dpred = mse_backward(cache)
    # grad_check should pass when implemented
    assert grad_check(fn, pred, dpred, eps=1e-5, rtol=1e-4, atol=1e-6) is True


def test_overfit_small_batch():
    """Overfit a 32-sample batch to near-zero loss (toy)."""
    np.random.seed(42)
    # Tiny MLP: 10 -> 8 -> 2, trained on 32 samples
    from src.scratch.model import MLP
    from src.scratch.losses import softmax_cross_entropy, softmax_cross_entropy_backward

    X = np.random.randn(32, 10).astype(np.float64)
    y = np.random.randint(0, 2, size=(32,)).astype(np.int64)

    model = MLP([10, 8, 2], init="he")
    opt = SGD(lr=0.1)
    last_loss = None
    for _ in range(200):
        logits = model.forward(X)
        loss, cache = softmax_cross_entropy(logits, y)
        last_loss = loss
        dlogits = softmax_cross_entropy_backward(cache)
        model.backward(dlogits)
        params = model.parameters()
        grads = model.grads()
        opt.step(params, grads)
        model.zero_grads()
    assert last_loss is not None
    assert last_loss < 0.1  # near-zero in practice after overfitting toy set


def test_sgd_two_param_hand_computed():
    """Optimizer update correctness on a hand-computed 2-parameter example."""
    # Simple case: param = [w, b], grad = [1.0, 2.0], lr=0.1
    # SGD: param <- param - lr*grad => [0.9, 0.8] if start [1,1]
    opt = SGD(lr=0.1)
    params = {"W": np.array([[1.0, 1.0]], dtype=np.float64)}  # shape (1,2) for demo
    grads = {"W": np.array([[1.0, 2.0]], dtype=np.float64)}
    opt.step(params, grads)
    assert np.allclose(params["W"], np.array([[0.9, 0.8]], dtype=np.float64))
