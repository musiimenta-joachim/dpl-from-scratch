"""Compare scratch NumPy forward/backward to PyTorch autograd on identical weights/inputs."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.scratch.model import MLP as NumpyMLP
from src.scratch.losses import softmax_cross_entropy, softmax_cross_entropy_backward


def test_forward_backward_match_torch():
    np.random.seed(0)
    torch.manual_seed(0)

    # Build small network; you must ensure weight init/copy is done identically.
    layer_sizes = [5, 4, 3]
    x_np = np.random.randn(7, 5).astype(np.float64)
    y_np = np.random.randint(0, 3, size=(7,)).astype(np.int64)

    # TODO: construct numpy model, copy weights into torch model with same values
    # Then compare forward outputs and gradients (dW/db or grads) within tol ~1e-6.
    raise NotImplementedError("Implement comparison after Part A and Part B are done.")
