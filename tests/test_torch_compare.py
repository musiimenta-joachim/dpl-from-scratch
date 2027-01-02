"""Compare scratch NumPy forward/backward to PyTorch autograd on identical weights/inputs."""
import numpy as np
import pytest
import torch.nn.functional as F
from src.scratch import model
from src.torch_impl.model import TorchMLP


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

    # Goal: same weights + same input -> same logits, same loss, same gradients (within 1e-6).
    # Both models number their Linear layers 0 and 2 (1 is the ReLU): "W0"/"W2" match net[0]/net[2].
    #
    # Build the two models
    # 1: at the TOP of the file, import TorchMLP from src.torch_impl.model
    # 2: make the NumPy model from layer_sizes

    # 3: make the PyTorch model from layer_sizes, then call .double() on it (float64, like NumPy)
    #
    # Give them the same weights
    # 4: get the NumPy weights with parameters()
    # 5: inside "with torch.no_grad():", loop i over 0 and 2:
    # 6:   copy W{i} into net[i].weight with .copy_(...). Use torch.from_numpy, and transpose W first:
    #      NumPy stores (in, out), PyTorch stores (out, in)
    # 7:   copy b{i} into net[i].bias the same way (no transpose, it is 1-D)
    #
    # Run the NumPy side
    # 8: forward x_np to get the logits, then softmax_cross_entropy to get the loss and cache
    # 9: softmax_cross_entropy_backward(cache) gives dlogits; pass it to the model's backward
    # 10: get the gradients with grads()
    #
    # Run the PyTorch side
    # 11: turn x_np and y_np into tensors with torch.from_numpy
    # 12: forward to get the logits, loss from torch.nn.functional.cross_entropy, then loss.backward()
    #
    # Compare, each with np.testing.assert_allclose(numpy_value, torch_value, rtol=0, atol=1e-6)
    # 13: the logits (.detach().numpy() turns a tensor that autograd tracks into an array)
    # 14: the loss (.item() gives a plain number)
    # 15: loop i over 0 and 2: W{i}'s gradient against net[i].weight.grad (transpose this one back),
    #     and b{i}'s gradient against net[i].bias.grad (.grad only needs .numpy())
    # 16: delete the raise below. It stays until then so an unfinished test can't pass.

    numpy_model = NumpyMLP(layer_sizes)
    torch_model = TorchMLP(layer_sizes).double()

    numpy_parameters = numpy_model.parameters()
    with torch.no_grad():
        for i in (0, 2):
            torch_model.net[i].weight.copy_(torch.from_numpy(numpy_parameters[f"W{i}"].T))
            torch_model.net[i].bias.copy_(torch.from_numpy(numpy_parameters[f"b{i}"]))

    logits_np = numpy_model.forward(x_np)
    loss_np, cache = softmax_cross_entropy(logits_np, y_np)
    dlogits_np = softmax_cross_entropy_backward(cache)
    numpy_model.backward(dlogits_np)
    numpy_gradients = numpy_model.grads()

    x_torch = torch.from_numpy(x_np)
    y_torch = torch.from_numpy(y_np)
    logits_torch = torch_model(x_torch)
    loss_torch = F.cross_entropy(logits_torch, y_torch)
    loss_torch.backward()

    np.testing.assert_allclose(logits_np, logits_torch.detach().numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(loss_np, loss_torch.item(), rtol=0, atol=1e-6)

    for i in (0, 2):
        np.testing.assert_allclose(
            numpy_gradients[f"W{i}"],
            torch_model.net[i].weight.grad.detach().numpy().T,
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            numpy_gradients[f"b{i}"],
            torch_model.net[i].bias.grad.detach().numpy(),
            rtol=0,
            atol=1e-6,
        )
