"""MLP model composed from scratch layers.

Design goals:
- Store an ordered list of layers (Linear/ReLU/etc.).
- forward(x) returns logits or activations depending on final layer (document choice).
- backward(dout) backpropagates through layers in reverse order.
- parameters() returns references to trainable params (e.g. list of (W,b) or dicts).
- grads() returns corresponding gradients in the same order/structure.

You decide the exact API surface, but keep it usable by optimizers/tests.
"""
from __future__ import annotations

import numpy as np


class MLP:
    """Multi-layer perceptron built from scratch.layers components.

    Example architecture (flexible): [Linear, ReLU, ..., Linear] for classification logits.
    """

    def __init__(self, layer_sizes, activations=None, init="he"):
        """TODO: construct layers.

        Args:
          layer_sizes: e.g. [784, 256, 10]
          activations: list per hidden transitions, or a strategy; document behavior.
          init: one of {"zeros","normal","xavier","he"} — used when initializing Linear weights.

        Must initialize parameters (W,b) for each Linear layer.
        """
        self.layers = []
        self._init = init
        raise NotImplementedError("MLP.__init__: build layer list and initialize parameters.")

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("MLP.forward: run data through layers, return output (logits).")

    def backward(self, dout: np.ndarray):
        raise NotImplementedError("MLP.backward: backprop through layers in reverse; populate grads.")

    def parameters(self):
        """Return a structure of trainable parameters (for optimizers)."""
        raise NotImplementedError("MLP.parameters: return trainable parameters in a stable order.")

    def grads(self):
        """Return gradients matching parameters() structure."""
        raise NotImplementedError("MLP.grads: return gradients matching parameters() structure.")

    def zero_grads(self):
        raise NotImplementedError("MLP.zero_grads: reset accumulated gradients to zero.")
