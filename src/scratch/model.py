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
from .layers import Linear, ReLU
from .init import init_zeros, init_normal_small, init_xavier, init_he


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
        # Behavior: activations=None means ReLU after every Linear EXCEPT the last one.
        #           The last Linear outputs raw logits (softmax_cross_entropy applies the softmax).
        # 0: at the TOP of the file, import Linear and ReLU from .layers,
        #    and init_zeros, init_normal_small, init_xavier, init_he from .init
        # 1: loop i over range(len(layer_sizes) - 1): fan_in = layer_sizes[i], fan_out = layer_sizes[i + 1]
        # 2:   make layer = Linear(fan_in, fan_out)   (Linear starts with W = None, b = None)
        # 3:   set layer.W with the init function that matches `init`, shape (fan_in, fan_out):
        #        "zeros" -> init_zeros, "normal" -> init_normal_small, "xavier" -> init_xavier, "he" -> init_he
        #        anything else -> raise ValueError with a clear message
        # 4:   set layer.b = zeros of shape (fan_out,)   (biases always start at 0)
        # 5:   append the Linear to self.layers
        # 6:   if this is NOT the last Linear (i < len(layer_sizes) - 2), also append ReLU()
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            layer = Linear(fan_in, fan_out)

            if init == "zeros":
                layer.W = init_zeros((fan_in, fan_out))
            elif init == "normal":
                layer.W = init_normal_small((fan_in, fan_out))
            elif init == "xavier":
                layer.W = init_xavier((fan_in, fan_out))
            elif init == "he":
                layer.W = init_he((fan_in, fan_out))
            else:
                raise ValueError(f"Unknown initialization method: {init}")

            layer.b = np.zeros(fan_out)
            self.layers.append(layer)

            if i < len(layer_sizes) - 2:
                self.layers.append(ReLU())



    def forward(self, x: np.ndarray) -> np.ndarray:
        # 1: go through self.layers IN ORDER: x = layer.forward(x)
        # 2: return x   (these are the logits, shape (N, last layer size))
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout: np.ndarray):
        # dout is dL/dlogits, from softmax_cross_entropy_backward
        # 1: go through self.layers in REVERSE (reversed(self.layers)): dout = layer.backward(dout)
        #    (each Linear stores its own dW and db along the way)
        # 2: return dout   (dL/dx for the input; not needed for training, but handy for checks)
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def parameters(self):
        """Return a structure of trainable parameters (for optimizers)."""
        # Structure: a dict like {"W0": ..., "b0": ..., "W1": ..., "b1": ...}
        # 1: make an empty dict
        # 2: go through ONLY the Linear layers (isinstance(layer, Linear)), numbering them 0, 1, 2...
        # 3:   store the layer's actual arrays, NO .copy():  d[f"W{i}"] = layer.W,  d[f"b{i}"] = layer.b
        #      (the optimizer's in-place -= must change these exact arrays)
        # 4: return the dict
        params = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Linear):
                params[f"W{i}"] = layer.W
                params[f"b{i}"] = layer.b
        return params

    def grads(self):
        """Return gradients matching parameters() structure."""
        # 1-4: exactly like parameters(), with the SAME keys, but store layer.dW and layer.db
        grads = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Linear):
                grads[f"W{i}"] = layer.dW
                grads[f"b{i}"] = layer.db
        return grads

    def zero_grads(self):
        # 1: for every Linear layer, set layer.dW and layer.db to zeros the same shape as W and b
        #    (np.zeros_like). Clears the GRADIENTS, never the weights.
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.dW = np.zeros_like(layer.W)
                layer.db = np.zeros_like(layer.b)