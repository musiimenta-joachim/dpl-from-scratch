"""PyTorch MLP for comparison and experiments."""
from __future__ import annotations

import torch
import torch.nn as nn


class TorchMLP(nn.Module):
    """Configurable MLP.

    Args:
      layer_sizes: e.g. [784, 256, 10]
      activation: name/string, e.g. "relu","sigmoid","tanh"
      init: initialization scheme name (document mapping)
      use_batchnorm: insert BatchNorm1d between Linear and activation (typical choice) — document.
      dropout_p: if > 0, add Dropout after activation (typical) — document.

    TODO: implement __init__ and forward.
    """

    def __init__(
        self,
        layer_sizes,
        activation="relu",
        init="he",
        use_batchnorm=False,
        dropout_p=0.0,
    ):
        super().__init__()
        raise NotImplementedError("TorchMLP.__init__: build layers per config.")

    def forward(self, x):
        raise NotImplementedError("TorchMLP.forward: forward pass.")
