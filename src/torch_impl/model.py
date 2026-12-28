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
        # Order for each hidden layer: Linear -> BatchNorm (optional) -> activation -> Dropout (optional)
        # The last Linear stands alone and outputs raw logits (nn.CrossEntropyLoss applies the softmax).
        # 1: start an empty Python list called layers
        # 2: loop i over the pairs of sizes, exactly like your NumPy MLP: fan_in, fan_out
        # 3:   make an nn.Linear(fan_in, fan_out)
        # 4:   fill its weight using the scheme named by init (these change the weight in place):
        #        "zeros"  -> nn.init.zeros_
        #        "normal" -> nn.init.normal_, with mean 0 and std 0.01
        #        "xavier" -> nn.init.xavier_normal_
        #        "he"     -> nn.init.kaiming_normal_, with nonlinearity="relu"
        #        anything else -> raise ValueError with a clear message
        # 5:   set its bias to zeros with nn.init.zeros_ (PyTorch's default bias is random, yours was 0)
        # 6:   append the Linear to layers
        # 7:   only if this is NOT the last Linear, append these in order:
        #        a: nn.BatchNorm1d(fan_out), if use_batchnorm is True
        #        b: the activation module named by activation: nn.ReLU, nn.Sigmoid or nn.Tanh
        #           (anything else -> raise ValueError)
        #        c: nn.Dropout(dropout_p), if dropout_p > 0
        # 8: after the loop, store everything as self.net = nn.Sequential(*layers)
        #    (a plain list on self would hide the weights from model.parameters())
        layers = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            linear_layer = nn.Linear(fan_in, fan_out)

            # Initialize weights
            if init == "zeros":
                nn.init.zeros_(linear_layer.weight)
            elif init == "normal":
                nn.init.normal_(linear_layer.weight, mean=0.0, std=0.01)
            elif init == "xavier":
                nn.init.xavier_normal_(linear_layer.weight)
            elif init == "he":
                nn.init.kaiming_normal_(linear_layer.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Unknown initialization scheme: {init}")
            nn.init.zeros_(linear_layer.bias)
            layers.append(linear_layer)
            if i < len(layer_sizes) - 2:  # Not the last layer
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(fan_out))
                if activation == "relu":
                    layers.append(nn.ReLU())
                elif activation == "sigmoid":
                    layers.append(nn.Sigmoid())
                elif activation == "tanh":
                    layers.append(nn.Tanh())
                else:
                    raise ValueError(f"Unknown activation function: {activation}")
                if dropout_p > 0:
                    layers.append(nn.Dropout(dropout_p))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # 1: flatten each image to one row, keeping the batch dimension: (N, 1, 28, 28) -> (N, 784)
        #    (x.flatten(start_dim=1); input that is already (N, 784) is unchanged)
        # 2: run it through self.net and return the logits, shape (N, last layer size)
        # There is no backward to write: autograd does it when you call loss.backward()
        x = x.flatten(start_dim=1)
        return self.net(x)
