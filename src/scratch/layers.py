"""Layers for a NumPy MLP (from scratch).

All layers implement:
- forward(x): compute output, cache what backward() needs
- backward(dout): compute gradients w.r.t. inputs/params, return dinput

Conventions:
- x shapes are documented per layer (batch-first unless stated).
- Cache only what is required for gradients (think: what do you need?).
- dtypes: use float64 for grad checks where noted; otherwise float32/float64 consistently.

Do NOT implement the math here yet. Raise NotImplementedError.
"""
from __future__ import annotations

import numpy as np


class Linear:
    """Fully connected layer: y = x @ W + b.

    Shapes:
      x: (N, D_in)
      W: (D_in, D_out)
      b: (D_out,)  (broadcast over batch)
      y: (N, D_out)

    Cache for backward (suggested): x, W (and anything else you need).
    Gradients to produce:
      dW has shape (D_in, D_out)
      db has shape (D_out,)
      return dX with shape (N, D_in)

    Hint (think, do not copy code): d/dW comes from outer products accumulated over batch;
    db is sum over batch of dout; dX is dout @ W.T.
    """

    def __init__(self, in_features: int, out_features: int):
        self.in_features = in_features
        self.out_features = out_features
        self.W = None
        self.b = None
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Linear.forward: compute y = x@W + b, cache x (and W if helpful) for backward."
        )

    def backward(self, dout: np.ndarray):
        raise NotImplementedError(
            "Linear.backward: return dX (N,D_in); set/update grads for W,b (store on self.dW,self.db)."
        )


class ReLU:
    """Elementwise ReLU: y_i = max(0, x_i).

    Shapes: x and y same shape, e.g. (N, D).

    Cache: mask of where x > 0 (or x itself) — choose carefully.

    Backward: dX = dout * (x > 0) in effect; be precise with dtype/boolean broadcasting.
    """

    def __init__(self):
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ReLU.forward: apply max(0,x), cache for backward.")

    def backward(self, dout: np.ndarray):
        raise NotImplementedError("ReLU.backward: gate dout by the forward mask/condition.")


class Sigmoid:
    """Elementwise sigmoid: y = 1 / (1 + exp(-x)).

    Shapes: x,y same shape.

    Cache: y (output) is often convenient for backward: d/dx sigmoid(x)=y*(1-y).

    Backward: dX = dout * y * (1-y).
    """

    def __init__(self):
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Sigmoid.forward: compute sigmoid, cache y for backward.")

    def backward(self, dout: np.ndarray):
        raise NotImplementedError("Sigmoid.backward: use cached y to compute dX.")


class Tanh:
    """Elementwise tanh.

    Shapes: x,y same shape.

    Cache: y = tanh(x) recommended (d/dx tanh = 1 - y^2).

    Backward: dX = dout * (1 - y**2).
    """

    def __init__(self):
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Tanh.forward: compute tanh, cache y for backward.")

    def backward(self, dout: np.ndarray):
        raise NotImplementedError("Tanh.backward: use cached y to compute dX.")


class Softmax:
    """Softmax over the last dimension (class scores -> probabilities).

    Shapes: x, y shape (N, C).

    Numerical stability: subtract max over C per row before exp (log-sum-exp idea context).

    Cache: y = softmax(x) is typical.

    Note: if you pair Softmax with cross-entropy, the combined gradient is simpler
    (see losses). If used alone, backward takes dout from upstream loss/gradient.
    Think carefully about the Jacobian if implementing general backward; for this
    course you may be expected to use the fused softmax+CE gradient in practice—
    but this class must still define forward() and backward() with clear TODO behavior.
    """

    def __init__(self):
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Softmax.forward: stable softmax along axis=1, cache probabilities y."
        )

    def backward(self, dout: np.ndarray):
        raise NotImplementedError(
            "Softmax.backward: implement gradient through softmax (or document/raise with guidance)."
        )
