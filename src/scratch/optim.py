"""Optimizers for NumPy parameters.

You may store state inside optimizer instances (velocity, m, v, t, etc.).
API should work with the parameter/grads structure returned by MLP.
"""
from __future__ import annotations

import numpy as np


class SGD:
    """Vanilla stochastic gradient descent: param <- param - lr * grad."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        # params and grads are dicts with the same keys, e.g. {"W": array, "b": array}
        # 1: loop over every key in params
        # 2:   update IN PLACE with -=, so the model's own array changes:
        #        params[key] -= self.lr * grads[key]
        for key in params:
            params[key] -= self.lr * grads[key]



    def zero_grad_like(self, params):
        """Optional helper; not required if model handles zeroing."""
        for key in params:
            params[key].fill(0.0)  # in place, like step()



class SGDMomentum:
    """SGD with momentum (classical form). Think: v <- mu*v - lr*grad; param <- param + v (common) OR v <- mu*v + grad; param <- param - lr*v — be consistent and document."""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None  # initialize lazily to match params structure

    def step(self, params, grads):
        # Convention (same as PyTorch): v <- momentum*v + grad;  param <- param - lr*v
        # 1: on the FIRST call (self.v is None), make self.v a dict with a zeros array per key,
        #    same shape as each param (np.zeros_like) -- you'll need `import numpy as np` at the top
        # 2: loop over every key:
        # 3:   self.v[key] = self.momentum * self.v[key] + grads[key]
        # 4:   params[key] -= self.lr * self.v[key]   (in place, like SGD)
        if self.v is None:
            self.v = {key: np.zeros_like(param) for key, param in params.items()}
        for key in params:
            self.v[key] = self.momentum * self.v[key] + grads[key]
            params[key] -= self.lr * self.v[key]


class Adam:
    """Adam optimizer with bias correction.

    Key ideas (implement carefully):
      m <- beta1*m + (1-beta1)*g
      v <- beta2*v + (1-beta2)*(g*g)
      m_hat <- m / (1-beta1^t)
      v_hat <- v / (1-beta2^t)
      param <- param - lr * m_hat / (sqrt(v_hat) + eps)
    Maintain time step t appropriately.
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        # 1: on the FIRST call (self.m is None), make self.m and self.v dicts of zeros, one array per key
        # 2: increment self.t by 1 ONCE per step (not once per key) -- do it before the loop
        # 3: loop over every key, with g = grads[key]:
        # 4:   self.m[key] = beta1 * m + (1 - beta1) * g          (running mean of the gradient)
        # 5:   self.v[key] = beta2 * v + (1 - beta2) * g * g      (running mean of the squared gradient)
        # 6:   m_hat = m / (1 - beta1 ** t);  v_hat = v / (1 - beta2 ** t)   (bias correction)
        # 7:   params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)  (in place)
        if self.m is None or self.v is None:
            self.m = {key: np.zeros_like(param) for key, param in params.items()}
            self.v = {key: np.zeros_like(param) for key, param in params.items()}
        self.t += 1
        for key in params:
            g = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (g * g)
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
