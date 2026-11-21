"""Optimizers for NumPy parameters.

You may store state inside optimizer instances (velocity, m, v, t, etc.).
API should work with the parameter/grads structure returned by MLP.
"""
from __future__ import annotations


class SGD:
    """Vanilla stochastic gradient descent: param <- param - lr * grad."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        raise NotImplementedError("SGD.step: update params in-place (or return new ones) using grads.")

    def zero_grad_like(self, params):
        """Optional helper; not required if model handles zeroing."""
        pass


class SGDMomentum:
    """SGD with momentum (classical form). Think: v <- mu*v - lr*grad; param <- param + v (common) OR v <- mu*v + grad; param <- param - lr*v — be consistent and document."""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None  # initialize lazily to match params structure

    def step(self, params, grads):
        raise NotImplementedError("SGDMomentum.step: update with velocity buffer.")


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
        raise NotImplementedError("Adam.step: update with m,v and bias correction (increment t).")
