"""Finite-difference gradient checking utilities.

Goal: verify analytic gradients from backward() against numeric gradients.
Use float64 and a small epsilon (e.g. 1e-5), compare with relative/absolute tolerance.
"""
from __future__ import annotations

import numpy as np


def numeric_grad(f, x, eps=1e-5):
    """Compute numeric gradient of scalar f(x) w.r.t. x (same shape as x).

    Common approaches: central difference (f(x+eps)-f(x-eps))/(2*eps) is better.
    """
    raise NotImplementedError("numeric_grad: central difference gradient for scalar output f.")


def grad_check(fn, x, analytic_grad, eps=1e-5, rtol=1e-4, atol=1e-6):
    """Compare analytic_grad to numeric gradient of fn.

    Args:
      fn: callable x -> scalar loss
      x: np.ndarray (will be copied/perturbed)
      analytic_grad: gradient from your backward, same shape as x
      eps, rtol, atol: tolerances (tune; tests may expect ~1e-5 style checks)

    Returns:
      True if close, else raises AssertionError or returns False (document behavior).
    """
    raise NotImplementedError("grad_check: compare numeric vs analytic gradients.")
