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
    # 1: make grad = an array of zeros with the same shape as x (float64)
    # 2: loop over EVERY index of x, whatever its shape: for idx in np.ndindex(x.shape)
    # 3:   remember the original value: old = x[idx]
    # 4:   set x[idx] = old + eps, call f(x) -> f_plus
    # 5:   set x[idx] = old - eps, call f(x) -> f_minus
    # 6:   put x[idx] back to old  (forget this and every later entry is computed at the wrong point)
    # 7:   grad[idx] = (f_plus - f_minus) / (2 * eps)
    # 8: return grad
    grad = np.zeros_like(x, dtype=np.float64)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + eps
        f_plus = f(x)
        x[idx] = old - eps
        f_minus = f(x)
        x[idx] = old  # restore original value
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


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
    # Behavior: returns True if every entry is close, False otherwise (the test checks `is True`).
    # 1: work on a float64 COPY of x, so the caller's array is never changed
    # 2: numeric = numeric_grad(fn, that copy, eps)
    # 3: return whether analytic_grad and numeric are close everywhere,
    #    using np.allclose with the given rtol and atol
    x_copy = x.astype(np.float64).copy()
    numeric = numeric_grad(fn, x_copy, eps)
    return np.allclose(analytic_grad, numeric, rtol=rtol, atol=atol)
