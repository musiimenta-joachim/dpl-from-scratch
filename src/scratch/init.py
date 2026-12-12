"""Parameter initialization helpers for Linear layers.

Functions should return arrays of requested shape/dtype (commonly float64 for stability in checks).
"""
from __future__ import annotations

import numpy as np


def init_zeros(shape):
    return np.zeros(shape, dtype=np.float64)


def init_normal_small(shape, std=0.01, rng=None):
    """N(0, std^2). If rng is provided, use it for reproducibility."""
    if rng is None:
        return np.random.normal(0, std, size=shape)
    return rng.normal(0, std, size=shape)


def init_xavier(shape, rng=None):
    """Xavier/Glorot initialization. Think about fan_in/fan_out for a (fan_in, fan_out) weight matrix."""
    fan_in, fan_out = shape
    std = np.sqrt(2.0 / (fan_in + fan_out))
    return init_normal_small(shape, std=std, rng=rng)


def init_he(shape, rng=None):
    """He initialization (good for ReLU). Think about fan_in."""
    
    fan_in, fan_out = shape
    std = np.sqrt(2.0 / fan_in)
    return init_normal_small(shape, std=std, rng=rng)

