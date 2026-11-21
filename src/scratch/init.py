"""Parameter initialization helpers for Linear layers.

Functions should return arrays of requested shape/dtype (commonly float64 for stability in checks).
"""
from __future__ import annotations

import numpy as np


def init_zeros(shape):
    raise NotImplementedError("init_zeros: return zeros array of given shape.")


def init_normal_small(shape, std=0.01, rng=None):
    """N(0, std^2). If rng is provided, use it for reproducibility."""
    raise NotImplementedError("init_normal_small: return N(0,std) samples.")


def init_xavier(shape, rng=None):
    """Xavier/Glorot initialization. Think about fan_in/fan_out for a (fan_in, fan_out) weight matrix."""
    raise NotImplementedError("init_xavier: Glorot/Xavier init for shape (fan_in, fan_out).")


def init_he(shape, rng=None):
    """He initialization (good for ReLU). Think about fan_in."""
    raise NotImplementedError("init_he: He init for shape (fan_in, fan_out).")
