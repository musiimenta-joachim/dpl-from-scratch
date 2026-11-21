"""Reproducibility: same seed => identical metrics on CPU."""
import numpy as np
import pytest

from src.experiments.seed import set_seed


def test_same_seed_same_results_cpu():
    set_seed(123, deterministic=True)
    a = np.random.randn(10).sum()
    set_seed(123, deterministic=True)
    b = np.random.randn(10).sum()
    assert a == b

    # TODO: expand to a full training run producing metrics and compare two runs.
    pytest.skip("Expand after training loop is implemented.")
