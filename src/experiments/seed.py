"""Seeding utilities for reproducibility."""
from __future__ import annotations

import os
import random


def set_seed(seed: int, deterministic: bool = True):
    """Seed python, numpy, torch. Set deterministic flags where applicable.

    TODO:
      - random.seed(seed)
      - np.random.seed(seed)
      - torch.manual_seed(seed); torch.cuda.manual_seed_all(seed) if available
      - if deterministic: set torch.backends.cudnn.deterministic = True, benchmark False,
        and consider torch.use_deterministic_algorithms(True) (may error on some ops) — document tradeoffs.
      - also consider PYTHONHASHSEED
    """
    raise NotImplementedError("set_seed: implement full seeding and deterministic settings.")
