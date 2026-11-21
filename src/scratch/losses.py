"""Loss functions (NumPy).

Implementations must be numerically stable where noted.
"""
from __future__ import annotations

import numpy as np


def mse_loss(pred: np.ndarray, target: np.ndarray):
    """Mean squared error.

    Shapes:
      pred: (N, ...) or (N, D)
      target: same shape as pred

    Returns:
      loss: scalar (mean over all elements) — be explicit and consistent.
      cache: anything needed for backward (pred, target, N, etc.)

    Backward hint: d/dpred of (1/N)*sum((pred-target)^2) is (2/N)*(pred-target).

    Return convention (suggested): (loss, cache) and a separate mse_backward(cache, dout=1.0)
    or implement inside a class. For this repo, use simple functions:
      loss, cache = mse_loss(pred, target)
      dpred = mse_backward(cache)  (or mse_backward(pred,target,...))
    Define clearly in your implementation notes, but here only TODOs.
    """
    raise NotImplementedError("mse_loss: compute mean squared error and return (loss, cache).")


def mse_backward(cache):
    raise NotImplementedError("mse_backward: return dPred with same shape as pred.")


def softmax_cross_entropy(logits: np.ndarray, y_true):
    """Softmax cross-entropy loss (numerically stable, log-sum-exp).

    Shapes:
      logits: (N, C) raw scores (no softmax applied)
      y_true: either (N,) integer class indices OR (N, C) one-hot — document your choice.
               (Tests may assume a common convention; state it in your code.)

    Stability:
      Use log-sum-exp trick: logsumexp(logits, axis=1) = max + log(sum(exp(logits-max))).
      Do NOT compute softmax probabilities by naive exp then divide if you want stability in logs.

    Returns:
      loss: scalar mean cross-entropy over batch
      cache: values needed for backward (e.g. logits, y_true in chosen form, probs or max/logsumexp)

    Backward (key result, think): for logits with softmax+CE, d/dlogits is (probs - one_hot_y) / N
    (depending on reduction). Be careful about the 1/N factor and shapes.

    Provide:
      loss, cache = softmax_cross_entropy(logits, y_true)
      dlogits = softmax_cross_entropy_backward(cache)
    """
    raise NotImplementedError(
        "softmax_cross_entropy: stable computation returning (loss, cache)."
    )


def softmax_cross_entropy_backward(cache):
    raise NotImplementedError("softmax_cross_entropy_backward: return dLogits same shape as logits.")
