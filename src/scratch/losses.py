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
    # 1: compute the difference between pred and target
    # 2: loss = the mean of the squared difference over ALL elements (a plain float)
    # 3: cache what backward needs: the difference, and the total element count
    # 4: return (loss, cache)
    difference = pred - target
    loss = np.mean(difference ** 2)
    cache = (difference, pred.size)  # Store the difference and the total number of elements
    return loss, cache 


def mse_backward(cache):
    # 1: unpack the difference and the element count from the cache
    # 2: return 2 * difference / count  (same shape as pred)
    difference, count = cache
    dpred = (2 * difference) / count
    return dpred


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
    # Convention: y_true is (N,) integer class indices (that's what the tests pass).
    # 1: N = number of rows in logits
    # 2: shift each row by its row max (keepdims=True) -> shifted
    # 3: log_sum_exp = log of the row sum of exp(shifted)  (keepdims=True)
    # 4: log_probs = shifted - log_sum_exp   (log-softmax, never takes log of a tiny number)
    # 5: pick the correct class's log-prob in each row: log_probs[np.arange(N), y_true]
    # 6: loss = minus the mean of those picked values (a plain float)
    # 7: probs = exp(log_probs); cache probs, y_true and N
    # 8: return (loss, cache)
    N = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    correct_log_probs = log_probs[np.arange(N), y_true]
    loss = -np.mean(correct_log_probs)
    probs = np.exp(log_probs)
    cache = (probs, y_true, N)
    return loss, cache


def softmax_cross_entropy_backward(cache):
    # 1: unpack probs, y_true, N from the cache
    # 2: make a COPY of probs (don't mutate the cached array)
    # 3: subtract 1 at the correct class in each row (same fancy indexing as forward)
    #         -> this is probs - one_hot, without building the one-hot matrix
    # 4: divide by N (the loss was a mean) and return; shape (N, C)
    probs, y_true, N = cache
    dpred = probs.copy()
    dpred[np.arange(N), y_true] -= 1
    dpred /= N
    return dpred
