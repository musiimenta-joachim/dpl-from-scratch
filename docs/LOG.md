# Daily Log

Use this to record progress. Short, honest entries.

Template per day:

## YYYY-MM-DD
**What I tried:**
- 

**What broke / confused me:**
- 

**What I learned:**
- 

**Next step:**
- 

---

## 2026-12-11
**What I tried:**
- Set up the venv, forked the repo, added torchvision to requirements, and implemented init.py.

**What broke / confused me:**
- Bare `pytest` used Anaconda's Python and couldn't import `src`. Fixed with `rehash` and `python -m pytest`.

**What I learned:**
-  In the example, Xavier and He pick the weight std so activations don't explode or vanish. `normal()` takes the std, not the variance.

**Next step:**
- Implement layers.py.

---

## 2026-12-12
**What I tried:**
- Implemented layers.py: Linear, ReLU, Sigmoid, Tanh and Softmax (forward, backward, caches).

**What broke / confused me:**
- ReLU only cached its mask on the first forward call, so later backward passes used a stale mask. Softmax forward forgot to return y.

**What I learned:**
- Backward can only use what forward cached, so the cache has to be refreshed on every call. He adds a factor of 2 over Xavier because ReLU zeroes half the signal.

**Next step:**
- Implement losses.py.

---

## 2026-12-14
**What I tried:**
- Implemented losses.py: MSE and softmax cross-entropy (forward and backward).

**What broke / confused me:**
- test_mse_gradcheck still fails, but only because gradcheck.py isn't implemented yet.

**What I learned:**
- Computing log-softmax directly with log-sum-exp avoids log(0), and the fused cross-entropy gradient is just (probs - onehot) / N.

**Next step:**
- Implement gradcheck.py.

---

## 2026-12-17
**What I tried:**
- Implemented gradcheck.py: numeric_grad (central differences) and grad_check (np.allclose against the analytic gradient).

**What broke / confused me:**
- Nothing broke. I had to remember to restore each entry of x after nudging it, and to copy x so the caller's array isn't changed.

**What I learned:**
- Central differences have error around eps², and float64 is needed, so they're a trustworthy reference for checking backward passes.

**Next step:**
- Implement optim.py.

---

## 2026-12-18
**What I tried:**
- Implemented optim.py: SGD, SGD with momentum (PyTorch convention), and Adam with bias correction.

**What broke / confused me:**
- Adam crashed on its second step with UnboundLocalError, because `import numpy as np` was inside the first-call `if` block. Moved it to the top of the file.

**What I learned:**
- Optimizers must update params in place, or the model never sees the change. Momentum averages out zig-zags, and Adam gives every weight its own step size.

**Next step:**
- Start Part B: the PyTorch port in src/torch_impl.

---

## 2026-12-21
**What I tried:**
- Implemented model.py: the MLP class that stacks Linear and ReLU layers and exposes parameters() and grads() to the optimizer.

**What broke / confused me:**
- I passed fan_in and fan_out to the init functions as two arguments and got a TypeError. They take the shape as one tuple. The overfit test also stops at a loss of 0.19 after 200 steps (it wants < 0.1).

**What I learned:**
- backward runs through the layers in reverse, and parameters() and grads() must use the same keys so the optimizer can match each weight to its gradient.

**Next step:**
- Write a minimal training loop, then start the PyTorch port in src/torch_impl.

---

## 2026-12-27
**What I tried:**
- Implemented model.py in src/torch_impl: the same MLP in PyTorch, with optional BatchNorm and Dropout.

**What broke / confused me:**
- I didn't finish it yet, so running it gave "no attribute 'net'", because forward uses self.net.

**What I learned:**
- Layers have to go in nn.Sequential, because a plain Python list hides the weights from model.parameters(). There is no backward to write, since autograd does it.

**Next step:**
- Finish up model.py and work on train.py

---

## 2026-12-28
**What I tried:**
- Finished model.py and implemented train.py in src/torch_impl: get_device, train_one_epoch and evaluate.

**What broke / confused me:**
- get_device("cuda") returned None on my Mac, because the fallback only ran for "auto". Changed that branch to a plain else.

**What I learned:**
- PyTorch adds to the old gradients, so zero_grad has to run every batch. Evaluating needs both model.eval() and no_grad().

**Next step:**
- Write the comparison test in tests/test_torch_compare.py.

---


## 2027-01-02
**What I tried:**
- Wrote the comparison test: same weights and input in the NumPy and PyTorch MLPs, then compared logits, loss and gradients.

**What broke / confused me:**
- I imported MLP instead of TorchMLP, and indexed torch_model[i] when the layers are in torch_model.net[i].

**What I learned:**
- PyTorch stores weights as (out, in), so W is transposed when copying it in, and its gradient is transposed back to compare. My backward matches autograd within 1e-6.

**Next step:**
- Start Part C with seed.py.

---
