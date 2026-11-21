# EXPLAIN (answer in your own words)

For each module/section below, write your answers **in your own words**. Do not paste AI-generated text as your own. You may use diagrams/photos (e.g. paste image links or add files under `docs/`).

## How to use this file
- Answer every prompt honestly.
- If you cannot explain it, that means you need to revisit the code/math.
- The mentor may ask you to walk through your answers live.

---

## 1) Softmax + Cross-Entropy
**Q:** Derive the gradient of softmax + cross-entropy on paper and paste a photo (or write the derivation clearly here).

**Your answer:**
- (paste image/link or write here)

---

## 2) Why a stacked linear net without activations equals one layer
**Q:** Why does a stack of Linear layers with no nonlinear activations represent the same function class as a single Linear layer? Show mathematically.

**Your answer:**

---

## 3) `model.train()` vs `model.eval()` in your PyTorch net
**Q:** What changes between `model.train()` and `model.eval()` in your network (be specific about BatchNorm and Dropout in your implementation)?

**Your answer:**

---

## 4) Why Adam needs bias correction
**Q:** Why does Adam use bias correction terms (1 - beta^t)? What goes wrong early in training without it?

**Your answer:**

---

## 5) Why zero initialization fails
**Q:** Why did your zero-initialized network fail to learn (symmetry, gradients, etc.)?

**Your answer:**

---

## Add your own notes per module
### `src/scratch/layers.py`
- What did you cache in each layer and why?
- 

### `src/scratch/losses.py`
- Why log-sum-exp? What bug did you avoid?
- 

### `src/scratch/optim.py`
- What is the difference between your SGD momentum form and vanilla SGD?
- 

### `src/torch_impl/train.py`
- What does `zero_grad()` do and what happens if you forget it?
- 
