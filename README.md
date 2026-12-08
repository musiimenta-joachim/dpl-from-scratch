# dl-from-scratch

Build a **Fashion-MNIST** classifier **three ways** to understand (no “AI wrote it, I can’t explain it”).

## Project goal
Implement and understand a neural network pipeline end-to-end:
- A NumPy “from scratch” MLP (forward + backward by hand)
- A PyTorch port of the same idea (with training loop responsibilities you must fill)
- Reproducible experiments with tracking, plots, and written explanations/defenses

You must be able to explain **every line you commit**.

## Learning objectives (mapped to topics)
- **Perceptrons / layers / activations / forward propagation**: `src/scratch/layers.py`, manual forward passes, shape reasoning.
- **Loss and backpropagation**: `src/scratch/losses.py`, chain rule through layers, caching for backward.
- **SGD, momentum, Adam**: `src/scratch/optim.py`, update rules, bias correction (Adam), effects on training.
- **Initialization, normalization, regularization, dropout**: init schemes, BatchNorm/Dropout in PyTorch path, weight decay, ablations.
- **PyTorch and GPU training**: `src/torch_impl/*`, device handling, `train/eval`, `no_grad`, AMP hooks (TODOs you complete).
- **Experiment tracking and reproducibility**: `src/experiments/*`, seeds, config logging, metrics CSV, TensorBoard, run folders.

## Rules (read carefully)
- **AI assistants may be used to explain a concept or debug an error message, but never to write the TODO functions.**
- You must be able to explain every line you commit.
- **Commit messages must be descriptive** (small commits, one concept each).
- Do **not** implement TODOs for someone else: this repo ships with `NotImplementedError` stubs on purpose.

## Setup instructions
1. **Create a virtual environment** (example):
   ```bash
   python -m venv .venv
   ```
2. **Activate it**
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run tests** (they should fail only because TODOs raise `NotImplementedError` until you implement them):
   ```bash
   pytest
   ```
   Or use the Makefile: `make test` (if `make` is available on your system).

## Repo map
```
dl-from-scratch/
  README.md
  requirements.txt
  Makefile
  .gitignore
  src/
    scratch/          # Part A: NumPy from scratch
      layers.py
      losses.py
      model.py
      optim.py
      init.py
      gradcheck.py
      __init__.py
    torch_impl/       # Part B: PyTorch port
      model.py
      train.py
      __init__.py
    experiments/      # Part C: config, seeds, tracking, reporting
      config.yaml
      seed.py
      tracker.py
      report.py
      __init__.py
  tests/
    test_scratch.py
    test_torch_compare.py
    test_repro_seed.py
  docs/
    EXPLAIN.md        # Answer prompts in your own words
    DEFENSE.md        # Oral checklist (tick when you can explain unaided)
    LOG.md            # Daily log
    RESULTS.md        # Experiment results template (fill as you go)
```

## Data flow 
- **(training step, scratch):
   - X -> MLP.forward -> logits -> loss(logits,y) -> dlogits -> MLP.backward -> grads -> optimizer.step(params,grads) -> zero_grads.
     
## Recommended order of work (rough time estimates)
- **Day 1 homework (≈3–5 hours): Part A layers, losses, and gradcheck**
  - Implement `init.py`, then `layers.py` (forward/backward + caches), `losses.py`, `gradcheck.py`.
  - Validate with gradchecks (tolerance idea: ~1e-5 in float64 for well-conditioned cases).
- **Day 2 homework (≈3–5 hours): optimizers and Part B**
  - Implement `optim.py`, wire into a minimal training loop in your own scratch script/notebook workflow, then `torch_impl/model.py` and `torch_impl/train.py` TODOs.
  - Add/complete the comparison test behavior once both sides exist.
- **Then Part C and experiments (ongoing, ≈6–12+ hours total)**
  - Implement `seed.py`, `tracker.py`, `report.py`, run required experiments, fill `docs/RESULTS.md`, `docs/EXPLAIN.md`, `docs/LOG.md`.

## Definition of done (checklist)
- [ ] All Part A TODOs implemented; `pytest` tests related to scratch pass (including gradchecks and the specified checks).
- [ ] Part B PyTorch model and training loop TODOs implemented; forward/backward comparison test passes (~1e-6 on matching setup).
- [ ] Experiment tracking writes `runs/<timestamp>_<name>/` with `config.yaml`, git commit hash, `metrics.csv`, and TensorBoard logs (once you implement tracker).
- [ ] Reproducibility test demonstrates same-seed same-metrics behavior on CPU (after implementation).
- [ ] All five required experiments completed and summarized in `docs/RESULTS.md` with plots/notes.
- [ ] `docs/EXPLAIN.md` fully answered in your own words.
- [ ] `docs/DEFENSE.md` checkboxes ticked only when you can explain without notes.
- [ ] `docs/LOG.md` has dated entries showing effort and learning.
- [ ] Commit history is small, descriptive, and each commit is explainable by you.

## Required experiments (document in README; results in `docs/RESULTS.md`)
1. **Optimizer comparison**: SGD vs momentum vs Adam on the same model; plot loss curves.
2. **Initialization ablation**: zeros vs `N(0,0.01)` vs Xavier vs He on a **10-layer ReLU** net; plot activation variance per layer.
3. **Regularization ablation**: baseline vs dropout vs weight decay vs BatchNorm.
4. **CPU vs GPU timing** for the same run (if no GPU, document why not and what you observed).
5. **Learning-rate sweep** showing divergence, good, and too-slow regimes.

## Common mistakes to watch for (table)
| Mistake | Why it hurts | What to do |
|--------|----------------|------------|
| Forgetting to cache values for backward | Backward cannot compute correct gradients | Cache only what you need; write down shapes first |
| Wrong transpose / shape errors | Silent wrong math or crashes | Check shapes at every step; print/assert in debug |
| No `zero_grad()` before backward (PyTorch) | Gradients accumulate across batches | Call `optimizer.zero_grad()` each step |
| Device mismatch (CPU vs CUDA/MPS) | Runtime errors or wrong results | Move model and all tensors consistently |
| Eval mode forgotten (`model.eval()`) | Dropout/BatchNorm behave wrongly at test time | Set mode explicitly in eval loops |
| Leaking validation data into training | Overly optimistic metrics | Never tune on val; split properly; seed carefully |
| Not seeding anything | Irreproducible runs | Seed Python/NumPy/PyTorch and document limits |

## Stretch goals
- Convolution layer from scratch (forward/backward)
- Learning-rate scheduler
- Gradient clipping
- Mixed-precision benchmark (compare speed/stability notes)

## Notes on honesty
If you get stuck, use AI to **explain concepts** or **interpret error messages**. Do not paste generated solutions for TODOs into the repo. Your future self (and your mentor) will thank you.
