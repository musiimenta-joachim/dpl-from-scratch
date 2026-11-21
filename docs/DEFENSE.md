# DEFENSE (oral checklist)

The mentor will ask these while you share your screen. For each item, be ready to explain **without notes**. Tick the box only when you can do it confidently.

## Checklist (20 questions)
- [ ] 1. Walk through forward pass of your MLP on a single batch: shapes at every step.
- [ ] 2. Explain what each cached value in your `Linear.backward` is used for.
- [ ] 3. Explain why ReLU backward uses the forward mask/condition.
- [ ] 4. Derive/explain dL/dlogits for softmax + cross-entropy (the final gradient).
- [ ] 5. Show where you used log-sum-exp and why naive softmax can overflow/underflow.
- [ ] 6. Explain the role of learning rate; show an experiment where LR was too large.
- [ ] 7. Explain SGD vs momentum: what the velocity term does intuitively.
- [ ] 8. Explain Adam’s m and v; why bias correction matters early.
- [ ] 9. Explain Xavier vs He initialization and when to prefer each.
- [ ] 10. Explain what happens if you initialize all weights to zero.
- [ ] 11. Show your gradcheck output and explain what tolerance means.
- [ ] 12. Explain why we need `model.train()` vs `model.eval()` in PyTorch.
- [ ] 13. Explain BatchNorm at a high level in your implementation (train vs eval behavior).
- [ ] 14. Explain Dropout: why it helps and why disabled at eval.
- [ ] 15. Explain weight decay vs L2 regularization in practice (what your optimizer does).
- [ ] 16. Show your experiment tracking files: `config.yaml`, `metrics.csv`, git hash, TensorBoard.
- [ ] 17. Explain how you ensured reproducibility (seeds, deterministic flags, what breaks it).
- [ ] 18. Explain a bug you hit (real one) and how you debugged it.
- [ ] 19. Compare your NumPy backward to PyTorch autograd result for the same inputs/weights.
- [ ] 20. If asked to add a new layer, explain step by step what you must implement (forward cache, backward, shapes).

## Notes
- Date attempted: _______
- Mentor initials: _______
