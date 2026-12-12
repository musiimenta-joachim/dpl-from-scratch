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
