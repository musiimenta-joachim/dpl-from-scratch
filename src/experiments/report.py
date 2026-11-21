"""Read runs/* and print a comparison table."""
from __future__ import annotations


def load_runs(runs_dir: str = "runs"):
    """TODO: scan runs_dir, parse metrics.csv and config.yaml from each run folder."""
    raise NotImplementedError("load_runs: discover and parse run artifacts.")


def print_comparison_table(runs):
    """TODO: print a readable table (e.g. with best val_acc, final train_loss, etc.)."""
    raise NotImplementedError("print_comparison_table: format and print comparison.")
