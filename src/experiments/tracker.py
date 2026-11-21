"""Experiment tracking: write runs/<timestamp>_<name>/ with config, git hash, metrics.csv, TensorBoard logs."""
from __future__ import annotations

from pathlib import Path


class RunTracker:
    """Track a single run.

    TODO responsibilities:
      - create run directory: runs/<timestamp>_<name>/
      - save a copy of config.yaml (or the dict) into the run dir
      - record git commit hash (git rev-parse HEAD); handle if not a git repo gracefully
      - write metrics.csv with header e.g. epoch,train_loss,val_loss,val_acc,lr,grad_norm
      - set up TensorBoard SummaryWriter under the run dir (TODO)
      - provide methods like log_metrics(epoch, ...) and close()
    """

    def __init__(self, exp_name: str, base_dir: str = "runs"):
        self.exp_name = exp_name
        self.base_dir = Path(base_dir)
        self.run_dir = None
        raise NotImplementedError("RunTracker.__init__: create run directory and initialize logging.")

    def save_config(self, config_dict: dict):
        raise NotImplementedError("RunTracker.save_config: persist config to run dir.")

    def log_metrics(self, epoch: int, train_loss: float, val_loss: float, val_acc: float, lr: float, grad_norm: float = 0.0):
        raise NotImplementedError("RunTracker.log_metrics: append to metrics.csv and TensorBoard.")

    def close(self):
        raise NotImplementedError("RunTracker.close: flush/close writers.")
