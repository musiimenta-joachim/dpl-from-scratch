"""Training loop skeleton (PyTorch). Fill in TODOs."""
from __future__ import annotations

import torch


def get_device(preference="auto"):
    """Auto-detect device: prefer cuda, else mps (Apple), else cpu. If preference is set, respect it when valid."""
    raise NotImplementedError("get_device: implement auto-detect logic.")


def train_one_epoch(model, dataloader, optimizer, criterion, device, use_amp=False):
    """One training epoch.

    TODO steps inside:
      - model.train()
      - for batch: move data to device
      - optimizer.zero_grad()  (TODO)
      - forward (TODO)
      - loss = criterion(...) (TODO)
      - loss.backward() (TODO)
      - optimizer.step() (TODO)
      - track metrics (loss, grad norms optional)

    AMP: if use_amp, use torch.cuda.amp.autocast and GradScaler appropriately (TODO).
    """
    raise NotImplementedError("train_one_epoch: implement training loop with TODOs completed by you.")


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Validation/eval loop.

    TODO:
      - model.eval()
      - torch.no_grad() context (already decorated, but be mindful)
      - compute val loss and accuracy
    """
    raise NotImplementedError("evaluate: implement eval loop.")
