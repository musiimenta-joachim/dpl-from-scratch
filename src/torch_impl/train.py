"""Training loop skeleton (PyTorch). Fill in TODOs."""
from __future__ import annotations

import torch


def get_device(preference="auto"):
    """Auto-detect device: prefer cuda, else mps (Apple), else cpu. If preference is set, respect it when valid."""
    # Returns a torch.device
    # 1: if preference is "cpu", return the cpu device
    # 2: if preference is "cuda" and torch.cuda.is_available(), return the cuda device
    # 3: if preference is "mps" and torch.backends.mps.is_available(), return the mps device
    # 4: otherwise ("auto", or the preferred one isn't available) pick the best one that is:
    #    cuda first, then mps, then cpu
    if preference == "cpu":
        return torch.device("cpu")
    elif preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif preference == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")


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
    # Returns the average training loss per sample (a float)
    # 1: put the model in training mode (turns Dropout on, BatchNorm uses the current batch)
    # 2: AMP only applies on an NVIDIA GPU: amp_on = use_amp and device.type == "cuda"
    # 3: make a scaler: torch.amp.GradScaler("cuda", enabled=amp_on)   (does nothing when amp_on is False)
    # 4: start two running totals at 0: the summed loss and the number of samples seen
    # 5: loop over the dataloader, which gives (x, y) batches:
    # 6:   move x and y to the device (.to returns a new tensor, so keep the result)
    # 7:   clear the old gradients with the optimizer (PyTorch adds to .grad, it does not overwrite)
    # 8:   inside "with torch.amp.autocast("cuda", enabled=amp_on):" get the logits, then the loss
    #      from criterion(logits, y)
    # 9:   outside the with block: backward on scaler.scale(loss)
    # 10:  update the weights with scaler.step(optimizer), then call scaler.update()
    # 11:  add loss.item() * batch size to the loss total, and the batch size to the sample count
    #      (criterion returns a batch MEAN, and the last batch can be smaller)
    # 12: return total loss / number of samples
    model.train()
    amp_on = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
    total_loss = 0.0
    total_samples = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=amp_on):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Validation/eval loop.

    TODO:
      - model.eval()
      - torch.no_grad() context (already decorated, but be mindful)
      - compute val loss and accuracy
    """
    # Returns (average loss, accuracy), accuracy between 0 and 1
    # 1: put the model in eval mode (Dropout off, BatchNorm uses its saved averages)
    # 2: start three totals at 0: summed loss, number correct, number of samples
    # 3: loop over the dataloader, moving x and y to the device
    # 4:   get the logits, then the loss. No zero_grad, no backward, no step: evaluating never learns
    # 5:   the predicted class is the position of the largest logit in each row (argmax over dim=1)
    # 6:   count how many predictions equal y, and turn that count into a plain number with .item()
    # 7:   add to the three totals (loss.item() * batch size, as in training)
    # 8: return total loss / samples, and correct / samples
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        correct = (preds == y).sum().item()
        total_loss += loss.item() * x.size(0)
        total_correct += correct
        total_samples += x.size(0)
    return total_loss / total_samples, total_correct / total_samples
