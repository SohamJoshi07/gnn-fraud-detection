"""utils.py — shared helpers."""

import random
import numpy as np
import torch
from pathlib import Path


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch: int, val_ap: float, path: Path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    torch.save({
        "epoch":     epoch,
        "val_ap":    val_ap,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)


def load_checkpoint(model, path: str | Path, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    print(f"[utils] loaded checkpoint epoch={ckpt['epoch']}  "
          f"val_AUC-PR={ckpt['val_ap']:.4f}")
    return ckpt
