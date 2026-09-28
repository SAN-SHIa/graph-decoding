"""Seeding and device resolution shared by every entry point."""

import os
import random

import numpy as np
import torch

def seed_everything(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def resolve_device(device_str):
    """Resolve torch device.
    'auto' picks CUDA if available, otherwise CPU.
    (MPS is opt-in only: benchmarked slower than CPU for this small model.)
    """
    if device_str is None or device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_str)
