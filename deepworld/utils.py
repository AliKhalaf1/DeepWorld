"""Small helpers: seeding, device choice, run folders, logging."""
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name="cuda"):
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, using CPU.")
        return torch.device("cpu")
    return torch.device(name)


def make_run_dir(runs_dir, run_name):
    """runs/<run_name>/ ; never overwrite an earlier run (adds _2, _3, ...)."""
    runs_dir = Path(runs_dir)
    path = runs_dir / run_name
    n = 2
    while path.exists():
        path = runs_dir / f"{run_name}_{n}"
        n += 1
    path.mkdir(parents=True)
    return path


def get_logger(run_dir=None, name="deepworld"):
    """Log to the screen and, if run_dir is given, to run_dir/log.txt."""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    if run_dir is not None:
        handlers.append(logging.FileHandler(Path(run_dir) / "log.txt", encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
