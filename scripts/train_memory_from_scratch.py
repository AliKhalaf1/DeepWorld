"""Train a fresh backbone, reserving the last six minutes for memory and evaluation."""
import sys
import time
from pathlib import Path

START = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepworld.config import _wrap, load_config, resolve_path
from deepworld.train import train
from scripts.train_memory import DEFAULT_CONFIG, read_json, run


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This budgeted backbone experiment requires CUDA")

    settings = load_config(resolve_path(DEFAULT_CONFIG))
    deadline = START + settings.budget_seconds
    cfg = _wrap(read_json(resolve_path(settings.backbone) / "config.json"))
    cfg.name = "fresh_deepworld"
    result = train(cfg, backbone_seconds=deadline - time.perf_counter() - 6 * 60)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    settings.budget_seconds = int(deadline - started)
    run(settings, resolve_path(cfg.runs_dir) / result["run"], started)
    print(f"End-to-end elapsed {time.perf_counter() - START:.1f}s")


if __name__ == "__main__":
    main()
