"""Train one ICEWS05-15 backbone and its paired memory variants."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepworld.config import load_config, resolve_path
from deepworld.train import ECON_MODES, train
from scripts.train_memory import DEFAULT_CONFIG, run


def experiment(cfg, settings, seconds):
    deadline = time.perf_counter() + seconds
    mode = cfg.econ.mode
    variants = [False, True] if mode == "on" else [mode == "shuffled"]
    result = train(cfg, backbone_seconds=seconds - 660)
    path = resolve_path(cfg.runs_dir) / result["run"]
    settings.seed = cfg.seed
    settings.backbone_mode = mode
    settings.compare_frequency = False
    for i, use_econ in enumerate(variants):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        settings.budget_seconds = int((deadline - started) / (len(variants) - i))
        settings.memory_econ = use_econ
        if run(settings, path, started) is None:
            raise RuntimeError(f"Budget exhausted during memory evaluation for {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=ECON_MODES)
    parser.add_argument("seed", type=int)
    parser.add_argument("--seconds", type=int, default=6000)
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.seconds <= 660:
        parser.error("Requires CUDA and over 660 seconds for backbone and memory training")
    cfg = load_config(resolve_path("configs/icews0515_baseline.yaml"))
    cfg.name, cfg.seed, cfg.runs_dir = "ablation", args.seed, args.runs_dir
    cfg.econ.mode = args.mode
    cfg.train.epochs, cfg.train.patience = 10, 0
    experiment(cfg, load_config(resolve_path(DEFAULT_CONFIG)), args.seconds)
