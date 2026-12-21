"""Run the fast-only or country-ID backbone, or a memory ablation on frozen weights."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepworld.config import load_config, resolve_path
from deepworld.train import run_name, train
from scripts.train_memory import DEFAULT_CONFIG, read_json, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=("fast", "country", "country_econ", "shuffled", "slots64", "local", "global"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue a fast-only last.pt")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.resume and args.trial != "fast":
        parser.error("--resume applies only to fast-only training")
    if not torch.cuda.is_available():
        parser.error("These trials require CUDA")
    deadline = time.perf_counter() + args.seconds
    path = args.backbone
    if args.trial in ("fast", "country", "country_econ"):
        cfg = load_config(resolve_path("configs/icews0515_baseline.yaml"))
        cfg.seed, cfg.runs_dir = args.seed, args.runs_dir
        if args.trial == "fast":
            cfg.name, cfg.econ.mode, cfg.econ.groups = "deepworld", "on", ["fast"]
            if args.resume:
                checkpoint = resolve_path(cfg.runs_dir) / run_name(cfg) / "last.pt"
                if not checkpoint.is_file():
                    parser.error(f"Missing resume checkpoint {checkpoint}")
                cfg.train.resume = True
            train(cfg, backbone_seconds=args.seconds - 120, defer_test=False)
            return
        cfg.name, cfg.econ.mode = "control", args.trial
        if args.trial == "country":
            cfg.econ.groups = []
        cfg.train.epochs, cfg.train.patience = 10, 0
        result = train(cfg, backbone_seconds=args.seconds - 240)
        path = resolve_path(args.runs_dir) / result["run"]
    if path is None:
        parser.error("--backbone is required for a frozen memory trial")
    mode = args.trial if args.trial in ("country", "country_econ", "shuffled") else "on"
    cfg = read_json(path / "config.json")
    if cfg["seed"] != args.seed or cfg["econ"]["mode"] != mode or cfg["train"]["epochs"] != 10:
        raise ValueError(f"Unexpected backbone configuration in {path}")
    if [e["steps"] for e in read_json(path / "backbone.json")["history"]] != [3242] * 10:
        raise ValueError("Need ten complete backbone epochs for this comparison")
    settings = load_config(resolve_path(DEFAULT_CONFIG))
    settings.seed, settings.backbone_mode = args.seed, mode
    settings.memory_econ = settings.compare_frequency = False
    settings.runs_dir = args.runs_dir
    source = path.name if mode in ("country", "country_econ") else f"{mode}{args.seed}"
    settings.output_name = f"memory_{args.trial}_{source}"
    if args.trial == "slots64":
        settings.events = 64
    if args.trial in ("local", "global"):
        settings.attention.residual = args.trial
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    settings.budget_seconds = int(deadline - started)
    if run(settings, path, started) is None:
        raise RuntimeError("Incomplete memory fit")


if __name__ == "__main__":
    main()
