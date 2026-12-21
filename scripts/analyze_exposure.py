"""Replay fitted decoders and audit outcomes by event category and forecast horizon."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from deepworld.analysis import event_category
from deepworld.config import resolve_path
from deepworld.data.dataset import load_dataset
from deepworld.data.graphs import build_static_graph
from deepworld.features.exposure import EconomicInputs
from deepworld.models.exposure import EconomicDecoder
from scripts.summarize_exposure import NAMES, SEEDS, load
from scripts.train_exposure import Window, evaluate
from scripts.train_memory import evaluation_queries, find_run, load_frozen


def subsets(window, data):
    queries, times, _ = evaluation_queries(data.test, data)
    device = window.queries.device
    if not torch.equal(queries[:, :2], window.queries.cpu()):
        raise ValueError("Query order changed")
    days = (times - window.day).to(device)
    groups = {"all": slice(None), "days_1_90": days <= 90,
              "days_91_180": (days > 90) & (days <= 180), "days_181_370": days > 180}
    categories = [event_category(name) for name in data.relation_names]
    for category in sorted(set(categories) - {None}):
        matches = torch.tensor([value == category for value in categories], device=device)
        groups[category] = matches[window.queries[:, 1] % data.num_relations]
    return groups


def replay(seed, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load(args.runs, "baseline", seed)
    path, cfg, saved = find_run(args.backbones / base["backbone"], "off")
    with (path / "checkpoint.pt").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != base["checkpoint_sha256"]:
            raise ValueError(f"Unexpected backbone at {path}")
    data = load_dataset(resolve_path(cfg.data_dir), cfg.dataset)
    inputs = EconomicInputs(resolve_path(cfg.econ.features_dir) / cfg.dataset, data, device)
    model = load_frozen(path, cfg, saved, data, device)
    window = Window(model, data, build_static_graph(data).to(device),
                    np.concatenate((data.train, data.valid)), data.test, True)
    groups = {"all": slice(None)} if args.raw else subsets(window, data)
    for name in args.variants:
        report = load(args.runs, name, seed)
        if report["checkpoint_sha256"] != base["checkpoint_sha256"]:
            raise ValueError(f"Unmatched weights for {name}, seed {seed}")
        net = None
        if name != "baseline":
            weights = args.runs / f"{name}_seed{seed}" / "decoder.pt"
            net = EconomicDecoder(name, inputs).to(device)
            net.load_state_dict(torch.load(weights, weights_only=True, map_location=device))
        if args.raw:
            scores = evaluate(window, inputs, report["origins"][0], net, groups, filtered=False)["all"]
            yield name, seed, scores["queries"], *[scores[k] for k in ("mrr", "hits@1", "hits@3", "hits@10")]
            continue
        scores = evaluate(window, inputs, report["origins"][0], net, groups)
        for metric in ("mrr", "hits@1", "hits@3", "hits@10"):
            if abs(scores["all"][metric] - report["test"]["all"][metric]) > 1e-6:
                raise ValueError(f"Failed to reproduce {metric} for {name}, seed {seed}")
        for group, result in scores.items():
            yield name, seed, group, result["queries"], 100 * result["mrr"]
    print(f"Replayed all models for seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=resolve_path("runs/exposure"))
    parser.add_argument("--variants", nargs="+", choices=list(NAMES), default=list(NAMES))
    parser.add_argument("--backbones", type=Path, default=resolve_path("runs"))
    parser.add_argument("--raw", action="store_true", help="Score every candidate without filtering")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = resolve_path("reports/exposure_raw.csv" if args.raw else "reports/exposure_groups.csv")
    records = [row for seed in SEEDS for row in replay(seed, args)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "seed", "queries", "mrr", "hits@1", "hits@3", "hits@10"]
                        if args.raw else ["variant", "seed", "subset", "queries", "mrr"])
        writer.writerows(records)
