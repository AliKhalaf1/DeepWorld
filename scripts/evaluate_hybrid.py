"""Choose the recurrence weight on validation for each of two frozen predictors."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from deepworld.config import _wrap, resolve_path
from deepworld.data.dataset import load_dataset, split_by_time
from deepworld.data.graphs import build_graph, build_static_graph
from deepworld.models.global_memory import GlobalMemory
from deepworld.utils import make_run_dir, save_json
from scripts.train_memory import Cache, find_run, load_frozen, measure, read_json


def evaluate(path, train_only=False, fixed_raw=False):
    mode = read_json(path / "config.json")["econ"]["mode"]
    path, cfg, saved = find_run(path, mode)
    if mode == "country":
        folder = path.parent / f"memory_country_{path.name}"
    elif mode == "shuffled":
        folder = path.parent / f"memory_shuffled_shuffled{cfg.seed}"
    else:
        folder = path.parent / f"graph_memory_{path.name}"
    report = read_json(folder / "results.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = torch.load(folder / "memory.pt", map_location=device, weights_only=True)
    opt = _wrap(weights["settings"])
    if (report["config"] != cfg or report["best_epoch"] != weights["epoch"]
            or opt.memory_econ or weights["backbone"] != report["backbone"]):
        raise ValueError("Expected matching graph-memory and backbone checkpoints")
    data = load_dataset(resolve_path(cfg.data_dir), cfg.dataset)
    model = load_frozen(path, cfg, saved, data, device)
    static = build_static_graph(data).to(device)
    memory = GlobalMemory(cfg.model.dim, **opt.attention).to(device)
    memory.load_state_dict(weights["memory"])
    result = {"seed": cfg.seed, "backbone": path.name, "memory_epoch": weights["epoch"]}
    methods = {"frequency": None, "hybrid": memory}
    output = path.parent / f"hybrid_{path.name}"
    splits = [("valid", data.train, data.valid),
              ("test", np.concatenate((data.train, data.valid)), data.test)]
    if fixed_raw:
        splits = splits[1:]
    if train_only:
        selected = read_json(output / "scores.json")
        if any(selected[k] != v for k, v in result.items()):
            raise ValueError("Saved mixture settings do not match this run")
        splits = [("train_only", data.train, data.test)]
    for split, prefix, target in splits:
        cache = Cache(model, data, static, prefix, target, cfg, opt, device, evaluation=True).move(device)
        graphs = (build_graph(tr, data.num_entities, data.num_relations, with_pairs=False, time=t)
                  for t, tr in split_by_time(prefix))
        counts, _ = model.build_recurrence_index(graphs, data.num_relations)
        for name, predictor in methods.items():
            def score(alpha, filtered=True):
                return measure(cache, opt.batch_size, predictor, (model, counts),
                               alpha=alpha, filtered=filtered)

            if fixed_raw:
                result[name] = {"alpha": .3, "raw": score(.3, filtered=False)}
            elif train_only:
                alpha = selected[name]["alpha"]
                result[name] = {"alpha": alpha, "raw": score(alpha, filtered=False)}
            elif split == "valid":
                grid = {a: score(a)["all"]["mrr"] for a in (0, .05, .1, .2, .3, .4, .5)}
                result[name] = {"validation": grid, "alpha": max(grid, key=grid.get)}
            else:
                row = result[name]
                row["filtered"] = score(row["alpha"])
                row["raw"] = score(row["alpha"], filtered=False)
                row["fixed_0.3"] = score(.3) if row["alpha"] != .3 else row["filtered"]
            print(cfg.seed, name, split, result[name]["alpha"], flush=True)
    if fixed_raw:
        output.mkdir(exist_ok=True)
        save_json(result, output / "fixed_raw.json")
    elif train_only:
        save_json(result, output / "train_only.json")
    else:
        save_json(result, make_run_dir(path.parent, output.name) / "scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbones", nargs="+", type=Path)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--train-only", action="store_true", help="Audit the saved weights at the earlier cutoff")
    replay.add_argument("--fixed-raw", action="store_true", help="Evaluate alpha 0.30 with unfiltered ranks")
    args = parser.parse_args()
    for backbone in args.backbones:
        evaluate(backbone, args.train_only, args.fixed_raw)
