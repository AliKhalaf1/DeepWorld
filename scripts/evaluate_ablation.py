"""Score selected ICEWS05-15 checkpoints at both fixed history cutoffs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from deepworld.config import _wrap
from deepworld.data.dataset import load_dataset, split_by_time
from deepworld.data.graphs import build_graph, build_static_graph
from deepworld.models.global_memory import GlobalMemory
from deepworld.utils import save_json
from scripts.train_memory import Cache, find_run, load_frozen, measure, read_json


def evaluate_run(path, data_dir):
    mode = read_json(path / "config.json")["econ"]["mode"]
    path, cfg, saved = find_run(path, mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_dataset(data_dir, cfg.dataset)
    model = load_frozen(path, cfg, saved, data, device)
    static = build_static_graph(data).to(device)
    variants = {"graph": "graph_memory", "economic": "global_memory"}
    if mode == "off":
        del variants["economic"]
    if mode == "shuffled":
        del variants["graph"]
    results = {}
    for split, prefix in (("train", data.train), ("train_valid", np.concatenate((data.train, data.valid)))):
        scores = {"origin": int(prefix[-1, 3])}
        results[split] = scores
        for name, tag in variants.items():
            folder = path.parent / f"{tag}_{path.name}"
            report = read_json(folder / "results.json")
            weights = torch.load(folder / "memory.pt", map_location=device, weights_only=True)
            if (report["status"] != "Complete" or weights["epoch"] != report["best_epoch"]
                    or weights["settings"] != report["settings"] or report["config"] != cfg
                    or weights["backbone"] != report["backbone"]):
                raise ValueError(f"Unmatched memory checkpoint in {folder}")
            opt = _wrap(weights["settings"])
            cache = Cache(model, data, static, prefix, data.test, cfg, opt, device, evaluation=True).move(device)
            memory = GlobalMemory(cfg.model.dim, **opt.attention).to(device)
            memory.load_state_dict(weights["memory"])
            if "baseline" not in scores:
                graphs = (build_graph(tr, data.num_entities, data.num_relations, with_pairs=False, time=t)
                          for t, tr in split_by_time(prefix))
                counts, _ = model.build_recurrence_index(graphs, data.num_relations)
                scores["baseline"] = measure(cache, opt.batch_size, filtered=False)
                scores["frequency"] = measure(cache, opt.batch_size, frequency=(model, counts), filtered=False)
                scores["frequency_filtered"] = measure(cache, opt.batch_size, frequency=(model, counts))
            scores[name] = measure(cache, opt.batch_size, memory, filtered=False)
            if split == "train_valid":
                for method, key in (("baseline", "test_baseline_raw"), (name, "test_memory_raw")):
                    diff = scores[method]["all"]["mrr"] - report[key]["all"]["mrr"]
                    if abs(diff) > 0.0001:
                        raise ValueError(f"Raw MRR changed on reload for {folder} ({method})")
        print(path.name, split, {k: round(v["all"]["mrr"] * 100, 3)
                                for k, v in scores.items() if k != "origin"}, flush=True)
    save_json(results, path / "fixed_history.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    evaluate_run(args.backbone, args.data_dir)
