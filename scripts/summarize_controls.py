"""Collect paired ICEWS05-15 results. Requires metrics only, no model weights."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
METRICS = ("mrr", "hits@1", "hits@3", "hits@10")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_memory(path, seed, mode, trial="both"):
    report = read(path)
    opt = report["settings"]
    cfg = report["config"]
    residual = trial if trial in ("local", "global") else "both"
    if (report["status"] != "Complete" or report["baseline_error_points"] > 0.01
            or opt["memory_econ"] or opt["seed"] != seed or cfg["seed"] != seed
            or cfg["econ"]["mode"] != mode or opt["events"] != (64 if trial == "slots64" else 32)
            or opt["attention"].get("residual", "both") != residual):
        raise ValueError(f"Incompatible memory run {path}")
    return report


def rows(runs):
    for seed in SEEDS:
        for mode in ("off", "country", "shuffled", "on"):
            prefix = "control" if mode == "country" else "ablation"
            tag = mode + ("-slow+fast" if mode in ("on", "shuffled") else "")
            backbone = f"{prefix}_ICEWS05-15_his10_lr0.001_econ-{tag}_seed{seed}"
            history = read(runs / backbone / "backbone.json")["history"]
            if [row["steps"] for row in history] != [3242] * 10:
                raise ValueError(f"Expected ten complete epochs in {backbone}")
            folder = {"country": f"memory_country_{backbone}",
                      "shuffled": f"memory_shuffled_shuffled{seed}"}.get(mode, f"graph_memory_{backbone}")
            path = runs / folder / "results.json"
            report = check_memory(path, seed, mode)
            for method, key in (("backbone", "test_baseline"), ("memory", "test_memory")):
                yield mode, method, seed, "", report[key], report[key + "_raw"], None, path

            if mode == "on":
                econ_mrr = report["test_baseline"]["all"]["mrr"]
            path = runs / f"hybrid_{backbone}" / "scores.json"
            mixture = read(path)
            audit = read(path.with_name("train_only.json"))
            for record in (mixture, audit):
                if (record["seed"] != seed or record["backbone"] != backbone
                        or record["memory_epoch"] != report["best_epoch"]):
                    raise ValueError(f"Checkpoint mismatch in {path.parent}")
            for method in ("frequency", "hybrid"):
                r = mixture[method]
                best = max(r["validation"], key=r["validation"].get)
                if float(best) != r["alpha"] or audit[method]["alpha"] != r["alpha"]:
                    raise ValueError(f"Validation selection mismatch in {path}")
                yield mode, method, seed, r["alpha"], r["filtered"], r["raw"], audit[method]["raw"], path
                yield mode, method + "_fixed", seed, .3, r["fixed_0.3"], None, None, path

        for trial in ("slots64", "local", "global"):
            path = runs / f"memory_{trial}_on{seed}" / "results.json"
            r = check_memory(path, seed, "on", trial)
            if abs(r["test_baseline"]["all"]["mrr"] - econ_mrr) > .0001:
                raise ValueError(f"Unmatched residual control in {path}")
            yield "on", trial, seed, "", r["test_memory"], r["test_memory_raw"], None, path


def percent(result, group="all", metric="mrr"):
    return round(100 * result[group][metric], 6) if result else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/controls.csv")
    args = parser.parse_args()
    table = []
    groups = {}
    for mode, method, seed, alpha, filtered, raw, earlier, path in rows(args.runs):
        if any(scores and scores["all"]["queries"] != 92318 for scores in (filtered, raw, earlier)):
            raise ValueError(f"Wrong test size in {path}")
        metrics = [percent(filtered, metric=k) for k in METRICS]
        table.append([mode, method, seed, alpha, *metrics, percent(filtered, "repeated"),
                      percent(filtered, "unseen"), percent(raw), percent(earlier),
                      (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()])
        groups.setdefault((mode, method), []).append(metrics[0])

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["features", "method", "seed", "alpha", *METRICS, "repeated_mrr",
                         "unseen_mrr", "raw_mrr", "train_only_raw_mrr", "source"])
        writer.writerows(table)
    for (mode, method), values in groups.items():
        print(f"{mode:9s} {method:16s} {mean(values):.3f} ± {stdev(values):.3f}")


if __name__ == "__main__":
    main()
