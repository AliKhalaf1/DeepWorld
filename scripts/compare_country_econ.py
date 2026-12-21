"""Compare joint and country-only ICEWS05-15 training at the same seeds."""
import csv
from statistics import mean, stdev

from summarize_controls import METRICS, ROOT, SEEDS, check_memory, read


def load(seed, mode):
    runs = ROOT / "runs"
    suffix = "-slow+fast" if mode == "country_econ" else ""
    name = f"control_ICEWS05-15_his10_lr0.001_econ-{mode}{suffix}_seed{seed}"
    backbone = read(runs / name / "backbone.json")
    path = runs / f"memory_{mode}_{name}" / "results.json"
    report = check_memory(path, seed, mode)
    if (report["config"] != backbone["config"]
            or report["backbone_epoch"] != backbone["best_epoch"]
            or [e["steps"] for e in backbone["history"]] != [3242] * 10
            or len(backbone["indicators"]) != (15 if mode == "country_econ" else 0)
            or len(report["cutoffs"]) != 12
            or any(e["batches"] != 384 for e in report["epochs"])):
        raise ValueError(f"Incomplete or mismatched training for {name}")
    return report


def paired_rows():
    for seed in SEEDS:
        control = load(seed, "country")
        joint = load(seed, "country_econ")
        for key in ("model", "train", "eval"):
            if control["config"][key] != joint["config"][key]:
                raise ValueError(f"Different {key} settings at seed {seed}")
        for key in ("attention", "epochs", "batch_size", "lr", "patience", "horizon_days"):
            if control["settings"][key] != joint["settings"][key]:
                raise ValueError(f"Different memory {key} at seed {seed}")
        for stage in ("test_baseline", "test_memory"):
            for group in ("all", "repeated", "unseen"):
                a, b = control[stage][group], joint[stage][group]
                if a["queries"] != b["queries"]:
                    raise ValueError(f"Different test sets at seed {seed}")
                for metric in METRICS:
                    yield (seed, stage, group, metric, a["queries"], 100 * a[metric],
                           100 * b[metric], 100 * (b[metric] - a[metric]))


if __name__ == "__main__":
    rows = list(paired_rows())
    with (ROOT / "reports/country_econ.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "stage", "group", "metric", "queries", "country",
                         "country_econ", "change_points"])
        writer.writerows(rows)
    for stage in ("test_baseline", "test_memory"):
        for group in ("all", "repeated", "unseen"):
            scores = [r[-3:] for r in rows if r[1:4] == (stage, group, "mrr")]
            a, b, gain = zip(*scores)
            print(f"{stage} {group}   {mean(a):.3f} -> {mean(b):.3f}   "
                  f"paired change {mean(gain):+.3f} ± {stdev(gain):.3f}")
