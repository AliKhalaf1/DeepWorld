"""Rebuild the economic decoder comparisons from the per-seed JSON reports."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
NAMES = {
    "baseline": "Frozen RE-GCN",
    "levels": "Current indicators + actor gate",
    "trajectory": "12-month GRU",
    "exposure": "12-month GRU + actor gate",
    "trade": "Trade dependence",
    "aid": "Aid dependence",
    "macro": "Relative GDP and shared price exposure",
    "bilateral": "All bilateral features",
    "full": "GRU + actor gate + bilateral",
    "country": "Country ID + actor gate",
    "country_full": "Country ID + full economics",
    "country_static": "Country ID + frozen economics",
    "country_shuffled": "Country ID + shuffled economics",
    "bilateral_static": "Frozen bilateral features",
    "bilateral_shuffled": "Shuffled bilateral features",
    "full_static": "Full economics, frozen",
    "full_shuffled": "Full economics, shuffled",
    "national_fixed": "Frozen national + current bilateral",
    "bilateral_fixed": "Current national + frozen bilateral",
}
CONTRASTS = [
    ("full", "baseline"), ("full", "exposure"), ("full", "bilateral"),
    ("exposure", "trajectory"), ("exposure", "levels"),
    ("country_full", "country"), ("country_full", "country_static"),
    ("country_full", "country_shuffled"),
    ("full", "full_static"), ("full", "full_shuffled"),
    ("bilateral", "bilateral_static"), ("bilateral", "bilateral_shuffled"),
    ("national_fixed", "full_static"), ("full", "bilateral_fixed"),
    ("full", "national_fixed"), ("bilateral_fixed", "full_static"),
]
GROUPS = ["all", "repeated", "unseen", "domestic", "international", "unmapped"]


def load(folder, name, seed):
    path = folder / f"{name}_seed{seed}" / "results.json"
    r = json.loads(path.read_text(encoding="utf-8"))
    sizes = [r["test"][k]["queries"] for k in GROUPS]
    best = r["best_epoch"]
    hist = r["validation_mrr"]
    if name in ("national_fixed", "bilateral_fixed"):
        a, b = r["origins"][0], r["test_origin"]
        expected = (a, b) if name == "national_fixed" else (b, a)
        if (r["national_origin"], r["bilateral_origin"]) != expected:
            raise ValueError(f"Incorrect mixed cutoffs in {path}")
    if (r["seed"] != seed or r["variant"] != name or r["train_examples"] != 98304
            or len(r["origins"]) != 12 or max(r["origins"]) + 370 > r["valid_origin"]
            or r["test_origin"] != 3646 or r["valid_origin"] != 3242
            or r["feature_origin"] != (r["origins"][0] if name.endswith("_static") else 3646)
            or sizes[:3] != [92318, 55554, 36764] or sum(sizes[3:]) != 92318
            or best != (0 if name == "baseline" else hist.index(max(hist)) + 1)):
        raise ValueError(f"Incompatible run {path}")
    for metric in ("mrr", "hits@1", "hits@3", "hits@10"):
        scores = [r["test"][k][metric] for k in GROUPS]
        for indices in ((1, 2), (3, 4, 5)):
            weighted = sum(sizes[j] * scores[j] for j in indices) / sizes[0]
            if not (0 <= scores[0] <= 1 and abs(weighted - scores[0]) < 1e-6):
                raise ValueError(f"Inconsistent {metric} across subsets in {path}")
    return r


def build(folder, out):
    runs = {k: [load(folder, k, s) for s in SEEDS] for k in NAMES}
    for i in range(len(SEEDS)):
        if len({r[i]["checkpoint_sha256"] for r in runs.values()}) != 1:
            raise ValueError("Cannot pair results from different backbones")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "exposure.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        metrics = ("mrr", "hits@1", "hits@3", "hits@10")
        writer.writerow(["variant", "seed", "epoch", "valid_mrr", "subset", "queries", *metrics])
        for name, reports in runs.items():
            for r in reports:
                for group in GROUPS:
                    scores = r["test"][group]
                    writer.writerow([name, r["seed"], r["best_epoch"], 100 * max(r["validation_mrr"]),
                                     group, scores["queries"], *[100 * scores[k] for k in metrics]])

    def values(name, group="all"):
        return [100 * r["test"][group]["mrr"] for r in runs[name]]

    lines = ["# ICEWS05-15 economic decoder results", "",
             "Filtered multi-step MRR on a 100-point scale. Means and sample standard deviations use three training seeds.",
             "", "| Model | 42 | 43 | 44 | Mean ± SD | Repeated | Unseen | Domestic | International |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, title in NAMES.items():
        vals = values(name)
        cells = [title, *[f"{v:.3f}" for v in vals], f"{mean(vals):.3f} ± {stdev(vals):.3f}"]
        cells.extend(f"{mean(values(name, g)):.3f}" for g in GROUPS[1:-1])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Paired changes in MRR points", "",
                  "| Variant minus comparison | 42 | 43 | 44 | Mean ± SD |",
                  "|---|---:|---:|---:|---:|"])
    for a, b in CONTRASTS:
        delta = [x - y for x, y in zip(values(a), values(b))]
        cells = [f"{NAMES[a]} − {NAMES[b]}", *[f"{v:+.3f}" for v in delta],
                 f"{mean(delta):+.3f} ± {stdev(delta):.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    result = "\n".join(lines) + "\n"
    (out / "exposure_tables.md").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/exposure")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    build(args.runs, args.out)
