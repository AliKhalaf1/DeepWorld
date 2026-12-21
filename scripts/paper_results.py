"""Build the entity-ranking tables from saved scores. No GPU or model weights needed."""
import argparse
import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from summarize_controls import METRICS, ROOT, read, rows
from summarize_exposure import NAMES, SEEDS, load

RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
LONG = "ICEWS05-15"
SHORT = "ICEWS18"
QUERIES = {LONG: 92318, SHORT: 99090}
# Li et al. (SIGIR 2021), Table 3, entity prediction, raw ranks, in points.
PAPER = {
    (LONG, "multi"): (38.27, 27.43, 43.06, 59.93),
    (SHORT, "multi"): (27.51, 17.82, 31.17, 46.55),
    (LONG, "single"): (46.41, 35.17, 52.76, 67.64),
    (SHORT, "single"): (30.55, 20.00, 34.73, 51.46),
}
FEATURES = {"off": "RE-GCN", "on": "Economics", "shuffled": "Shuffled", "country": "Country ID",
            "country_econ": "Country ID + economics"}
METHODS = {
    "backbone": "Backbone", "memory": "Graph memory", "frequency": "Recurrence",
    "hybrid": "Hybrid", "frequency_fixed": "Recurrence", "hybrid_fixed": "Hybrid",
    "slots64": "64 slots", "local": "Local only", "global": "Global only",
    "economic": "Economic memory",
}


@dataclass(frozen=True)
class Result:
    group: str
    dataset: str
    protocol: str
    ranking: str
    model: str
    seed: int
    values: tuple
    source: str
    alpha: float | str = ""
    parameters: int | str = ""

    @property
    def key(self):
        return self.group, self.dataset, self.protocol, self.ranking


def result(group, model, seed, scores, path, ranking="raw", protocol="multi", dataset=LONG,
           alpha="", parameters=""):
    values = tuple(100 * float(scores[k]) for k in METRICS)
    if not all(0 <= value <= 100 for value in values) or not values[1] <= values[2] <= values[3]:
        raise ValueError(f"Invalid ranking metrics at {path}")
    if int(scores.get("queries", QUERIES[dataset])) != QUERIES[dataset]:
        raise ValueError(f"Expected all test queries at {path}")
    source = path.relative_to(ROOT).as_posix()
    return Result(group, dataset, protocol, ranking, model, seed, values, source, alpha, parameters)


def early_stopping():
    paths = [*RUNS.glob("*/results.json"), *(ROOT / "kaggle_out").glob("*/runs/*/results.json")]
    for path in sorted(paths):
        report = read(path)
        cfg = report.get("config", {})
        if cfg.get("name") not in ("regcn", "baseline_regcn", "deepworld") or "test" not in report:
            continue
        if path.parent.name.endswith("_limited"):
            continue
        group = "legacy" if cfg["name"] == "baseline_regcn" else "early"
        econ = cfg["econ"]
        model = (" + ".join(econ["groups"]).capitalize() if econ["mode"] == "on"
                 else FEATURES[econ["mode"]])
        for split, scores in report["test"].items():
            section = "permuted" if split.endswith("shuffled_at_test") else group
            for ranking, prefix in [("raw", "ent_raw_"), ("filtered", "ent_filter_")]:
                metrics = {k: scores[prefix + k] for k in METRICS}
                yield result(section, model, cfg["seed"], metrics, path, ranking,
                             split.split("_")[0], cfg["dataset"])


def controls():
    for mode, method, seed, alpha, filtered, raw, audit, path in rows(RUNS):
        group = "matched"
        if method in ("local", "global", "slots64"):
            group = "memory"
        elif alpha != "":
            group = "fixed" if method.endswith("_fixed") else "selected"
        model = f"{FEATURES[mode]} / {METHODS[method]}"
        raw_path = path
        if group == "fixed":
            raw_path = path.with_name("fixed_raw.json")
            replay = read(raw_path)
            original = read(path)
            if any(replay[k] != original[k] for k in ("seed", "backbone", "memory_epoch")):
                raise ValueError(f"Checkpoint mismatch at {path}")
            entry = replay[method.split("_")[0]]
            if entry["alpha"] != alpha:
                raise ValueError(f"Wrong recurrence weight at {raw_path}")
            raw = entry["raw"]
        yield result(group, model, seed, raw["all"], raw_path, alpha=alpha)
        yield result(group, model, seed, filtered["all"], path, "filtered", alpha=alpha)
        if audit:
            yield result(group, model, seed, audit["all"], path.with_name("train_only.json"),
                         protocol="train", alpha=alpha)

    for seed in SEEDS:
        for mode in ("country_econ", "on", "shuffled"):
            pattern = ("memory_country_econ_control_*" if mode == "country_econ"
                       else f"global_memory_ablation_*econ-{mode}-*")
            path, = RUNS.glob(f"{pattern}seed{seed}/results.json")
            report = read(path)
            if report["status"] != "Complete" or report["config"]["econ"]["mode"] != mode:
                raise ValueError(f"Incompatible control at {path}")
            stages = {"economic": "test_memory"}
            group = "memory"
            if mode == "country_econ":
                group = "matched"
                stages = {"backbone": "test_baseline", "memory": "test_memory"}
            for method, stage in stages.items():
                model = f"{FEATURES[mode]} / {METHODS[method]}"
                for rank, suffix in [("raw", "_raw"), ("filtered", "")]:
                    yield result(group, model, seed, report[stage + suffix]["all"], path, rank)

        for path in sorted(RUNS.glob(f"ablation_*seed{seed}/fixed_history.json")):
            mode = read(path.with_name("config.json"))["econ"]["mode"]
            scores = read(path)["train"]
            for key, method in [("baseline", "backbone"), ("graph", "memory"), ("economic", "economic"),
                                ("frequency", "frequency_fixed"), ("frequency_filtered", "frequency_fixed")]:
                if key in scores:
                    label = f"{FEATURES[mode]} / {METHODS[method]}"
                    if key.startswith("frequency"):
                        label += " (0.30)"
                    rank = "filtered" if key.endswith("filtered") else "raw"
                    yield result("cutoff", label, seed, scores[key]["all"], path, rank, "train",
                                 alpha=.3 if key.startswith("frequency") else "")


def decoders():
    path = REPORTS / "exposure_raw.csv"
    with path.open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    by_key = {(r["variant"], int(r["seed"])): r for r in raw}
    if len(by_key) != len(raw) or len(raw) != len(SEEDS) * len(NAMES):
        raise ValueError("Expected one raw replay per decoder and seed")
    folder = RUNS / "exposure"
    for name, label in NAMES.items():
        for seed in SEEDS:
            report = load(folder, name, seed)
            params = report["parameters"]
            yield result("decoder", label, seed, by_key[name, seed], path, parameters=params)
            original = folder / f"{name}_seed{seed}" / "results.json"
            yield result("decoder", label, seed, report["test"]["all"], original, "filtered",
                         parameters=params)


def pilot():
    path, = RUNS.glob("global_memory_fresh*/raw_comparison.json")
    scores = read(path)
    original = path.with_name("results.json")
    report = read(original)
    for method in ("baseline", "frequency", "memory"):
        model = {"baseline": "Economics", "frequency": "Economics + recurrence",
                 "memory": "Economics + learned memory"}[method]
        for key, protocol in [("train_only", "train"), ("train_plus_valid", "multi")]:
            yield result("pilot", model, scores["seed"], scores[key][method], path, protocol=protocol)
        yield result("pilot", model, scores["seed"], report["test_" + method]["all"], original, "filtered")


def collect():
    tables = defaultdict(lambda: defaultdict(list))
    for source in (early_stopping, controls, decoders, pilot):
        for row in source():
            tables[row.key][row.model].append(row)
    for key, models in tables.items():
        expected = {"legacy": (43,), "pilot": (42,)}.get(key[0], SEEDS)
        for model, records in models.items():
            records.sort(key=lambda r: r.seed)
            if tuple(r.seed for r in records) != expected:
                raise ValueError(f"Missing or duplicate seed in {key}, {model}")
            if len({r.parameters for r in records}) != 1:
                raise ValueError(f"Inconsistent decoder size for {model}")
    return tables


TITLES = {
    "early": "Early stopping",
    "matched": "Ten-epoch backbones and graph memory",
    "selected": "Validation-selected recurrence weights",
    "fixed": "Fixed recurrence weight of 0.30",
    "memory": "Memory ablations",
    "decoder": "Economic decoders on frozen RE-GCN",
    "cutoff": "Earlier history cutoff",
    "permuted": "Country assignments shuffled only at test",
    "legacy": "Separate 40-epoch baseline",
    "pilot": "One-epoch pilot",
}
PROTOCOLS = {"multi": "multi-step", "single": "single-step", "train": "multi-step, training history only"}


def cells(records):
    for column in zip(*(r.values for r in records)):
        value = f"{mean(column):.2f}"
        if len(column) > 1:
            value += f" ± {stdev(column):.2f}"
        yield value


def highlights(tables):
    baseline = tables["matched", LONG, "multi", "raw"]
    selected = tables["selected", LONG, "multi", "raw"]
    decoder = tables["decoder", LONG, "multi", "raw"]
    rows = [
        ["RE-GCN (Li et al., Table 3)", *[f"{v:.2f}" for v in PAPER[LONG, "multi"]]],
        ["RE-GCN, our ten-epoch baseline", *cells(baseline["RE-GCN / Backbone"])],
    ]
    for name in ("RE-GCN", "Economics", "Country ID"):
        rows.append([name + " + hybrid", *cells(selected[name + " / Hybrid"])])
    yield ("ICEWS05-15 · Validation-selected hybrids · multi-step · raw",
           ["Configuration", "MRR", "Hits@1", "Hits@3", "Hits@10"], rows)

    pairs = [
        ("Graph memory vs plain RE-GCN", baseline["RE-GCN / Graph memory"],
         baseline["RE-GCN / Backbone"]),
        ("Recurrence vs plain RE-GCN", selected["RE-GCN / Recurrence"],
         baseline["RE-GCN / Backbone"]),
        ("Country ID hybrid vs country ID recurrence", selected["Country ID / Hybrid"],
         selected["Country ID / Recurrence"]),
        ("Economic hybrid vs country ID hybrid", selected["Economics / Hybrid"],
         selected["Country ID / Hybrid"]),
        ("Country ID + economics vs country ID, both with memory",
         baseline["Country ID + economics / Graph memory"], baseline["Country ID / Graph memory"]),
        ("Full economic decoder vs frozen RE-GCN", decoder[NAMES["full"]], decoder[NAMES["baseline"]]),
        ("Full economic decoder vs the same decoder with frozen inputs",
         decoder[NAMES["full"]], decoder[NAMES["full_static"]]),
    ]
    changes = []
    for name, left, right in pairs:
        # collect() enforces exactly one result per seed and sorts each series.
        delta = [a.values[0] - b.values[0] for a, b in zip(left, right, strict=True)]
        changes.append([name, *(f"{d:+.2f}" for d in delta), f"{mean(delta):+.2f} ± {stdev(delta):.2f}"])
    yield ("ICEWS05-15 · Paired differences in multi-step raw MRR points",
           ["Paired comparison", "Seed 42", "Seed 43", "Seed 44", "Mean change ± SD"], changes)


def table(key, models):
    group, dataset, protocol, ranking = key
    heading = f"{dataset} · {TITLES[group]} · {PROTOCOLS[protocol]} · {ranking}"
    extra = {"decoder": ["Added parameters"], "selected": ["α (42 / 43 / 44)"]}.get(group, [])
    header = ["Configuration", *extra, "MRR", "Hits@1", "Hits@3", "Hits@10"]
    body = []
    if group == "early" and ranking == "raw":
        body.append(["RE-GCN (Li et al., Table 3)", *[f"{x:.2f}" for x in PAPER[dataset, protocol]]])
    names = list(models)
    if group in ("early", "permuted"):
        names = [x for x in ("RE-GCN", "Slow", "Fast", "Slow + fast", "Shuffled") if x in models]
        if len(names) != len(models):
            raise ValueError(f"Unrecognized configuration in {key}")
    for name in names:
        records = models[name]
        values = [name]
        if group == "decoder":
            values.append(f"{records[0].parameters:,}")
        if group == "selected":
            values.append(" / ".join(f"{r.alpha:.2f}" for r in records))
        body.append([*values, *cells(records)])
    return heading, header, body


def markdown(heading, header, body):
    rows = [header, ["---"] + ["---:"] * (len(header) - 1), *body]
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    return f"**{heading}**\n\n" + "\n".join(lines)


def latex(heading, header, body):
    def line(row):
        text = " & ".join(row).replace("±", r"$\pm$").replace("α", r"$\alpha$")
        return text + r" \\"

    dataset, experiment, *protocol = heading.split(" · ")
    title = f"{experiment} on {dataset}"
    if protocol:
        title += f" ({protocol[0]}, {protocol[1]} ranks)"
    if "pilot" in title:
        title += ". Seed 42 only"
    elif "Separate 40-epoch" in title:
        title += ". Seed 43 only"
    elif "Paired differences" not in title:
        title += r". Mean $\pm$ sample SD across three seeds (scores $\times 100$)"
        if any("Li et al." in row[0] for row in body):
            title += " except the published reference"
    return "\n".join([
        r"\begin{table*}[htbp]", r"\centering\small", r"\caption{" + title + ".}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\hline", line(header), r"\hline", *(line(row) for row in body),
        r"\hline", r"\end{tabular}}", r"\end{table*}", "",
    ])


def per_seed(tables):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["experiment", "dataset", "protocol", "ranking", "model", "seed", "queries",
                     "alpha", "added_decoder_parameters", *METRICS, "source"])
    for key in sorted(tables):
        for records in tables[key].values():
            for r in records:
                writer.writerow([*key, r.model, r.seed, QUERIES[r.dataset], r.alpha, r.parameters,
                                 *(f"{x:.8f}" for x in r.values), r.source])
    return output.getvalue()


def outputs():
    tables = collect()
    included = set()
    tex = [r"% Requires graphicx. Entity scores x 100, mean and sample SD over seeds 42, 43, 44.",
           r"% Pilot (42), separate baseline (43) and Li et al. (SIGIR 2021) are single values.",
           r"% Cite Li et al., Temporal Knowledge Graph Reasoning Based on Evolutional Representation Learning.",
           r"% See https://arxiv.org/pdf/2104.10353#page=7 for their Table 3.", ""]

    main, paired = highlights(tables)
    tex.extend([latex(*main), latex(*paired)])

    def render(match):
        blocks = []
        for token in match[1].split():
            key = tuple(token.split("/"))
            if key in included or key not in tables:
                raise ValueError(f"Unknown or duplicated table: {token}")
            included.add(key)
            data = table(key, tables[key])
            blocks.append(markdown(*data))
            tex.append(latex(*data))
        return match[0].split("\n", 1)[0] + "\n\n" + "\n\n".join(blocks) + "\n\n<!-- end tables -->"

    path = ROOT / "README.md"
    text = re.sub(r"<!-- tables: (.*?) -->\n.*?<!-- end tables -->", render,
                  path.read_text(encoding="utf-8"), flags=re.S)
    for label, data in [("main", main), ("paired", paired)]:
        pattern = f"<!-- {label} -->\n.*?<!-- end {label} -->"
        block = f"<!-- {label} -->\n\n{markdown(*data)}\n\n<!-- end {label} -->"
        text, count = re.subn(pattern, block, text, flags=re.S)
        if count != 1:
            raise ValueError(f"Expected one {label} table in the README")
    if included != set(tables):
        raise ValueError(f"Tables missing from README: {set(tables) - included}")
    return {path: text, REPORTS / "model_results.csv": per_seed(tables),
            REPORTS / "paper_tables.tex": "\n".join(tex)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if generated files are stale")
    args = parser.parse_args()
    for path, content in outputs().items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Out of date: {path}")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))
