"""Average finished runs over seeds and print Markdown tables (overall, shuffle test, breakdowns).

  python -X utf8 scripts/summarize.py --dataset ICEWS18 [--out reports/icews18_tables.md]

Runs are grouped by everything in their folder name except the seed.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepworld.analysis import mean_std  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", required=True)
parser.add_argument("--runs", default=str(ROOT / "runs"))
parser.add_argument("--out")
args = parser.parse_args()

groups = defaultdict(list)
paths = list(Path(args.runs).glob("*/results.json"))
if Path(args.runs).resolve() == ROOT / "runs":
    paths.extend((ROOT / "kaggle_out").glob("*/runs/*/results.json"))
for res_path in sorted(paths):
    if res_path.parent.name.endswith("_limited"):
        continue  # the optimizer was resumed and the complete run is reported separately
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if res["config"]["dataset"] != args.dataset or res["config"]["name"] not in ("regcn", "deepworld"):
        continue
    exp = re.sub(r"_seed\d+(_\d+)?$", "", res_path.parent.name)
    bd_path = res_path.parent / "breakdown.json"
    groups[exp].append((res, json.loads(bd_path.read_text(encoding="utf-8")) if bd_path.exists() else None))


def fmt(vals):
    m, s = mean_std([v * 100 for v in vals])
    return f"{m:.2f} ± {s:.2f}" if len(vals) > 1 else f"{m:.2f}"


lines = [f"# {args.dataset}: results (mean ± std over seeds, test set)\n"]
for mode in ("multi_step", "single_step"):
    lines += [f"\n## Overall, {mode.replace('_', '-')} ({'paper main setting' if mode == 'multi_step' else 'ground-truth history'})\n",
              "| experiment | seeds | filt MRR | filt H@1 | filt H@3 | filt H@10 | raw MRR | raw H@10 |",
              "|---|---|---|---|---|---|---|---|"]
    for exp, runs in sorted(groups.items()):
        t = [r["test"][mode] for r, _ in runs]
        lines.append(f"| {exp} | {len(runs)} | " + " | ".join(fmt([x[k] for x in t]) for k in (
            "ent_filter_mrr", "ent_filter_hits@1", "ent_filter_hits@3", "ent_filter_hits@10", "ent_raw_mrr", "ent_raw_hits@10")) + " |")

lines += ["\n## Shuffle test (same trained econ model, countries' features swapped at test time)\n",
          "| experiment | mode | filt MRR real | filt MRR shuffled | drop |", "|---|---|---|---|---|"]
for exp, runs in sorted(groups.items()):
    for mode in ("multi_step", "single_step"):
        key = f"{mode}_shuffled_at_test"
        if all(key in r["test"] for r, _ in runs):
            real = [r["test"][mode]["ent_filter_mrr"] for r, _ in runs]
            shuf = [r["test"][key]["ent_filter_mrr"] for r, _ in runs]
            lines.append(f"| {exp} | {mode} | {fmt(real)} | {fmt(shuf)} | {fmt([a - b for a, b in zip(real, shuf)])} |")

for mode in ("multi_step",):
    lines += [f"\n## Breakdown by event category and subject country group ({mode.replace('_', '-')}, filtered MRR)\n"]
    with_bd = {e: rs for e, rs in groups.items() if all(bd for _, bd in rs)}
    if not with_bd:
        lines.append("(no breakdown.json yet; run scripts/analyze.py)")
        continue
    cats = sorted({g for rs in with_bd.values() for _, bd in rs for g in bd[mode]})
    exps = sorted(with_bd)
    lines += ["| group | n queries | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
    for g in cats:
        n = with_bd[exps[0]][0][1][mode][g]["n"]
        lines.append(f"| {g} | {n} | " + " | ".join(fmt([bd[mode][g]["ent_filter_mrr"] for _, bd in with_bd[e]]) for e in exps) + " |")

text = "\n".join(lines) + "\n"
print(text)
if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
