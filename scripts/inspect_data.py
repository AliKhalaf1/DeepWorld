"""Print a dataset's size, some events as readable text, and how many entities map to a country.

Examples:
  python scripts/inspect_data.py
  python scripts/inspect_data.py --dataset ICEWS05-15 --split test --n 20
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepworld.config import resolve_path  # noqa: E402
from deepworld.data.dataset import load_dataset, split_by_time  # noqa: E402
from deepworld.features.country_map import build_country_map  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", default="ICEWS18")
parser.add_argument("--data-dir", default="datasets")
parser.add_argument("--split", default="train", choices=["train", "valid", "test"])
parser.add_argument("--n", type=int, default=10, help="number of events to print")
args = parser.parse_args()

data = load_dataset(resolve_path(args.data_dir), args.dataset)
print(f"{data.name}: {data.num_entities} entities, {data.num_relations} relations, "
      f"{data.num_words} words in the static graph")
for name in ("train", "valid", "test"):
    quads = getattr(data, name)
    days = split_by_time(quads)
    print(f"  {name:<5} {len(quads):>8} events over {len(days):>4} days (time {quads[0, 3]} .. {quads[-1, 3]})")

print(f"\nFirst {args.n} events of {args.split}:")
for s, r, o, t in getattr(data, args.split)[: args.n]:
    print(f"  day {t:>5}: {data.entity_names[s]}  --[{data.relation_names[r]}]-->  {data.entity_names[o]}")

cmap = build_country_map(data.entity_names, ROOT / "datasets" / "icews_dictionaries")
cov = cmap.coverage()
print(f"\nCountry mapping: {cov['mapped']}/{cov['entities']} entities ({cov['mapped_share']:.1%}) "
      f"mapped to {cov['countries']} countries; the rest are 'unknown'.")
print("Most common countries:", ", ".join(f"{c} ({k})" for c, k in cmap.top_countries(10)))
