"""Build the entity->country lookup and the leakage-safe economic table for a dataset.

  python scripts/build_features.py --dataset ICEWS18
  python scripts/build_features.py --dataset ICEWS05-15

Writes to datasets/features/<dataset>/:
  entity_country.csv   entity id, name, ISO3 code, rule used      (open it to audit the mapping)
  econ_table.npz/.json standardised values + missing flags + leakage audit + coverage
  report.json          mapping and feature coverage summary
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from deepworld.data.dataset import load_dataset  # noqa: E402
from deepworld.features.country_map import build_country_map  # noqa: E402
from deepworld.features.econ_table import build_econ_table, save_table  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset", default="ICEWS18")
args = parser.parse_args()

data = load_dataset(ROOT / "datasets", args.dataset)
out = ROOT / "datasets" / "features" / args.dataset
out.mkdir(parents=True, exist_ok=True)

cmap = build_country_map(data.entity_names, ROOT / "datasets" / "icews_dictionaries")
cmap.save_csv(out / "entity_country.csv", data.entity_names)

catalogue = yaml.safe_load((ROOT / "configs" / "indicators.yaml").read_text(encoding="utf-8"))
times = sorted(set(np.concatenate([data.train[:, 3], data.valid[:, 3], data.test[:, 3]]).tolist()))
table = build_econ_table(args.dataset, times, int(data.train[:, 3].max()), cmap.countries, catalogue,
                         ROOT / "datasets" / "econ" / "raw")
save_table(table, out / "econ_table.npz")

report = {
    "dataset": args.dataset,
    "date_range": [table["dates"][0], table["dates"][-1]],
    "country_mapping": cmap.coverage(),
    "test_event_coverage": cmap.event_coverage(data.test),
    "indicators": {n: {**table["stats"][n], **(table["audit"][n] or {})} for n in table["indicators"]},
}
(out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

print(f"{args.dataset}: {report['date_range'][0]} .. {report['date_range'][1]}")
cov = report["country_mapping"]
print(f"entities mapped: {cov['mapped']}/{cov['entities']} ({cov['mapped_share']:.1%}) to {cov['countries']} countries")
print(f"test events with known subject country: {report['test_event_coverage']['subject']:.1%}")
print(f"{'indicator':<22} {'cov train':>9} {'cov test':>9} {'min days after avail':>21} {'median age (days)':>18}")
for n, r in report["indicators"].items():
    print(f"{n:<22} {r['coverage_train']:>9.1%} {r['coverage_test']:>9.1%} "
          f"{r.get('min_days_after_availability', 'n/a'):>21} {r.get('median_days_since_period_end', float('nan')):>18.0f}")
