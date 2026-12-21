"""Train a model from a config file.

Examples (from the deepworld/ folder, with the regcn conda env active):
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml                       # plain RE-GCN
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on             # + all indicators
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --groups slow
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --indicators weo_gdp_growth,imf_cpi_inflation
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ shuffled       # control: wrong country's data
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --where decoder   # new pairwise decoder module
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --econ on --where decoder --no-same   # ... without the same-country flag
  python -X utf8 scripts/train.py configs/icews18_baseline.yaml --seed 43 --set train.epochs=20
Indicator names and groups: configs/indicators.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepworld.config import load_config  # noqa: E402
from deepworld.train import train  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("config", help="YAML settings file")
parser.add_argument("--seed", type=int, help="override the seed")
parser.add_argument("--name", help="override the experiment name")
parser.add_argument("--econ", choices=["off", "on", "shuffled"], help="economic features mode")
parser.add_argument("--where", choices=["entity", "decoder", "both"],
                    help="where the economy enters: entity = original fusion.py (default), decoder = pair_fusion.py")
parser.add_argument("--no-same", action="store_true",
                    help="decoder module without the same-country flag (econ.pair_same=false; run name gets -nosame)")
parser.add_argument("--groups", help="comma-separated indicator groups, e.g. slow,fast")
parser.add_argument("--indicators", help="comma-separated indicator names (overrides --groups)")
parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any setting, e.g. train.lr=0.0005")
args = parser.parse_args()

overrides = list(args.set)
if args.seed is not None:
    overrides.append(f"seed={args.seed}")
if args.name:
    overrides.append(f"name={args.name}")
if args.econ:
    overrides.append(f'econ.mode="{args.econ}"')
if args.where:
    overrides.append(f"econ.where={args.where}")
if args.no_same:
    overrides.append("econ.pair_same=false")
if args.groups:
    overrides.append(f"econ.groups=[{args.groups}]")
if args.indicators:
    overrides.append(f"econ.indicators=[{args.indicators}]")
train(load_config(args.config, overrides))
