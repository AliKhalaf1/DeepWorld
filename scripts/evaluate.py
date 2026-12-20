"""Re-test a finished run's best checkpoint (both single-step and multi-step).

Example:
  python scripts/evaluate.py runs/baseline_regcn_ICEWS18_his3_lr0.001_econ-off_seed42
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from deepworld.config import _wrap  # noqa: E402
from deepworld.evaluate import format_metrics  # noqa: E402
from deepworld.train import build_model, load_everything, test_both_modes  # noqa: E402
from deepworld.utils import get_device  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run_dir", help="a folder inside runs/")
parser.add_argument("--recurrence-fusion", action="store_true",
                    help="test with recurrence fusion too (and without); saves results_recfuse.json in run_dir")
args = parser.parse_args()

run_dir = Path(args.run_dir)
cfg = _wrap(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
if args.recurrence_fusion:
    cfg.eval.recurrence_fusion = True
device = get_device(cfg.device)
data, _, train_graphs, valid_days, test_days, static_graph = load_everything(cfg, device)
model = build_model(cfg, data).to(device)
ckpt = torch.load(run_dir / "checkpoint.pt", map_location=device)
model.load_state_dict(ckpt["model"])
results = test_both_modes(model, cfg, data, train_graphs + [d.graph for d in valid_days], test_days, static_graph)
for mode, metrics in results.items():
    print(f"TEST ({mode}, epoch {ckpt['epoch']}):\n{format_metrics(metrics)}\n")
if args.recurrence_fusion:
    (run_dir / "results_recfuse.json").write_text(json.dumps({"epoch": ckpt["epoch"], "test": results}, indent=2))
