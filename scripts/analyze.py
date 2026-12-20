"""Break a finished run's test results down by event category and by the subject's country income group.

  python -X utf8 scripts/analyze.py runs/<run folder> [runs/<another> ...]

Writes breakdown.json into each run folder (multi-step and single-step test, plus the
shuffled-at-test variant for econ 'on' runs).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from deepworld.analysis import breakdown, income_groups, load_entity_iso  # noqa: E402
from deepworld.config import _wrap, resolve_path  # noqa: E402
from deepworld.evaluate import evaluate  # noqa: E402
from deepworld.models.fusion import derangement  # noqa: E402
from deepworld.train import SHUFFLE_SEED, build_model, load_everything  # noqa: E402
from deepworld.utils import get_device  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run_dirs", nargs="+")
args = parser.parse_args()

iso_income = income_groups(ROOT / "datasets" / "econ" / "raw" / "wdi_countries.json")
cache = {}
for run_dir in map(Path, args.run_dirs):
    cfg = _wrap(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    device = get_device(cfg.device)
    key = (cfg.dataset, cfg.eval.history_len)
    if key not in cache:
        cache[key] = load_everything(cfg, device)
    data, _, train_graphs, valid_days, test_days, static_graph = cache[key]
    model = build_model(cfg, data).to(device)
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", map_location=device)["model"])
    entity_iso = load_entity_iso(resolve_path("datasets/features"), data.name)
    history = train_graphs + [d.graph for d in valid_days]
    common = dict(history_len=cfg.eval.history_len, num_entities=data.num_entities,
                  num_rels=data.num_relations, return_ranks=True)

    def run(tag):
        out = {}
        for mode, multi in (("multi_step", True), ("single_step", False)):
            _, ranks, queries = evaluate(model, history, test_days, static_graph, multi_step=multi,
                                         topk=cfg.eval.topk, **common)
            out[mode + tag] = breakdown(ranks, queries, data.relation_names, entity_iso, iso_income,
                                        data.num_relations)
        return out

    result = run("")
    if model.fusion is not None and cfg.econ.mode == "on":
        model.fusion.set_country_permutation(derangement(len(model.fusion.country_perm) - 1, SHUFFLE_SEED))
        result.update(run("_shuffled_at_test"))
        model.fusion.set_country_permutation(None)
    (run_dir / "breakdown.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    m = result["multi_step"]
    print(f"{run_dir.name}: " + ", ".join(f"{g} {v['ent_filter_mrr']*100:.2f} (n={v['n']})"
                                          for g, v in m.items() if g.startswith("event:") or g == "all"))
