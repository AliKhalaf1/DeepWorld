"""Break test results down by event category and by the subject's country group."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .evaluate import summarize


def event_category(relation_name):
    """CAMEO-based groups requested in the project plan (None = other)."""
    r = relation_name.replace("_", " ").lower()
    if "cooperate economically" in r or "economic cooperation" in r:
        return "economic_cooperation"
    if "sanction" in r or "embargo" in r:
        return "sanctions"
    if " aid" in r or r.startswith("aid") or "assistance" in r:
        return "aid"
    if r.startswith("threaten"):  # threats are CAMEO 13, not protest (14)
        return None
    is_protest = ("protest" in r or r.startswith("demonstrate or rally") or r.startswith("demonstrate for")
                  or "hunger strike" in r or "strike or boycott" in r or "political dissent" in r
                  or "obstruct passage" in r)
    return "protests" if is_protest else None


def income_groups(wdi_countries_json):
    _, rows = json.loads(Path(wdi_countries_json).read_text(encoding="utf-8"))
    return {r["id"]: r["incomeLevel"]["value"] for r in rows if r["incomeLevel"]["value"] != "Aggregates"}


def breakdown(per_query_ranks, queries, relation_names, entity_iso, iso_income, num_rels):
    """per_query_ranks: {'ent_raw': tensor, 'ent_filter': tensor, ...}; queries: (Q, 3) (subject, rel, object)."""
    rel = queries[:, 1].numpy() % num_rels           # inverse queries share the category of their relation
    subj = queries[:, 0].numpy()
    obj = queries[:, 2].numpy()
    cat_of_rel = [event_category(n) for n in relation_names]
    groups = defaultdict(list)
    for i in range(len(queries)):
        groups["all"].append(i)
        c = cat_of_rel[rel[i]]
        if c:
            groups[f"event:{c}"].append(i)
        iso = entity_iso[subj[i]]
        groups["subject:" + (iso_income.get(iso, "Not classified") if iso else "no country")].append(i)
        other = entity_iso[obj[i]]  # the answer's country: is this event between two countries?
        groups["pair:" + ("unknown" if not (iso and other) else "domestic" if iso == other else "cross_border")].append(i)
    out = {}
    for g, idx in sorted(groups.items()):
        idx = torch.tensor(idx)
        out[g] = {"n": len(idx),
                  **{f"{k}_{m}": v for k in ("ent_filter", "ent_raw") for m, v in summarize(per_query_ranks[k][idx]).items()}}
    return out


def load_entity_iso(features_dir, dataset):
    with open(Path(features_dir) / dataset / "entity_country.csv", encoding="utf-8") as f:
        return [r["iso3"] for r in csv.DictReader(f)]


def mean_std(values):
    a = np.array(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
