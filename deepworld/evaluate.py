"""Ranking metrics: MRR and Hits@1/3/10, raw and time-aware filtered, for entities and relations.

Time-aware filtered: when ranking the true answer of (s, r, ?) on day t, other answers that are
also true on day t are removed from the ranking (RE-GCN's 'filter' metric).
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .data.graphs import add_inverse, build_graph
from .models.regcn import REGCN
FILTERED_OUT = -10000000.0


@dataclass
class EvalDay:
    time: int
    graph: object            # the day's true graph (fed back as history in single-step mode)
    queries: torch.Tensor    # (2n, 3) events plus inverse rows
    ent_filter: tuple        # (rows, cols) of other true answers to hide
    rel_filter: tuple


def _filter_index(queries, answers, key_cols, target_col):
    rows, cols = [], []
    for i, q in enumerate(queries.tolist()):
        others = answers[(q[key_cols[0]], q[key_cols[1]])] - {q[target_col]}
        rows.extend([i] * len(others))
        cols.extend(others)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)


def prepare_days(snapshots, num_entities, num_rels, device):
    """Precompute graphs, queries and filter indices for a split (done once, reused every epoch)."""
    days = []
    for time, triples in snapshots:
        ent_ans, rel_ans = defaultdict(set), defaultdict(set)
        for s, r, o in triples.tolist():
            ent_ans[(s, r)].add(o)
            ent_ans[(o, r + num_rels)].add(s)
            rel_ans[(s, o)].add(r)
            rel_ans[(o, s)].add(r + num_rels)
        queries = add_inverse(torch.from_numpy(triples).long(), num_rels)
        days.append(EvalDay(
            time=time,
            graph=build_graph(triples, num_entities, num_rels, time=time).to(device),
            queries=queries.to(device),
            ent_filter=tuple(t.to(device) for t in _filter_index(queries, ent_ans, (0, 1), 2)),
            rel_filter=tuple(t.to(device) for t in _filter_index(queries, rel_ans, (0, 2), 1)),
        ))
    return days


def rank_of(scores, targets, chunk=1000):
    """1-based rank of each target in its row (sorted descending), as in RE-GCN."""
    ranks = []
    for i in range(0, len(scores), chunk):
        _, order = torch.sort(scores[i:i + chunk], dim=1, descending=True)
        ranks.append((order == targets[i:i + chunk].view(-1, 1)).nonzero()[:, 1] + 1)
    return torch.cat(ranks)


def summarize(ranks):
    ranks = ranks.float()
    return {"mrr": (1.0 / ranks).mean().item(),
            "hits@1": (ranks <= 1).float().mean().item(),
            "hits@3": (ranks <= 3).float().mean().item(),
            "hits@10": (ranks <= 10).float().mean().item()}


def _predicted_graph(queries, ent_scores, topk, num_entities, num_rels, time):
    """Multi-step mode with topk > 0: build the next 'history day' from the model's own top-k answers."""
    top = torch.topk(ent_scores, topk, dim=1).indices.cpu().numpy()
    q = queries.cpu().numpy()
    triples = []
    for (h, r, _), answers in zip(q, top):
        for a in answers:
            triples.append([h, r, a] if r < num_rels else [a, r - num_rels, h])
    return build_graph(np.array(triples, dtype=np.int64), num_entities, num_rels, time=time)


@torch.no_grad()
def evaluate(model, history_graphs, days, static_graph, history_len, num_entities, num_rels,
             multi_step=False, topk=0, return_ranks=False, recurrence_fusion=False):
    """single-step: after each day, its true events join the history (RE-GCN default, 'w. GT' in the paper).
    multi-step:  history stays at the last known days (topk=0) or is extended with predictions (topk>0);
                 this is the setting of the paper's main table.
    recurrence_fusion: mix the model's scores with how often each answer occurred in history_graphs."""
    model.eval()
    window = list(history_graphs[-history_len:])
    ranks = defaultdict(list)
    all_queries = []
    recurrence_index = REGCN.build_recurrence_index(history_graphs, num_rels) if recurrence_fusion else None
    for day in days:
        all_queries.append(day.queries)
        ent_scores, rel_scores = model.predict(window, day.queries, static_graph, recurrence_fusion=recurrence_fusion,
                                               recurrence_index=recurrence_index)
        for kind, scores, target_col, filt in (("ent", ent_scores, 2, day.ent_filter),
                                               ("rel", rel_scores, 1, day.rel_filter)):
            targets = day.queries[:, target_col]
            ranks[f"{kind}_raw"].append(rank_of(scores, targets))
            scores[filt[0], filt[1]] = FILTERED_OUT
            ranks[f"{kind}_filter"].append(rank_of(scores, targets))

        if not multi_step:
            window = window[1:] + [day.graph]
        elif topk > 0:
            pred = _predicted_graph(day.queries, ent_scores, topk, num_entities, num_rels, day.time)
            window = window[1:] + [pred.to(day.queries.device)]

    metrics = {}
    for name, parts in ranks.items():
        for metric, value in summarize(torch.cat(parts)).items():
            metrics[f"{name}_{metric}"] = value
    if return_ranks:  # per-query ranks, aligned with the (subject, relation, object) query rows
        per_query = {name: torch.cat(parts).cpu() for name, parts in ranks.items()}
        return metrics, per_query, torch.cat(all_queries).cpu()
    return metrics


def format_metrics(metrics, kinds=("ent_raw", "ent_filter")):
    lines = []
    for k in kinds:
        lines.append(f"{k:<11} MRR {metrics[f'{k}_mrr']*100:6.2f} | H@1 {metrics[f'{k}_hits@1']*100:6.2f} "
                     f"| H@3 {metrics[f'{k}_hits@3']*100:6.2f} | H@10 {metrics[f'{k}_hits@10']*100:6.2f}")
    return "\n".join(lines)
