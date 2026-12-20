"""Turn a day's events into a graph the model can use (pure PyTorch, no DGL)."""
from dataclasses import dataclass, fields, replace
from typing import Optional

import numpy as np
import torch


@dataclass
class RelGraph:
    num_nodes: int
    src: torch.Tensor          # (E,) edge source node
    dst: torch.Tensor          # (E,) edge destination node
    rel: torch.Tensor          # (E,) relation id; inverse edges use id + num_rels
    norm: torch.Tensor         # (N, 1) 1 / in-degree (1 for nodes with no incoming edge)
    has_in_edge: torch.Tensor  # (N,) bool
    # For RE-GCN's relation update: which (relation, entity) pairs occur that day.
    pair_rel: Optional[torch.Tensor] = None
    pair_ent: Optional[torch.Tensor] = None
    pair_count: Optional[torch.Tensor] = None  # (2R,) number of entities per relation
    time: int = -1

    def to(self, device):
        moved = {f.name: getattr(self, f.name).to(device)
                 for f in fields(self) if isinstance(getattr(self, f.name), torch.Tensor)}
        return replace(self, **moved)


def build_graph(triples, num_nodes, num_rels, with_pairs=True, time=-1):
    """triples: (n, 3) array of (subject, relation, object). Adds an inverse edge for every event."""
    s, r, o = triples[:, 0], triples[:, 1], triples[:, 2]
    src = torch.from_numpy(np.concatenate([s, o])).long()
    dst = torch.from_numpy(np.concatenate([o, s])).long()
    rel = torch.from_numpy(np.concatenate([r, r + num_rels])).long()

    in_deg = torch.bincount(dst, minlength=num_nodes).float()
    has_in_edge = in_deg > 0
    norm = (1.0 / in_deg.clamp(min=1)).view(-1, 1)

    g = RelGraph(num_nodes, src, dst, rel, norm, has_in_edge, time=time)
    if with_pairs:
        pairs = np.unique(np.stack([np.concatenate([r, r, r + num_rels, r + num_rels]),
                                    np.concatenate([s, o, s, o])], axis=1), axis=0)
        g.pair_rel = torch.from_numpy(pairs[:, 0]).long()
        g.pair_ent = torch.from_numpy(pairs[:, 1]).long()
        g.pair_count = torch.bincount(g.pair_rel, minlength=2 * num_rels).float()
    return g


def build_static_graph(dataset):
    """Entity-word graph: entity nodes 0..E-1, word nodes E..E+W-1."""
    triples = dataset.static_triples.copy()
    triples[:, 2] += dataset.num_entities
    return build_graph(triples, dataset.num_entities + dataset.num_words,
                       dataset.num_static_rels, with_pairs=False)


def add_inverse(triples, num_rels):
    """(s, r, o) -> rows for (s, r, ?) and (o, r + R, ?), so both directions are predicted."""
    inverse = triples[:, [2, 1, 0]].clone()
    inverse[:, 1] += num_rels
    return torch.cat([triples, inverse])
