"""Fixed-origin sparse event retrieval and an optional residual for ConvTransE."""
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn


HISTORY_FEATURES = 10


class Events(NamedTuple):
    objects: torch.Tensor
    relations: torch.Tensor
    features: torch.Tensor
    mask: torch.Tensor

    def select(self, rows):
        return Events(*(x[rows] for x in self))


def _groups(keys):
    """Count each key and find its last row in chronological order."""
    ids, first, counts = np.unique(keys[::-1], return_index=True, return_counts=True)
    return ids, counts, len(keys) - 1 - first


def _top(groups, counts, age, queries, k):
    """Rank within each sorted group, then take up to k rows per query."""
    priority = np.log1p(counts) - 0.55 * np.log1p(age)
    order = np.lexsort((-priority, groups))
    start = np.searchsorted(groups, queries)
    end = np.searchsorted(groups, queries, side="right")
    positions = start[:, None] + np.arange(k)
    return order[positions.clip(max=len(order) - 1)], positions < end[:, None]


class HistoricalIndex:
    """Counts and latest events for directed triples and pairs before cutoff."""

    def __init__(self, quads, cutoff, num_entities, num_relations):
        self.origin = cutoff - 1
        self.num_entities = num_entities
        self.num_relations = 2 * num_relations
        if np.any(np.diff(quads[:, 3]) < 0):
            raise ValueError("Expected chronological history")

        # Interleave inverse edges so both directions stay in time order.
        end = np.searchsorted(quads[:, 3], cutoff)
        s, r, o, t = quads[:end].astype(np.int64, copy=False).T
        src = np.stack((s, o), axis=1).ravel()
        dst = np.stack((o, s), axis=1).ravel()
        self.relations = np.stack((r, r + num_relations), axis=1).ravel()
        self.age = self.origin - np.repeat(t, 2)

        pairs = src * num_entities + dst
        facts = (src * self.num_relations + self.relations) * num_entities + dst
        self.facts, self.fact_count, self.last_fact = _groups(facts)
        self.pairs, self.pair_count, self.last_pair = _groups(pairs)

        self.degree = np.bincount(dst, minlength=num_entities)
        self.recent = np.bincount(dst[self.age < 180], minlength=num_entities)
        self.last_seen_age = np.full(num_entities, cutoff, dtype=np.int64)
        np.minimum.at(self.last_seen_age, dst, self.age)

    def repeated(self, triples):
        """For evaluation only, check the full history before truncation."""
        s, r, o = triples.astype(np.int64, copy=False).T
        return np.isin((s * self.num_relations + r) * self.num_entities + o, self.facts)

    def _candidates(self, subjects, relations, k):
        """Take exact matches first, then fill free slots with other neighbors."""
        keys = subjects * self.num_relations + relations
        facts, exact = _top(self.facts // self.num_entities, self.fact_count,
                            self.age[self.last_fact], keys, k)
        pairs, neighbors = _top(self.pairs // self.num_entities, self.pair_count,
                                self.age[self.last_pair], subjects, k)

        # An object already covered by the query relation gets only one slot.
        objects = self.pairs[pairs] % self.num_entities
        neighbors &= ~np.isin(keys[:, None] * self.num_entities + objects, self.facts)
        valid = np.concatenate((exact, neighbors), axis=1)
        exact_objects = self.facts[facts] % self.num_entities
        exact_keys = subjects[:, None] * self.num_entities + exact_objects
        exact_pairs = np.searchsorted(self.pairs, exact_keys).clip(max=len(self.pairs) - 1)
        pair_ids = np.concatenate((exact_pairs, pairs), axis=1)

        # Stable compaction keeps both rankings intact and moves padding to the end.
        rows = np.arange(len(keys))[:, None]
        slots = np.argsort(~valid, axis=1, kind="stable")[:, :k]
        mask = valid[rows, slots]
        is_exact = (slots < k) & mask
        fact = facts[rows, slots.clip(max=k - 1)]
        pair = pair_ids[rows, slots]
        event = np.where(is_exact, self.last_fact[fact], self.last_pair[pair])
        count = np.where(is_exact, self.fact_count[fact], 0)
        return pair, event, count, mask

    def retrieve(self, queries, k=32):
        """Look up (subject, relation) keys without using target objects."""
        if not 1 <= k <= 64:
            raise ValueError("Expected 1 to 64 memory slots")
        subjects, relations = queries.astype(np.int64, copy=False).T
        if not len(self.age):
            ids = torch.zeros(len(queries), k, dtype=torch.long)
            return Events(ids, ids, torch.zeros(len(queries), k, HISTORY_FEATURES), ids.bool())

        pair, event, count, mask = self._candidates(subjects, relations, k)
        objects = self.pairs[pair] % self.num_entities
        last = self.last_pair[pair]
        total = self.pair_count[pair]
        # Column order is part of the saved memory checkpoint.
        features = np.stack([
            count > 0, np.log1p(count), np.log1p(self.age[event]),
            np.log1p(total), np.log1p(self.age[last]), count / total,
            np.log1p(self.degree[objects]), np.log1p(self.recent[objects]),
            np.log1p(self.last_seen_age[objects]), self.relations[last] == relations[:, None],
        ], axis=-1).astype(np.float32)
        return Events(*(torch.from_numpy(x) for x in (objects, self.relations[event], features, mask)))


@torch.no_grad()
def economic_similarity(fusion, origin):
    """Cosine of observed standardized indicators, plus a flag for shared coverage."""
    table = fusion.table[fusion.day_index[origin]]
    values, missing = table.chunk(2, dim=-1)
    observed = 1 - missing
    norm = values.square() @ observed.T
    cosine = (values @ values.T) / (norm * norm.T).clamp_min(1e-12).sqrt()
    return torch.stack((cosine, (observed @ observed.T > 0).float()), dim=-1)


class GlobalMemory(nn.Module):
    """One masked attention layer, with dense and event-specific residuals."""

    def __init__(self, embedding_dim, dim=64, heads=2, dropout=0.1, residual="both"):
        super().__init__()
        if dim % heads:
            raise ValueError("Attention width must be divisible by heads")
        if residual not in ("both", "local", "global"):
            raise ValueError("Expected both, local or global residual")
        self.residual = residual
        self.heads = heads
        self.scale = math.sqrt(embedding_dim)
        self.query = nn.Linear(2 * embedding_dim + 1, dim)
        stats = HISTORY_FEATURES + 2 + 1  # economic similarity, coverage and relative logit
        self.kv = nn.Linear(2 * embedding_dim + stats, 2 * dim)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(2 * dim, 1)
        self.local = nn.Sequential(nn.Linear(3 * dim + heads + stats, dim), nn.SiLU(),
                                   nn.Dropout(dropout), nn.Linear(dim, 1))
        self.global_out = nn.Linear(dim, embedding_dim, bias=False)
        for layer in (self.local[-1], self.global_out):
            nn.init.zeros_(layer.weight)
        if residual == "local":
            self.global_out.requires_grad_(False)
        elif residual == "global":
            self.local.requires_grad_(False)
        nn.init.zeros_(self.local[-1].bias)

    def _attend(self, query, keys, values, mask):
        heads = (self.heads, -1)
        q = query.unflatten(-1, heads)
        k = keys.unflatten(-1, heads)
        v = values.unflatten(-1, heads)
        scores = (q[:, None] * k).sum(-1).float() / math.sqrt(q.size(-1))

        # All-padding rows need a finite softmax and zero context.
        valid = mask.unsqueeze(-1)
        weights = scores.masked_fill(~valid, -1e9).softmax(dim=1) * valid
        context = (self.drop(weights).unsqueeze(-1) * v).sum(dim=1)
        return context.flatten(1), weights

    def forward(self, logits, ent, rel, queries, horizon, events, econ=None):
        """Add a gated correction to the frozen logits for every candidate."""
        objects, past_relations, features, mask = events
        subjects, relations = queries.unbind(1)
        gap = torch.log1p(horizon.float()).unsqueeze(1)
        query = self.query(torch.cat((ent[subjects] * self.scale, rel[relations] * self.scale, gap), dim=-1))

        if econ is None:
            compatibility = features.new_zeros(*objects.shape, 2)
        else:
            countries, similarity = econ
            compatibility = similarity[countries[subjects, None], countries[objects]]
        relative = logits.gather(1, objects) - logits.amax(1, keepdim=True)
        stats = torch.cat((features, compatibility, relative.unsqueeze(-1)), dim=-1)
        history = torch.cat((ent[objects] * self.scale, rel[past_relations] * self.scale, stats), dim=-1)
        keys, values = self.kv(history).chunk(2, dim=-1)
        context, weights = self._attend(query, keys, values, mask)

        joint = torch.cat((query, context), dim=-1)
        gate = self.gate(joint).float().sigmoid() * mask.any(dim=1, keepdim=True)
        if self.residual == "global":
            return logits + gate * (self.global_out(context) @ ent.T).float()
        per_event = joint[:, None].expand(-1, objects.size(1), -1)
        inputs = torch.cat((per_event, values, weights, stats), dim=-1)
        local = self.local(inputs).squeeze(-1).float().masked_fill(~mask, 0)

        # Context scores every entity. Only retrieved objects get a second correction.
        residual = (torch.zeros_like(logits) if self.residual == "local"
                    else (self.global_out(context) @ ent.T).float())
        return logits + gate * residual.scatter_add(1, objects, local)
