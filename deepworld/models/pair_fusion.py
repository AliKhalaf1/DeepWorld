"""Decoder-side economic score: an alternative to fusion.py (which nudges entity vectors in the encoder).

For a query (subject s, relation r, ?) and every candidate answer o:
    final score(o) = ConvTransE score(o) + gate[r] * bonus(country(s), country(o), r)

    bonus = w . relu( A x_s + B x_o + R[r] + same * u ) + b
        x_s, x_o : economic rows (values + missing flags) of the subject's and the candidate's
                   country, on the LAST HISTORY DAY (only values already published by then)
        same     : 1 when both are the same known country (domestic event), else 0;
                   use_same=False (config econ.pair_same: false) removes this term, so the module
                   sees only economic rows and the relation (no country-identity input)
        R[r]   : relation embedding, so the economy can mean different things per event type
    gate[r] = sigmoid(g_r), one learned scalar per relation (inverse relations included):
              how much each event type relies on the economy; reported after training.

Why no explicit "gap" input: a linear layer over [x_s ; x_o ; x_s - x_o] equals A x_s + B x_o,
so the gap is already representable (a hidden unit can learn A = -B); the ReLU then makes it
directional, e.g. "subject richer than candidate".

Design choices:
  - Computed per country, not per entity: (queries x 229 countries), then copied to the entities
    of each country. Cheap, and it is the true granularity of the data.
  - Starts as plain RE-GCN: the output layer is zero, so the bonus is 0 before training.
  - Which day: the last history day. Training / single-step: the day before the target day.
    Multi-step: the end of validation (frozen), as a real forecaster would know nothing newer.
  - The table and country lists are non-persistent buffers: rebuilt from datasets/features at load
    time instead of being copied into every checkpoint (about 106 MB per ICEWS05-15 checkpoint).
  - Country 0 = unknown (IGOs, generic names): learned 'unknown' vectors on either side.
  - country_perm: country c reads the row of country perm[c]; same convention and derangement as
    fusion.py, so the shuffled control and shuffle-at-test work the same way.
"""
import numpy as np
import torch
import torch.nn as nn


class PairEconScorer(nn.Module):
    def __init__(self, values, missing, entity_country, times, num_relations, hidden=32, dropout=0.2,
                 use_same=True):
        """
        values, missing: (num_days, num_countries, num_features) arrays; country 0 = unknown
        entity_country:  (num_entities,) country index per entity, 0 = unknown
        times:           dataset time value of each table row
        num_relations:   number of relations R (queries use ids 0..2R-1, inverse included)
        """
        super().__init__()
        x = np.concatenate([values, missing], axis=-1).astype(np.float32)
        self.register_buffer("table", torch.from_numpy(x), persistent=False)
        self.register_buffer("entity_country", torch.as_tensor(entity_country, dtype=torch.long), persistent=False)
        self.register_buffer("country_perm", torch.arange(x.shape[1]), persistent=False)
        self.day_index = {int(t): i for i, t in enumerate(times)}
        self.num_relations = num_relations

        self.subj = nn.Linear(x.shape[-1], hidden)               # A x_s (+ bias)
        self.cand = nn.Linear(x.shape[-1], hidden, bias=False)   # B x_o
        self.rel = nn.Embedding(2 * num_relations, hidden)       # R[r]
        nn.init.normal_(self.rel.weight, std=0.1)
        self.same = nn.Parameter(torch.zeros(hidden)) if use_same else None  # u
        self.unknown_subj = nn.Parameter(torch.zeros(hidden))
        self.unknown_cand = nn.Parameter(torch.zeros(hidden))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)                          # bonus = 0 at the start
        nn.init.zeros_(self.out.bias)
        self.rel_gate = nn.Parameter(torch.zeros(2 * num_relations))  # sigmoid(0) = 0.5
        self.reset_stats()

    def set_country_permutation(self, perm=None):
        """perm over countries 1..C-1 (country 0 = unknown is never moved); None restores identity."""
        n = self.table.shape[1]
        full = torch.arange(n)
        if perm is not None:
            full[1:] = torch.as_tensor(perm, dtype=torch.long) + 1
        self.country_perm.copy_(full.to(self.country_perm.device))

    def reset_stats(self):
        self._abs_sum, self._count = 0.0, 0

    def bonus_abs_mean(self):
        """Average |gate * bonus| over (query, country) pairs since the last reset."""
        return float(self._abs_sum) / max(self._count, 1)

    def relation_gates(self):
        """sigmoid(gate) per relation id (0..2R-1), as a CPU tensor."""
        return torch.sigmoid(self.rel_gate.detach()).cpu()

    def forward(self, queries, time):
        """queries: (Q, >=2) rows of (subject, relation, ...). Returns (Q, num_entities) score bonus."""
        row = self.table[self.day_index[int(time)]][self.country_perm]           # (C, 2F)
        C = row.shape[0]
        known_c = (torch.arange(C, device=row.device) > 0).unsqueeze(1)          # (C, 1)
        cs = self.entity_country[queries[:, 0]]                                  # (Q,)

        q = torch.where((cs > 0).unsqueeze(1), self.subj(row)[cs], self.unknown_subj)
        q = q + self.rel(queries[:, 1])                                          # (Q, H)
        k = torch.where(known_c, self.cand(row), self.unknown_cand)              # (C, H)
        h = q.unsqueeze(1) + k.unsqueeze(0)                                      # (Q, C, H)
        if self.same is not None:
            same = ((cs.unsqueeze(1) == torch.arange(C, device=row.device)) & (cs > 0).unsqueeze(1)).float()
            h = h + same.unsqueeze(2) * self.same
        bonus = self.out(self.drop(torch.relu(h))).squeeze(2)                    # (Q, C)
        bonus = bonus * torch.sigmoid(self.rel_gate[queries[:, 1]]).unsqueeze(1)
        with torch.no_grad():  # kept on the GPU (no sync); read with bonus_abs_mean()
            self._abs_sum = self._abs_sum + bonus.abs().mean()
            self._count += 1
        return bonus[:, self.entity_country]                                     # (Q, E)
