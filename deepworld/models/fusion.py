"""Gated fusion of country-level economic indicators into entity vectors (the project's contribution).

For each history day t and entity e with country c(e):
    x      = [indicators(t, c(e)) ; missing flags(t, c(e))]   only values already published on day t
    z      = MLP(x)                                           projected to the embedding size
             (entities with no country use a learned 'unknown' vector instead)
    g      = sigmoid(W_g [h_e ; z])                           per-dimension gate in (0, 1)
    h_e'   = h_e + g * z

Shuffle test: `country_perm` makes country c read the features of country perm[c]
(identity by default). Setting a derangement at test time shows whether the model relies on
the *right* country's numbers; training with it gives the 'shuffled' control model.
"""
import numpy as np
import torch
import torch.nn as nn


def derangement(n, seed):
    """Random permutation of 0..n-1 where no element stays in place."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or np.all(p != np.arange(n)):
            return p


class EconFusion(nn.Module):
    def __init__(self, values, missing, entity_country, times, dim, hidden=64,
                 country_only=False, country_econ=False):
        """
        values, missing: (num_days, num_countries, num_features) arrays; country 0 = unknown
        entity_country:  (num_entities,) country index per entity, 0 = unknown
        times:           dataset time value of each table row
        """
        super().__init__()
        x = np.concatenate([values, missing], axis=-1).astype(np.float32)
        self.register_buffer("table", torch.from_numpy(x))
        self.register_buffer("entity_country", torch.as_tensor(entity_country, dtype=torch.long))
        self.register_buffer("country_perm", torch.arange(x.shape[1]))
        self.day_index = {int(t): i for i, t in enumerate(times)}
        self.country_only = country_only
        if country_only and country_econ:
            raise ValueError("Choose either country-only or joint fusion")
        first = nn.Embedding(x.shape[1], hidden) if country_only or country_econ else nn.Linear(x.shape[-1], hidden)
        self.encoder = nn.Sequential(first, nn.ReLU(), nn.Linear(hidden, dim))
        # Start from exactly the country-only network without advancing the RNG.
        self.econ_weight = nn.Parameter(torch.zeros(hidden, x.shape[-1])) if country_econ else None
        self.unknown = nn.Parameter(torch.zeros(dim))
        self.gate = nn.Linear(2 * dim, dim)
        self.reset_gate_stats()

    def set_country_permutation(self, perm=None):
        """perm over countries 1..C-1 (country 0 = unknown is never moved); None restores identity."""
        n = self.table.shape[1]
        full = torch.arange(n)
        if perm is not None:
            full[1:] = torch.as_tensor(perm, dtype=torch.long) + 1
        self.country_perm.copy_(full.to(self.country_perm.device))

    def reset_gate_stats(self):
        self._gate_sum, self._gate_count = 0.0, 0

    def gate_mean(self):
        """Average gate value over known-country entities since the last reset."""
        return float(self._gate_sum) / max(self._gate_count, 1)

    def forward(self, h, time):
        countries = self.country_perm[self.entity_country]                       # (E,)
        known = (self.entity_country > 0).unsqueeze(1)
        if self.econ_weight is not None:
            daily = self.table[self.day_index[int(time)]]
            adjustment = torch.nn.functional.linear(daily, self.econ_weight)
            hidden = self.encoder[0](self.entity_country) + adjustment[countries]
            encoded = self.encoder[2](self.encoder[1](hidden))
        else:
            x = countries if self.country_only else self.table[self.day_index[int(time)]][countries]
            encoded = self.encoder(x)
        z = torch.where(known, encoded, self.unknown.expand(h.shape[0], -1))
        g = torch.sigmoid(self.gate(torch.cat([h, z], dim=1)))
        with torch.no_grad():  # kept on the GPU (no sync per day); read with gate_mean()
            self._gate_sum = self._gate_sum + g[known.squeeze(1)].mean()
            self._gate_count += 1
        return h + g * z
