"""Actor and bilateral economic adjustments for frozen RE-GCN entity logits."""
from dataclasses import dataclass

import torch
from torch import nn

from ..features.exposure import ROLES


@dataclass(frozen=True)
class Variant:
    national: str = "none"
    exposure: bool = False
    pairs: str = "none"
    country: bool = False
    control: str = "real"


VARIANTS = {
    "levels": Variant("levels", True),
    "trajectory": Variant("gru"),
    "exposure": Variant("gru", True),
    "trade": Variant(pairs="trade"),
    "aid": Variant(pairs="aid"),
    "macro": Variant(pairs="macro"),
    "bilateral": Variant(pairs="all"),
    "full": Variant("gru", True, "all"),
    "country": Variant(country=True, exposure=True),
    "country_full": Variant("gru", True, "all", True),
    "country_static": Variant("gru", True, "all", True, "static"),
    "country_shuffled": Variant("gru", True, "all", True, "shuffled"),
    "bilateral_static": Variant(pairs="all", control="static"),
    "bilateral_shuffled": Variant(pairs="all", control="shuffled"),
    "full_static": Variant("gru", True, "all", control="static"),
    "full_shuffled": Variant("gru", True, "all", control="shuffled"),
    "national_fixed": Variant("gru", True, "all", control="national_fixed"),
    "bilateral_fixed": Variant("gru", True, "all", control="bilateral_fixed"),
}


def pair_indices(names, group):
    groups = {"aid": ("aid_",), "trade": ("export", "import"),
              "macro": ("relative_gdp", "shared_")}
    if group == "none":
        return []
    return [i for i, name in enumerate(names) if group == "all" or name.startswith(groups[group])]


def zero_head(dim, out):
    layer = nn.Linear(dim, out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class EconomicDecoder(nn.Module):
    """Fit an additive correction. The initial ranking always equals the frozen one."""

    def __init__(self, variant, inputs, dim=200, width=32):
        super().__init__()
        self.spec = VARIANTS[variant]
        count = len(inputs.permutation)
        self.has_actor = self.spec.country or self.spec.national != "none"
        self.query = nn.Sequential(nn.Linear(2 * dim, width), nn.Tanh())
        if self.spec.country:
            self.identity = nn.Embedding(count, width, padding_idx=0)
        if self.spec.national == "gru":
            self.temporal = nn.GRU(45, width)
        if self.spec.national == "levels":
            self.levels = nn.Linear(30, width)
        if self.spec.exposure:
            self.actor = nn.Linear(dim, width)
            self.role = nn.Embedding(len(ROLES) + 1, width, padding_idx=0)
        if self.has_actor:
            self.actor_score = zero_head(2 * width, width)
        self.columns = pair_indices(inputs.names, self.spec.pairs)
        if self.columns:
            self.pair_score = zero_head(width, len(self.columns))

    def prepare(self, inputs, origin, first_origin):
        day = first_origin if self.spec.control == "static" else origin
        history, pairs, _ = inputs.at(day)
        if self.spec.control == "national_fixed":
            history = inputs.at(first_origin)[0]
        if self.spec.control == "bilateral_fixed":
            pairs = inputs.at(first_origin)[1]
        if self.spec.control == "shuffled":
            p = inputs.permutation
            history = history[:, p]
            pairs = pairs[p][:, p]
        return history, pairs[:, :, self.columns].contiguous() if self.columns else None

    def actor_states(self, entities, inputs, history):
        if self.spec.national == "gru":
            _, last = self.temporal(history)
            z = last[0]
        elif self.spec.national == "levels":
            z = self.levels(history[-1, :, :30]).tanh()
        else:
            z = 0
        if self.spec.country:
            z = z + self.identity.weight
        z = z[inputs.country] * (inputs.country[:, None] != 0)
        if self.spec.exposure:
            gate = torch.sigmoid(self.actor(entities) + self.role(inputs.roles))
            z = z * gate
        return z

    def forward(self, entities, relations, queries, inputs, features):
        history, pairs = features
        s, r = queries[:, 0], queries[:, 1]
        q = self.query(torch.cat([entities[s], relations[r]], dim=1))
        scores = 0
        if self.has_actor:
            actors = self.actor_states(entities, inputs, history)
            weights = self.actor_score(torch.cat([q, q * actors[s]], dim=1))
            scores = weights @ actors.T
        if pairs is not None:
            # Project once per candidate country, then gather its actors.
            weights = self.pair_score(q)
            adjustment = torch.bmm(pairs[inputs.country[s]], weights.unsqueeze(2)).squeeze(2)
            scores = scores + adjustment[:, inputs.country]
        return scores
