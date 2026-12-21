"""RE-GCN (Li et al., SIGIR 2021), ported from RE-GCN's src/rrgcn.py with the same maths.

Day by day:
  1. relation vectors are updated by a GRU from the entities that used each relation that day;
  2. entity vectors are updated by message passing on that day's graph;
  3. a learned gate blends the new entity vectors with the old ones;
  4. (optional) economic features are fused in (see fusion.py).
After the last history day, the decoders score candidate answers.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.graphs import add_inverse
from .decoder import ConvTransE, ConvTransR
from .layers import BlockRGCNLayer, UnionRGCNLayer
from collections import defaultdict, Counter


class REGCN(nn.Module):
    def __init__(self, num_entities, num_relations, num_words=0, num_static_rels=0, dim=200, num_layers=2,
                 dropout=0.2, input_dropout=0.2, hidden_dropout=0.2, feat_dropout=0.2, self_loop=True,
                 layer_norm=True, use_static=True, num_bases=100, static_weight=0.5, angle=10, discount=1,
                 fusion=None, pair=None):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.layer_norm = layer_norm
        self.use_static = use_static
        self.static_weight = static_weight
        self.angle = angle
        self.discount = discount

        self.emb_rel = nn.Parameter(torch.empty(2 * num_relations, dim))
        nn.init.xavier_normal_(self.emb_rel)
        self.dynamic_emb = nn.Parameter(torch.empty(num_entities, dim))
        nn.init.normal_(self.dynamic_emb)
        if use_static:
            self.words_emb = nn.Parameter(torch.empty(num_words, dim))
            nn.init.xavier_normal_(self.words_emb)
            self.static_layer = BlockRGCNLayer(dim, 2 * num_static_rels, num_bases)

        self.layers = nn.ModuleList([UnionRGCNLayer(dim, dropout, self_loop) for _ in range(num_layers)])
        self.relation_cell = nn.GRUCell(2 * dim, dim)
        self.time_gate_weight = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.time_gate_weight, gain=nn.init.calculate_gain("relu"))
        self.time_gate_bias = nn.Parameter(torch.zeros(dim))

        self.entity_decoder = ConvTransE(dim, input_dropout, hidden_dropout, feat_dropout)
        self.relation_decoder = ConvTransR(dim, input_dropout, hidden_dropout, feat_dropout)
        self.fusion = fusion  # None = plain RE-GCN
        self.pair = pair      # decoder-side economic score (pair_fusion.py); None = not used

    def _norm(self, x):
        return F.normalize(x) if self.layer_norm else x

    def _relation_input(self, g, h):
        """Mean vector of the entities involved with each relation that day (zero if unused)."""
        x = torch.zeros(2 * self.num_relations, h.shape[1], device=h.device, dtype=h.dtype)
        x.index_add_(0, g.pair_rel, h[g.pair_ent])
        return x / g.pair_count.clamp(min=1).unsqueeze(1)

    def forward(self, history, static_graph=None):
        """history: list of RelGraph (oldest first). Returns per-day entity vectors, static vectors, relation vectors."""
        if self.use_static:
            nodes = torch.cat([self.dynamic_emb, self.words_emb])
            static_emb = self._norm(self.static_layer(static_graph, nodes)[: self.num_entities])
            h = static_emb
        else:
            static_emb = None
            h = self._norm(self.dynamic_emb)

        rel_h = self.emb_rel
        history_embs = []
        for g in history:
            x = torch.cat([self.emb_rel, self._relation_input(g, h)], dim=1)
            rel_h = self._norm(self.relation_cell(x, rel_h))

            cur = h
            for layer in self.layers:
                cur = layer(g, cur, rel_h)
            cur = self._norm(cur)

            gate = torch.sigmoid(h @ self.time_gate_weight + self.time_gate_bias)
            h = gate * cur + (1 - gate) * h
            if self.fusion is not None:
                h = self.fusion(h, g.time)
            history_embs.append(h)
        return history_embs, static_emb, rel_h



    @staticmethod
    def build_recurrence_index(snapshots, num_relations):

        entity_history = defaultdict(Counter)
        relation_history = defaultdict(Counter)

        # Snapshots are RelGraphs; their edges already include the inverse direction (rel id + num_relations).
        for g in snapshots:
            for s, r, o in zip(g.src.tolist(), g.rel.tolist(), g.dst.tolist()):
                entity_history[(s, r)][o] += 1
                relation_history[(s, o)][r] += 1

        return entity_history, relation_history
    def _get_recurrence_weights(
        self,
        history_index,
        queries,
        scores,
        predict_relation=False
    ):
        """
        Entity prediction:   [num_queries, num_entities]
        Relation prediction: [num_queries, 2 * num_relations]
        """

        recurrence_weights = torch.zeros_like(scores)

        query_rows = []
        candidate_ids = []
        probabilities = []

        for i, query in enumerate(queries.tolist()):
            subject, relation, obj = query[:3]
            if predict_relation:
                key = (subject, obj)
            else:
                key = (subject, relation)
            counts = history_index.get(key)
            if not counts:
                continue
            total_occurrences = sum(counts.values())
            for candidate, count in counts.items():

                query_rows.append(i)
                candidate_ids.append(candidate)
                probabilities.append(count / total_occurrences)

        if probabilities:
            rows = torch.tensor(
                query_rows, device=scores.device
            )
            cols = torch.tensor(
                candidate_ids, device=scores.device
            )
            values = scores.new_tensor(probabilities)
            recurrence_weights[rows, cols] = values

        return recurrence_weights
    def _fuse_scores(self, scores, recurrence_weights, alpha):

        model_probs = torch.softmax(scores, dim=1)

        has_history = recurrence_weights.sum(
            dim=1, keepdim=True
        ) > 0

        fused_probs = (
            (1 - alpha) * model_probs
            + alpha * recurrence_weights
        )

        return torch.where(
            has_history,
            fused_probs,
            model_probs
        )
    
    @torch.no_grad()
    def predict(
        self,
        history,
        queries,
        static_graph=None,
        recurrence_fusion=False,
        recurrence_index=None,
        alpha_entity=0.3,
        alpha_relation=0.3
    ):
        """
        Queries already include inverse rows.

        Returns:
            entity_scores:   [Q, num_entities]
            relation_scores: [Q, 2 * num_relations]
        """
        embs, _, rel_h = self.forward(history, static_graph)
        ent = self._norm(embs[-1])
        entity_scores = self.entity_decoder(
            ent, rel_h, queries
        )
        if self.pair is not None:  # economy of the last history day (frozen in multi-step)
            entity_scores = entity_scores + self.pair(queries, history[-1].time)
        relation_scores = self.relation_decoder(
            ent, rel_h, queries
        )
        if recurrence_fusion:
            if recurrence_index is None:
                raise ValueError(
                    "Recurrence fusion requires a history index."
                )
            entity_history, relation_history = recurrence_index
            # Entity recurrence
            entity_weights = self._get_recurrence_weights(
                entity_history,
                queries,
                entity_scores,
                predict_relation=False
            )
            entity_scores = self._fuse_scores(
                entity_scores,
                entity_weights,
                alpha_entity
            )
            # Relation recurrence
            relation_weights = self._get_recurrence_weights(
                relation_history,
                queries,
                relation_scores,
                predict_relation=True
            )
            relation_scores = self._fuse_scores(
                relation_scores,
                relation_weights,
                alpha_relation
            )

        return entity_scores, relation_scores
    
    def loss(self, history, triples, static_graph=None):
        """triples: (n, 3) true events of the target day. Returns the three loss terms."""
        queries = add_inverse(triples, self.num_relations)
        embs, static_emb, rel_h = self.forward(history, static_graph)
        ent = self._norm(embs[-1])
        ent_scores = self.entity_decoder(ent, rel_h, queries)
        if self.pair is not None:  # economy of the last history day = the day before the target
            ent_scores = ent_scores + self.pair(queries, history[-1].time)
        loss_ent = F.cross_entropy(ent_scores, queries[:, 2])
        loss_rel = F.cross_entropy(self.relation_decoder(ent, rel_h, queries), queries[:, 1])
        loss_static = self._static_loss(static_emb, embs) if self.use_static else torch.zeros((), device=ent.device)
        return {"ent": loss_ent, "rel": loss_rel, "static": loss_static}

    def _static_loss(self, static_emb, embs):
        """Keep evolved vectors within a growing angle of the static (word-graph) vectors."""
        loss = torch.zeros((), device=static_emb.device)
        for t, emb in enumerate(embs):
            angle = math.radians(self.angle) * (t + 1 if self.discount == 1 else 1)
            if self.layer_norm:
                sim = (static_emb * F.normalize(emb)).sum(1)
            else:
                sim = F.cosine_similarity(static_emb, emb, dim=1)
            loss = loss + self.static_weight * (math.cos(angle) - sim).clamp(min=0).sum()
        return loss
