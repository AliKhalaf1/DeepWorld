"""Graph layers, ported from RE-GCN's rgcn/layers.py (only the parts RE-GCN actually uses)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _xavier_relu(shape):
    w = nn.Parameter(torch.empty(*shape))
    nn.init.xavier_uniform_(w, gain=nn.init.calculate_gain("relu"))
    return w


class UnionRGCNLayer(nn.Module):
    """One step of message passing on a day's graph (RE-GCN's 'uvrgcn' encoder).

    message(edge u -r-> v) = (h_u + rel_r) @ W_neighbor
    h_v' = act( mean of incoming messages + self-loop(h_v) )
    The self-loop uses a different weight for entities with no event that day.
    """

    def __init__(self, dim, dropout=0.0, self_loop=True):
        super().__init__()
        self.self_loop = self_loop
        self.weight_neighbor = _xavier_relu((dim, dim))
        if self_loop:
            self.loop_weight = _xavier_relu((dim, dim))          # entities active that day
            self.evolve_loop_weight = _xavier_relu((dim, dim))   # entities with no event that day
        self.dropout = nn.Dropout(dropout) if dropout else None

    def forward(self, g, h, rel_emb):
        msg = (h[g.src] + rel_emb[g.rel]) @ self.weight_neighbor
        out = torch.zeros_like(h).index_add_(0, g.dst, msg) * g.norm
        if self.self_loop:
            loop = torch.where(g.has_in_edge.unsqueeze(1), h @ self.loop_weight, h @ self.evolve_loop_weight)
            out = out + loop
        out = F.rrelu(out)  # as in RE-GCN (F.rrelu defaults to its deterministic, non-training form)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class BlockRGCNLayer(nn.Module):
    """R-GCN layer with block-diagonal relation weights, used on the static entity-word graph."""

    def __init__(self, dim, num_rels, num_bases):
        super().__init__()
        assert dim % num_bases == 0, "dim must be divisible by num_bases"
        self.dim = dim
        self.sub = dim // num_bases
        self.weight = _xavier_relu((num_rels, num_bases * self.sub * self.sub))

    def forward(self, g, h):
        w = self.weight[g.rel].view(-1, self.sub, self.sub)
        node = h[g.src].view(-1, 1, self.sub)
        msg = torch.bmm(node, w).view(-1, self.dim)
        out = torch.zeros(h.shape[0], self.dim, device=h.device, dtype=h.dtype).index_add_(0, g.dst, msg) * g.norm
        return F.rrelu(out)
