"""ConvTransE scorers, ported from RE-GCN's src/decoder.py (unused parts removed)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvTrans(nn.Module):
    def __init__(self, dim, input_dropout, hidden_dropout, feat_dropout, channels=50, kernel_size=3):
        super().__init__()
        self.inp_drop = nn.Dropout(input_dropout)
        self.hidden_drop = nn.Dropout(hidden_dropout)
        self.feature_map_drop = nn.Dropout(feat_dropout)
        self.conv1 = nn.Conv1d(2, channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn0 = nn.BatchNorm1d(2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(dim)
        self.fc = nn.Linear(dim * channels, dim)

    def _encode(self, a, b, always_bn2):
        """Stack two vectors, convolve, and project back to one query vector."""
        x = torch.cat([a.unsqueeze(1), b.unsqueeze(1)], 1)
        x = self.inp_drop(self.bn0(x))
        x = self.feature_map_drop(F.relu(self.bn1(self.conv1(x))))
        x = self.hidden_drop(self.fc(x.view(x.shape[0], -1)))
        if always_bn2 or x.shape[0] > 1:
            x = self.bn2(x)
        return F.relu(x)


class ConvTransE(_ConvTrans):
    """Score every entity as the answer to (subject, relation, ?)."""

    def forward(self, ent_emb, rel_emb, queries):
        e = torch.tanh(ent_emb)
        x = self._encode(e[queries[:, 0]], rel_emb[queries[:, 1]], always_bn2=False)
        return x @ e.t()


class ConvTransR(_ConvTrans):
    """Score every relation as the answer to (subject, ?, object)."""

    def forward(self, ent_emb, rel_emb, queries):
        e = torch.tanh(ent_emb)
        x = self._encode(e[queries[:, 0]], e[queries[:, 2]], always_bn2=True)
        return x @ rel_emb.t()
