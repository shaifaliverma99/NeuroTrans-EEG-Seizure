from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
    """Plain 1-D CNN baseline (in the spirit of LightSeizureNet / CNN-only references)."""

    def __init__(self, n_channels=18, base_ch=32, dropout=0.3, **_):
        super().__init__()
        chs = [n_channels, base_ch, base_ch * 2, base_ch * 4, base_ch * 4]
        self.convs = nn.ModuleList([nn.Conv1d(chs[i], chs[i + 1], 7, padding=3) for i in range(4)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(chs[i + 1]) for i in range(4)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(chs[-1], 64), nn.ReLU(), nn.Linear(64, 1))

    def set_grl_lambda(self, lam):
        pass

    def forward(self, x, f=None):
        for c, b in zip(self.convs, self.bns):
            x = F.max_pool2d(F.relu(b(c(x))).unsqueeze(1), (1, 2)).squeeze(1)
        return dict(logit=self.head(x.mean(-1)).squeeze(-1), aux=[], gate=None, dom=None, chan_w=None, conn=None)
