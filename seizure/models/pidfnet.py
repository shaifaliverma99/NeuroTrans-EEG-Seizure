"""PIDF-Net  --  Patient-Invariant Dual-branch Fusion Network.

Temporal branch : SE electrode attention -> multi-scale conv stem -> SE-TCN -> BiGRU -> attention pooling
Spectral branch : MLP over hand-crafted features (band power, line length, Hjorth, spectral entropy, synchrony)
Fusion          : confidence-gated, using the two branches' own (detached) auxiliary-classifier confidences
Invariance      : gradient-reversal patient-adversarial head on the fused embedding (domain generalisation)

Every component can be switched off through flags -> used for the ablation study.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import AttentionPool, GradientReversal, MultiScaleStem, SEBlock, TemporalBlock


class PIDFNet(nn.Module):
    def __init__(self, n_channels=18, n_feats=163, n_domains=0, base_ch=64, tcn_levels=4, tcn_kernel=5,
                 gru_hidden=64, feat_hidden=128, dropout=0.3, se_reduction=4,
                 use_se=True, multiscale=True, use_tcn=True, use_gru=True, use_feat=True, use_gate=True,
                 use_adv=True, **_):
        super().__init__()
        self.use_se, self.use_tcn, self.use_gru, self.use_feat, self.use_gate = use_se, use_tcn, use_gru, use_feat, use_gate
        self.use_adv = use_adv and n_domains >= 2
        d = 2 * gru_hidden                                           # embedding size of both branches

        # ---- temporal branch ----
        self.in_se = SEBlock(n_channels, se_reduction) if use_se else None
        self.stem = MultiScaleStem(n_channels, base_ch, multiscale=multiscale)
        self.tcn = nn.Sequential(*[TemporalBlock(base_ch, base_ch, tcn_kernel, 2 ** i, dropout, use_se, se_reduction)
                                   for i in range(tcn_levels)]) if use_tcn else nn.Identity()
        if use_gru:
            self.gru = nn.GRU(base_ch, gru_hidden, batch_first=True, bidirectional=True)
        else:
            self.proj = nn.Linear(base_ch, d)
        self.pool = AttentionPool(d)

        # ---- spectral / hand-crafted branch ----
        if use_feat:
            self.feat = nn.Sequential(nn.LayerNorm(n_feats), nn.Linear(n_feats, feat_hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(feat_hidden, d), nn.GELU())
            self.aux_t, self.aux_f = nn.Linear(d, 1), nn.Linear(d, 1)
            if use_gate:
                self.gate = nn.Sequential(nn.Linear(2 * d + 2, d), nn.Sigmoid())
            else:
                self.merge = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())

        # ---- heads ----
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        if self.use_adv:
            self.grl = GradientReversal()
            self.dom_head = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, n_domains))

    def set_grl_lambda(self, lam: float):
        if self.use_adv:
            self.grl.lam = lam

    def temporal(self, x):
        se_w = None
        if self.in_se is not None:
            x, se_w = self.in_se(x, return_w=True)
        h = self.stem(x)
        h = self.tcn(h)                                              # [B, base_ch, T']
        h = F.avg_pool1d(h, 2).transpose(1, 2)                       # [B, T'', base_ch]
        h = self.gru(h)[0] if self.use_gru else self.proj(h)
        return self.pool(h), se_w

    def forward(self, x, f=None):
        h_t, se_w = self.temporal(x)
        out = dict(chan_w=se_w, conn=None, aux=[], gate=None, dom=None)
        if self.use_feat:
            h_f = self.feat(f)
            lt, lf = self.aux_t(h_t).squeeze(-1), self.aux_f(h_f).squeeze(-1)
            out["aux"] = [lt, lf]
            if self.use_gate:
                ct = (torch.sigmoid(lt.detach()) - 0.5).abs().mul(2).unsqueeze(-1)   # confidence in [0, 1]
                cf = (torch.sigmoid(lf.detach()) - 0.5).abs().mul(2).unsqueeze(-1)
                g = self.gate(torch.cat([h_t, h_f, ct, cf], -1))
                h = g * h_t + (1 - g) * h_f
                out["gate"] = g.mean(-1).detach()
            else:
                h = self.merge(torch.cat([h_t, h_f], -1))
        else:
            h = h_t
        out["logit"] = self.head(h).squeeze(-1)
        if self.use_adv:
            out["dom"] = self.dom_head(self.grl(h))
        return out
