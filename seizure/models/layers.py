from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation over the channel axis of [B, C, T].
    Squeeze = temporal RMS energy (raw EEG is zero-mean, so a plain mean would carry no information)."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        h = max(ch // reduction, 4)
        self.fc1, self.fc2 = nn.Linear(ch, h), nn.Linear(h, ch)

    def forward(self, x, return_w: bool = False):
        s = torch.sqrt(x.pow(2).mean(-1) + 1e-6)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        y = x * w.unsqueeze(-1)
        return (y, w) if return_w else y


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GradientReversal(nn.Module):
    """Identity in the forward pass, multiplies the gradient by -lambda in the backward pass (DANN)."""

    def __init__(self):
        super().__init__()
        self.lam = 0.0

    def forward(self, x):
        return _GradReverse.apply(x, self.lam)


class TemporalBlock(nn.Module):
    """Residual dilated-conv block (TCN) with GroupNorm and optional SE channel attention."""

    def __init__(self, cin, cout, k, dilation, dropout, use_se=True, se_r=4):
        super().__init__()
        pad = (k - 1) // 2 * dilation
        g = 8 if cout % 8 == 0 else 1
        self.c1 = nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation)
        self.n1 = nn.GroupNorm(g, cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=pad, dilation=dilation)
        self.n2 = nn.GroupNorm(g, cout)
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock(cout, se_r) if use_se else nn.Identity()
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.drop(F.gelu(self.n1(self.c1(x))))
        y = self.se(self.n2(self.c2(y)))
        return F.gelu(y + self.res(x))


class MultiScaleStem(nn.Module):
    """Parallel convs with different receptive fields (fast spikes -> slow rhythms), stride 2, then pool x2."""

    def __init__(self, cin, cout, kernels=(3, 7, 15, 31), multiscale=True):
        super().__init__()
        kernels = kernels if multiscale else (7,)
        per = cout // len(kernels)
        outs = [per] * len(kernels)
        outs[-1] += cout - sum(outs)
        self.convs = nn.ModuleList([nn.Conv1d(cin, o, k, stride=2, padding=k // 2) for k, o in zip(kernels, outs)])
        self.norm = nn.GroupNorm(8 if cout % 8 == 0 else 1, cout)

    def forward(self, x):
        y = torch.cat([c(x) for c in self.convs], 1)
        return F.avg_pool1d(F.gelu(self.norm(y)), 2)


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x):                      # x: [B, T, D]
        a = torch.softmax(self.score(x), dim=1)
        return (a * x).sum(1)
