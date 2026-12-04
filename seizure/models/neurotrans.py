"""NeuroTrans-Net: multi-expert, confidence-gated, patient-adversarial EEG seizure detector (PyTorch).

Experts (each yields a d-dim embedding + its own auxiliary classifier):
  1. Spatio-temporal expert : spatial multi-head cross-channel attention (SMH-CCA, 18x18 connectivity)
                              -> multi-dilation inception rhythm bank -> Conformer encoder -> attention pooling
  2. STFT vision expert     : log-STFT spectrogram of every electrode -> 2-D CNN        (computed on the GPU)
  3. CWT vision expert      : Morlet scalogram of every electrode -> 2-D CNN             (computed on the GPU)
  4. Feature expert         : MLP over hand-crafted features (band power, line length, Hjorth, entropy, sync)
Fusion  : learnable *confidence-gated* soft attention over the experts (uses detached aux confidences)
Invariance : gradient-reversal patient-adversarial head on the fused embedding (leave-one-patient-out robustness)
All parts can be switched off -> ablation study.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import AttentionPool, GradientReversal


# ------------------------------------------------------------------ front-ends (no trainable params)
class STFTFront(nn.Module):
    def __init__(self, fs=256, n_fft=128, hop=16, fmin=0.5, fmax=45.0):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        f = torch.fft.rfftfreq(n_fft, 1.0 / fs)
        self.register_buffer("sel", torch.where((f >= fmin) & (f <= fmax))[0], persistent=False)

    @torch.no_grad()
    def forward(self, x):                                   # [B, C, T] -> [B, C, F, Tf]
        B, C, T = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            s = torch.stft(x.float().reshape(B * C, T), self.n_fft, self.hop, window=self.win, center=True,
                           return_complex=True).abs()
            s = torch.log(s[:, self.sel] + 1e-4)
        return s.reshape(B, C, s.shape[1], s.shape[2])


class MorletFront(nn.Module):
    """Continuous wavelet transform with a fixed complex-Morlet filter bank implemented as a strided conv1d."""

    def __init__(self, fs=256, fmin=2.0, fmax=45.0, n_scales=24, w0=6.0, stride=8, max_len=513):
        super().__init__()
        self.stride = stride
        freqs = torch.logspace(math.log10(fmin), math.log10(fmax), n_scales)
        K = max_len if max_len % 2 == 1 else max_len + 1
        t = (torch.arange(K) - K // 2) / fs
        re, im = [], []
        for f in freqs:
            sigma = w0 / (2 * math.pi * f)
            env = torch.exp(-t ** 2 / (2 * sigma ** 2))
            w = env * torch.exp(1j * 2 * math.pi * f * t)
            w = w / w.abs().sum()
            re.append(w.real); im.append(w.imag)
        self.register_buffer("weight", torch.stack(re + im).unsqueeze(1).float(), persistent=False)   # [2S, 1, K]
        self.n_scales, self.K = n_scales, K

    @torch.no_grad()
    def forward(self, x):                                   # [B, C, T] -> [B, C, S, T/stride]
        B, C, T = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = F.conv1d(x.float().reshape(B * C, 1, T), self.weight, stride=self.stride, padding=self.K // 2)
            S = self.n_scales
            mag = torch.sqrt(y[:, :S] ** 2 + y[:, S:] ** 2 + 1e-8)
            mag = torch.log1p(mag * 10)
        return mag.reshape(B, C, S, -1)


# ------------------------------------------------------------------ expert 1 pieces
class SpatialCrossChannelAttention(nn.Module):
    """SMH-CCA: embeds every electrode, lets electrodes attend to each other (multi-head), outputs
    a per-electrode gate, a global spatial context vector and the (head-averaged) CxC connectivity matrix."""

    def __init__(self, n_channels, emb=64, heads=4, dropout=0.1):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(16, 32, 7, stride=4, padding=3), nn.GELU(),
            nn.Conv1d(32, emb // 2, 5, stride=2, padding=2), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, n_channels, emb))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.MultiheadAttention(emb, heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(emb)
        self.gate = nn.Linear(emb, 1)
        self.emb = emb

    def forward(self, x):                                    # [B, C, T]
        B, C, T = x.shape
        z = self.enc(x.reshape(B * C, 1, T))                 # [BC, emb/2, T']
        z = torch.cat([z.mean(-1), z.amax(-1)], -1).reshape(B, C, self.emb) + self.pos
        a, w = self.attn(z, z, z, need_weights=True, average_attn_weights=True)   # w: [B, C, C]
        z = self.ln(z + a)
        gate = torch.sigmoid(self.gate(z)).squeeze(-1)       # [B, C]
        ctx = z.mean(1)                                      # [B, emb]
        return gate, ctx, w


class InceptionRhythmBank(nn.Module):
    """Parallel dilated convolutions (d = 1,2,4,8,16 by default) that cover delta ... gamma time-scales."""

    def __init__(self, cin, per_branch=24, dilations=(1, 2, 4, 8, 16), k=7, stride=2):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(cin, per_branch, k, stride=stride, padding=(k - 1) // 2 * d, dilation=d)
                                       for d in dilations])
        self.out_ch = per_branch * len(dilations)
        self.norm = nn.GroupNorm(8, self.out_ch)

    def forward(self, x):
        return F.gelu(self.norm(torch.cat([b(x) for b in self.branches], 1)))


class FFN(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, k=15, drop=0.1):
        super().__init__()
        self.ff1, self.ff2 = FFN(d, drop), FFN(d, drop)
        self.ln_a = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln_c = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.GroupNorm(1, d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(drop)
        self.ln_o = nn.LayerNorm(d)

    def forward(self, x):                                    # [B, T, d]
        x = x + 0.5 * self.ff1(x)
        h = self.ln_a(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        c = self.ln_c(x).transpose(1, 2)
        c = self.pw2(F.silu(self.bn(self.dw(F.glu(self.pw1(c), dim=1)))))
        x = x + self.drop(c.transpose(1, 2))
        x = x + 0.5 * self.ff2(x)
        return self.ln_o(x)


class Vision2D(nn.Module):
    """Small 2-D CNN over a [electrodes x freq x time] time-frequency tensor."""

    def __init__(self, cin, d, base=32, drop=0.3):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(cin)                  # per-sample normalisation (amplitude invariance)
        chs = [cin, base, base * 2, base * 4]
        layers = []
        for i in range(3):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, padding=1), nn.GroupNorm(8, chs[i + 1]), nn.GELU(), nn.MaxPool2d(2)]
        self.cnn = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(chs[-1] * 2, d), nn.GELU())

    def forward(self, x):
        h = self.cnn(self.inorm(x))
        return self.proj(torch.cat([h.mean((2, 3)), h.amax((2, 3))], -1))


# ------------------------------------------------------------------ full model
class NeuroTransNet(nn.Module):
    def __init__(self, n_channels=18, n_feats=163, n_domains=0, fs=256, d_model=128, heads=4, n_layers=2,
                 dropout=0.2, feat_hidden=128,
                 use_spatial=True, use_inception=True, use_transformer=True, use_stft=True, use_cwt=True,
                 use_feat=True, use_gate=True, use_adv=True, gate_conf=True, mean_fusion=False, **_):
        super().__init__()
        d = d_model
        self.use_spatial, self.use_transformer, self.use_gate = use_spatial, use_transformer, use_gate
        self.gate_conf, self.mean_fusion = gate_conf, mean_fusion      # controls: gate without confidence input / plain mean of experts
        self.use_adv = use_adv and n_domains >= 2

        # --- expert 1: spatio-temporal ---
        self.spatial = SpatialCrossChannelAttention(n_channels, 64, 4) if use_spatial else None
        dil = (1, 2, 4, 8, 16) if use_inception else (1, 1, 1, 1, 1)
        self.bank = InceptionRhythmBank(n_channels, 24, dil)
        self.tok = nn.Sequential(nn.Conv1d(self.bank.out_ch, d, 5, stride=2, padding=2), nn.GroupNorm(8, d), nn.GELU(),
                                 nn.AvgPool1d(4))             # 1024 -> 512 -> 256 -> 64 tokens
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        nn.init.normal_(self.pos, std=0.02)
        self.ctx_proj = nn.Linear(64, d) if use_spatial else None
        self.encoder = nn.Sequential(*[ConformerBlock(d, heads, drop=dropout) for _ in range(n_layers)]) if use_transformer else nn.Identity()
        self.pool = AttentionPool(d)

        # --- expert 2/3: vision ---
        self.stft = STFTFront(fs) if use_stft else None
        self.cwt = MorletFront(fs) if use_cwt else None
        if use_stft:
            self.v_stft = Vision2D(n_channels, d)
        if use_cwt:
            self.v_cwt = Vision2D(n_channels, d)
        # --- expert 4: features ---
        if use_feat:
            self.feat = nn.Sequential(nn.LayerNorm(n_feats), nn.Linear(n_feats, feat_hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(feat_hidden, d), nn.GELU())

        self.names = ["temporal"] + (["stft"] if use_stft else []) + (["cwt"] if use_cwt else []) + (["feat"] if use_feat else [])
        M = self.names.__len__()
        self.M = M
        self.aux = nn.ModuleList([nn.Linear(d, 1) for _ in range(M)]) if M > 1 else nn.ModuleList()
        if M > 1:
            if mean_fusion:
                pass                                              # parameter-free: h = mean of the expert embeddings
            elif use_gate:
                self.gate = nn.Sequential(nn.Linear(M * d + (M if gate_conf else 0), 64), nn.GELU(), nn.Linear(64, M))
            else:
                self.merge = nn.Sequential(nn.Linear(M * d, d), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        if self.use_adv:
            self.grl = GradientReversal()
            self.dom_head = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, n_domains))

    def set_grl_lambda(self, lam):
        if self.use_adv:
            self.grl.lam = lam

    def _temporal(self, x):
        gate = ctx = conn = None
        if self.spatial is not None:
            gate, ctx, conn = self.spatial(x)
            x = x * gate.unsqueeze(-1)
        h = self.tok(self.bank(x)).transpose(1, 2)                  # [B, L, d]; L = 64 for 4-s windows
        pos = self.pos if h.shape[1] == self.pos.shape[1] else F.interpolate(
            self.pos.transpose(1, 2), size=h.shape[1], mode="linear", align_corners=False).transpose(1, 2)  # other window lengths (e.g. 1 s)
        h = h + pos
        if ctx is not None:
            h = h + self.ctx_proj(ctx).unsqueeze(1)
        h = self.encoder(h)
        return self.pool(h), gate, conn

    def forward(self, x, f=None):
        h_t, chan_w, conn = self._temporal(x)
        embs = [h_t]
        if self.stft is not None:
            embs.append(self.v_stft(self.stft(x)))
        if self.cwt is not None:
            embs.append(self.v_cwt(self.cwt(x)))
        if hasattr(self, "feat"):
            embs.append(self.feat(f))
        out = dict(chan_w=chan_w, conn=conn, aux=[], gate=None, dom=None)
        if self.M > 1:
            aux = [a(e).squeeze(-1) for a, e in zip(self.aux, embs)]
            out["aux"] = aux
            if self.mean_fusion:
                h = torch.stack(embs, 1).mean(1)
            elif self.use_gate:
                conf = torch.stack([(torch.sigmoid(l.detach()) - 0.5).abs() * 2 for l in aux], -1)     # [B, M]
                g_in = torch.cat(embs + [conf.to(embs[0].dtype)], -1) if self.gate_conf else torch.cat(embs, -1)
                a = torch.softmax(self.gate(g_in), -1)
                h = (torch.stack(embs, 1) * a.unsqueeze(-1)).sum(1)
                out["gate"] = a.detach()
            else:
                h = self.merge(torch.cat(embs, -1))
        else:
            h = h_t
        out["logit"] = self.head(h).squeeze(-1)
        if self.use_adv:
            out["dom"] = self.dom_head(self.grl(h))
        return out
