"""Variant registry: proposed model, ablations, neural baselines. Classical ML baselines: training/classical.py."""
from __future__ import annotations

from .baselines import CNN1D
from .neurotrans import NeuroTransNet
from .pidfnet import PIDFNet

_FULL = dict(use_spatial=True, use_inception=True, use_transformer=True, use_stft=True, use_cwt=True,
             use_feat=True, use_gate=True, use_adv=True)

NEUROTRANS = {
    "neurotrans": dict(_FULL),                                    # proposed (all components)
    "abl_no_spatial": {**_FULL, "use_spatial": False},            # without SMH-CCA
    "abl_no_inception": {**_FULL, "use_inception": False},        # dilation d=1 only
    "abl_no_transformer": {**_FULL, "use_transformer": False},    # no Conformer encoder
    "abl_no_stft": {**_FULL, "use_stft": False},
    "abl_no_cwt": {**_FULL, "use_cwt": False},
    "abl_no_vision": {**_FULL, "use_stft": False, "use_cwt": False},
    "abl_no_feat": {**_FULL, "use_feat": False},
    "abl_no_gate": {**_FULL, "use_gate": False},                  # concat+MLP fusion instead of confidence gate
    "abl_no_adv": {**_FULL, "use_adv": False},                    # without patient-adversarial training
    # controls for the "confidence-conditioned gate" claim
    "abl_gate_noconf": {**_FULL, "gate_conf": False},             # same gate, but WITHOUT the experts' confidence as input
    "abl_mean_fusion": {**_FULL, "mean_fusion": True},            # no gate: plain mean of the four expert embeddings
    # NT-Lite: candidate "improved" model, defined in PREREG_NT_LITE.md BEFORE its first run.
    # No adversarial head, no gate: plain mean of the four expert embeddings (the direction the post-hoc ablations pointed to).
    "nt_lite": {**_FULL, "use_adv": False, "mean_fusion": True},
    "abl_temporal_only": {**_FULL, "use_stft": False, "use_cwt": False, "use_feat": False},   # single expert (spatio-temporal)
}
# lightweight SE-TCN-BiGRU family (re-implementation in the style of the cited baselines)
PIDF = {
    "setcn_bigru": dict(use_se=True, multiscale=False, use_tcn=True, use_gru=True, use_feat=False, use_gate=False, use_adv=False),
    "tcn_bigru": dict(use_se=False, multiscale=False, use_tcn=True, use_gru=True, use_feat=False, use_gate=False, use_adv=False),
    "pidfnet_light": dict(use_se=True, multiscale=True, use_tcn=True, use_gru=True, use_feat=True, use_gate=True, use_adv=True),
}
VARIANTS = list(NEUROTRANS) + list(PIDF) + ["cnn1d"]
CLASSICAL = ("rf", "knn", "svm")
ABLATION_ORDER = list(NEUROTRANS)
BASELINE_ORDER = ["rf", "knn", "svm", "cnn1d", "tcn_bigru", "setcn_bigru", "pidfnet_light"]


def build_model(variant: str, cfg, n_channels: int, n_feats: int, n_domains: int):
    m = cfg.model
    if variant == "cnn1d":
        return CNN1D(n_channels=n_channels, base_ch=32, dropout=m.dropout)
    if variant in NEUROTRANS:
        return NeuroTransNet(n_channels=n_channels, n_feats=n_feats, n_domains=n_domains, fs=int(cfg.data.fs),
                             d_model=m.d_model, heads=m.heads, n_layers=m.n_layers, dropout=m.dropout,
                             feat_hidden=m.feat_hidden, **NEUROTRANS[variant])
    if variant in PIDF:
        return PIDFNet(n_channels=n_channels, n_feats=n_feats, n_domains=n_domains, base_ch=m.base_ch,
                       tcn_levels=m.tcn_levels, tcn_kernel=m.tcn_kernel, gru_hidden=m.gru_hidden,
                       feat_hidden=m.feat_hidden, dropout=m.dropout, se_reduction=m.se_reduction, **PIDF[variant])
    raise KeyError(f"unknown variant {variant}; choose from {VARIANTS + list(CLASSICAL)}")
