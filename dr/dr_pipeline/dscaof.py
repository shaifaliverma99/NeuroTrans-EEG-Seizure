"""DS-CAOF (Dual-Stream Cross-Attention Ordinal Framework) and its losses, re-implemented for this pipeline.
Local stream : ConvNeXt-V2-T features at stride 16 (lesion-scale tokens).  Global stream: SwinV2-T features at stride 32.
Both are projected to d dims (+2-D sin-cos positions); fusion='cross' = bidirectional cross-attention (global queries local, local queries global,
both from the pre-update tokens); fusion='concat' = same streams/projections/heads, NO cross-attention (ablation control).
Heads: 5-way softmax + CORAL (rank-consistent) head. Prediction always uses the softmax head."""
import timm, torch, torch.nn as nn, torch.nn.functional as F
IDS = dict(convnextv2_tiny="convnextv2_tiny.fcmae_ft_in1k", swinv2_tiny="swinv2_tiny_window8_256.ms_in1k", resnet50="resnet50.a1_in1k", fastvit_sa12="fastvit_sa12.apple_in1k")

class Stream(nn.Module):
    def __init__(self, name, stride, pretrained, size, drop_path=0.1):
        super().__init__(); tid = IDS[name]; kw = dict(drop_path_rate=drop_path, **(dict(img_size=size) if "swin" in name else {}))
        probe = timm.create_model(tid, pretrained=False, features_only=True, **kw); red = list(probe.feature_info.reduction()); i = red.index(stride)
        self.ch = probe.feature_info.channels()[i]; del probe
        self.net = timm.create_model(tid, pretrained=pretrained, features_only=True, out_indices=(i,), **kw)
    def forward(self, x):
        f = self.net(x)[-1]
        return f.permute(0, 3, 1, 2) if (f.shape[1] != self.ch and f.shape[-1] == self.ch) else f   # Swin is NHWC

def sincos(h, w, d, dev):
    q = d // 4; om = 1.0 / (10000 ** (torch.arange(q, device=dev).float() / q))
    ys, xs = torch.meshgrid(torch.arange(h, device=dev).float(), torch.arange(w, device=dev).float(), indexing="ij")
    ey, ex = ys.reshape(-1, 1) * om, xs.reshape(-1, 1) * om
    return torch.cat([ex.sin(), ex.cos(), ey.sin(), ey.cos()], 1)[None]

class XBlock(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__(); self.nq, self.nk, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d), nn.Dropout(p)); self.store = False; self.last = None
    def forward(self, q, kv):
        k = self.nk(kv); o, w = self.attn(self.nq(q), k, k, need_weights=self.store, average_attn_weights=True)
        if self.store: self.last = w.detach()
        q = q + o; return q + self.ffn(self.nf(q))

class DSCAOF(nn.Module):
    def __init__(self, fusion="cross", size=256, dim=256, heads=8, depth=1, pretrained=True, dropout=0.1):
        super().__init__(); assert fusion in ("cross", "concat"); self.fusion, self.d = fusion, dim
        self.local, self.glob = Stream("convnextv2_tiny", 16, pretrained, size), Stream("swinv2_tiny", 32, pretrained, size)
        self.pl, self.pg = nn.Sequential(nn.Linear(self.local.ch, dim), nn.LayerNorm(dim)), nn.Sequential(nn.Linear(self.glob.ch, dim), nn.LayerNorm(dim))
        self.g2l = nn.ModuleList([XBlock(dim, heads, dropout) for _ in range(depth)]) if fusion == "cross" else nn.ModuleList()
        self.l2g = nn.ModuleList([XBlock(dim, heads, dropout) for _ in range(depth)]) if fusion == "cross" else nn.ModuleList()
        self.norm = nn.LayerNorm(2 * dim); self.drop = nn.Dropout(dropout); self.fc = nn.Linear(2 * dim, 5)
        self.cfc = nn.Linear(2 * dim, 1, bias=False); self.cb = nn.Parameter(torch.linspace(1.5, -1.5, 4))
    def tokens(self, x):
        fl, fg = self.local(x), self.glob(x)
        l = self.pl(fl.flatten(2).transpose(1, 2)) + sincos(fl.shape[2], fl.shape[3], self.d, x.device)
        g = self.pg(fg.flatten(2).transpose(1, 2)) + sincos(fg.shape[2], fg.shape[3], self.d, x.device); return g, l
    def forward(self, x):
        g, l = self.tokens(x)
        for a, b in zip(self.g2l, self.l2g): g, l = a(g, l), b(l, g)   # tuple RHS evaluated first: both use pre-update tokens
        z = self.drop(self.norm(torch.cat([g.mean(1), l.mean(1)], 1)))
        return dict(logits=self.fc(z), coral=self.cfc(z) + self.cb)

class Single(nn.Module):
    def __init__(self, name, size, pretrained):
        super().__init__(); kw = dict(img_size=size) if "swin" in name else {}
        self.net = timm.create_model(IDS[name], pretrained=pretrained, num_classes=5, drop_path_rate=0.1, **kw)
    def forward(self, x): return dict(logits=self.net(x))

def build(name, size, pretrained=True):
    return DSCAOF(name.split("-")[1], size, pretrained=pretrained) if name.startswith("dscaof") else Single(name, size, pretrained)

def focal(logits, y, w, gamma=2.0):
    lp = F.log_softmax(logits.float(), 1); t = F.one_hot(y, 5).float()
    return (-(t * (1 - lp.exp()).pow(gamma) * lp).sum(1) * w[y]).mean()
def coral(c, y): return F.binary_cross_entropy_with_logits(c.float(), (y[:, None] > torch.arange(4, device=y.device)[None]).float())
def softqwk(logits, y):
    p = F.softmax(logits.float(), 1); i = torch.arange(5, device=y.device).float(); W = (i[:, None] - i[None]).pow(2) / 16
    oh = F.one_hot(y, 5).float(); E = torch.outer(oh.sum(0), p.sum(0)) / len(y); return (W[y] * p).sum() / ((W * E).sum() + 1e-7)
def loss_fn(name, out, y, w, lam):
    if name == "ce": return F.cross_entropy(out["logits"].float(), y, weight=w)
    if name == "focal": return focal(out["logits"], y, w)
    if name == "focal_coral": return focal(out["logits"], y, w) + lam * coral(out["coral"], y)
    if name == "focal_qwk": return focal(out["logits"], y, w) + lam * softqwk(out["logits"], y)
    raise ValueError(name)
