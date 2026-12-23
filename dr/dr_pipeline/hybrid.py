"""Lightweight hybrid: MobileNetV3-L features up to stride 16 (local lesions) -> 1x1 projection -> [CLS] + 2 transformer blocks over the
24x24 feature tokens (global context) -> linear head. ImageNet-pretrained CNN part; transformer/head trained from scratch.
Exploratory model (not in PREREG.md); trained with the identical protocol as the other three."""
import timm, torch, torch.nn as nn
from timm.models.vision_transformer import Block

class Hybrid(nn.Module):
    def __init__(self, pretrained=True, num_classes=5, dim=192, depth=2, heads=3, size=384):
        super().__init__()
        self.cnn = timm.create_model("mobilenetv3_large_100", pretrained=pretrained, features_only=True, out_indices=(3,))
        c, n = self.cnn.feature_info.channels()[-1], size // 16
        self.proj = nn.Conv2d(c, dim, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim)); self.pos = nn.Parameter(torch.zeros(1, n * n + 1, dim))
        nn.init.trunc_normal_(self.pos, std=.02); nn.init.trunc_normal_(self.cls, std=.02)
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio=2.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, num_classes)
        self.pretrained_cfg = dict(timm.create_model("mobilenetv3_large_100", pretrained=False).pretrained_cfg)   # mean/std for input scaling
    def forward(self, x):
        t = self.proj(self.cnn(x)[-1]).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1) + self.pos   # t.shape[0] (not len(t)) so ONNX export keeps a dynamic batch
        return self.head(self.norm(self.blocks(t))[:, 0])
