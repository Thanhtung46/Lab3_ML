# [Lab03 – nhóm tự cài đặt, 29/11/2026] MambaIR cho nhánh ViT của modules/visual_extractor.py.
# Code tác giả gọi `self.mambaIR(patch_feats, (h, w))` nhưng không định nghĩa/khởi tạo ở đâu.
# Nhóm cài theo khối Residual State-Space Block của MambaIR (Guo et al., ECCV 2024):
#   x = x * s1 + DropPath(SS2D(LN(x)))
#   x = x * s2 + CAB(LN(x))            # CAB = Conv3x3 -> GELU -> Conv3x3 -> Channel Attention
# (s1, s2 là skip-scale học được). Bài báo RRG-Mamba không mô tả khối này – mọi thông số là GIẢ ĐỊNH của nhóm.
# Giao diện: forward(x [B, L, C], x_size=(H, W)) -> [B, L, C], với H*W = L.
import torch
import torch.nn as nn

from models.gdlm import DropPath
from models.ss2d import SS2D


class ChannelAttention(nn.Module):
    def __init__(self, dim, squeeze=30):
        super().__init__()
        hidden = max(dim // squeeze, 4)
        self.att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, hidden, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, dim, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.att(x)


class CAB(nn.Module):
    def __init__(self, dim, compress=3, squeeze=30):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim // compress, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(dim // compress, dim, 3, padding=1), ChannelAttention(dim, squeeze))

    def forward(self, x):
        return self.body(x)


class VSSBlock(nn.Module):
    def __init__(self, dim, d_state=16, expand=2.0, drop_path=0.0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, d_state=d_state, expand=expand, use_rope=False)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(dim))
        self.ln_2 = nn.LayerNorm(dim)
        self.conv_blk = CAB(dim)
        self.skip_scale2 = nn.Parameter(torch.ones(dim))

    def forward(self, x):  # [B, H, W, C]
        x = x * self.skip_scale + self.drop_path(self.ss2d(self.ln_1(x)))
        y = self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return x * self.skip_scale2 + y


class MambaIR(nn.Module):
    def __init__(self, dim=768, depth=2, d_state=16, expand=2.0, drop_path_rate=0.1):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([VSSBlock(dim, d_state, expand, dpr[i]) for i in range(depth)])

    def forward(self, x, x_size):
        B, L, C = x.shape
        H, W = x_size
        assert H * W == L, f'MambaIR: x_size {x_size} không khớp số token {L}'
        x = x.view(B, H, W, C)
        for blk in self.blocks:
            x = blk(x)
        return x.reshape(B, L, C)
