# Dựa trên SparkTempest/BAT (AAAI 2024), lib/models/layers/adapter.py.
# KHÔI PHỤC bởi nhóm Lab03 — file gốc không có trong repo RRG-Mamba. Hai thay đổi (GIẢ ĐỊNH):
#  1) kích thước 768 -> tham số d_model (decoder R2Gen dùng 512); bản gốc hard-code 768 sẽ lỗi shape.
#  2) trả về x + adapter(x) (residual). Decoder gọi `x = self.bi_adapter(x)`; với bản gốc khởi tạo
#     toàn 0, đầu ra luôn = 0 và gradient = 0 -> decoder không học được. Residual => lúc đầu là identity.
import torch
from torch import nn


class Bi_direct_adapter(nn.Module):
    def __init__(self, dim=8, d_model=512, xavier_init=False, residual=True):
        super().__init__()
        self.adapter_down = nn.Linear(d_model, dim)
        self.adapter_up = nn.Linear(dim, d_model)
        self.adapter_mid = nn.Linear(dim, dim)
        if xavier_init:
            nn.init.xavier_uniform_(self.adapter_down.weight)
        else:
            nn.init.zeros_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.zeros_(self.adapter_mid.weight)
        nn.init.zeros_(self.adapter_mid.bias)
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)
        self.dropout = nn.Dropout(0.1)
        self.dim = dim
        self.residual = residual

    def forward(self, x):
        x_down = self.adapter_down(x)
        x_down = self.adapter_mid(x_down)
        x_down = self.dropout(x_down)
        x_up = self.adapter_up(x_down)
        return x + x_up if self.residual else x_up
