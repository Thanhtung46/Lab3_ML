# [Lab03 – nhóm tự cài đặt, 29/11/2026] Lõi SS2D (2D Selective Scan) dùng chung cho GDLM và MambaIR.
# Repo tác giả RRG-Mamba (commit 87a2a53) KHÔNG có mã này.
#
# Nguồn tham khảo:
#   - SS2D: VMamba (Liu et al., 2024) – quét 4 hướng (hàng, cột, và 2 hướng ngược), cấu trúc
#     in_proj -> DWConv -> SiLU -> selective scan -> LayerNorm -> nhân cổng z -> out_proj.
#   - Selective scan (S6): Mamba (Gu & Dao, 2023), kernel CUDA của mamba_ssm nếu có.
#   - RoPE: Su et al., 2023, mở rộng 2D (nửa số cặp xoay theo hàng, nửa theo cột).
#
# Cách nhóm hiểu pt. (10) của bài báo: (R_m W_q v_m)^T (R_n W_k v_n).
#   Trong SSM, đầu ra y_t = sum_s C_t^T (prod A) B_s x_s, nên C (chiếu từ x) đóng vai q, B đóng vai k.
#   Nhóm xoay B_s và C_t bằng ma trận RoPE theo vị trí 2D (h, w) của token. Để tính chất
#   R_t^T R_s = R_(s-t) còn đúng khi đi qua A (ma trận đường chéo), hai phần tử của một cặp xoay
#   dùng chung A (A_logs có N/2 giá trị, mỗi giá trị lặp 2 lần). Khi đó C_t^T ... B_s chỉ phụ thuộc
#   vào vị trí TƯƠNG ĐỐI (h_s - h_t, w_s - w_t), đúng tinh thần RoPE. Đây là GIẢ ĐỊNH của nhóm.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # kernel CUDA (Colab T4: mamba-ssm 2.3.2.post1 build sẵn trong MyDrive/Lab03_RRG_Mamba/wheels)
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_cuda
except Exception:  # pragma: no cover - máy không có mamba_ssm
    _selective_scan_cuda = None


def selective_scan_ref(u, delta, A, B, C, D, delta_bias):
    """Bản tham chiếu thuần PyTorch (chậm, dùng để test trên CPU / đối chiếu kernel CUDA).
    u, delta: [b, d, l]; A: [d, n]; B, C: [b, g, n, l]; D, delta_bias: [d]. Trả về [b, d, l]."""
    dtype = u.dtype
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    b, d, l = u.shape
    g = B.shape[1]
    delta = F.softplus(delta + delta_bias.float()[None, :, None])
    B = B.repeat_interleave(d // g, dim=1)  # [b, d, n, l]
    C = C.repeat_interleave(d // g, dim=1)
    dA = torch.exp(delta.unsqueeze(2) * A[None, :, :, None])  # [b, d, n, l]
    dBu = delta.unsqueeze(2) * B * u.unsqueeze(2)
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        h = dA[..., t] * h + dBu[..., t]
        ys.append((h * C[..., t]).sum(-1))
    y = torch.stack(ys, dim=-1) + u * D.float()[None, :, None]
    return y.to(dtype)


def selective_scan(u, delta, A, B, C, D, delta_bias, force_ref=False):
    if _selective_scan_cuda is not None and u.is_cuda and not force_ref:
        return _selective_scan_cuda(u.contiguous(), delta.contiguous(), A.contiguous(), B.contiguous(),
                                    C.contiguous(), D.float(), z=None, delta_bias=delta_bias.float(),
                                    delta_softplus=True, return_last_state=False)
    return selective_scan_ref(u, delta, A, B, C, D, delta_bias)


def _scan_orders(H, W, device):
    """Chỉ số token gốc (đánh số theo hàng) tại từng vị trí của 4 thứ tự quét."""
    idx_hw = torch.arange(H * W, device=device)
    idx_wh = idx_hw.view(H, W).t().reshape(-1)
    return torch.stack([idx_hw, idx_wh, idx_hw.flip(0), idx_wh.flip(0)])  # [4, L]


def rope_2d_angles(H, W, d_state, device, base=10000.0):
    """Góc xoay [4, L, d_state/2] cho 4 thứ tự quét. Nửa đầu số cặp xoay theo h, nửa sau theo w."""
    assert d_state % 4 == 0, 'd_state phải chia hết cho 4 để dùng RoPE 2D'
    n_pairs = d_state // 2
    n_axis = n_pairs // 2
    freqs = base ** (-torch.arange(n_axis, device=device, dtype=torch.float32) / n_axis)  # [n_axis]
    order = _scan_orders(H, W, device)  # [4, L]
    hpos = (order // W).float()
    wpos = (order % W).float()
    return torch.cat([hpos[..., None] * freqs, wpos[..., None] * freqs], dim=-1)  # [4, L, n_pairs]


def apply_rope(x, angles):
    """x: [b, K, N, L]; angles: [K, L, N/2]. Xoay từng cặp (2i, 2i+1) của trục trạng thái N."""
    cos = angles.cos().permute(0, 2, 1).unsqueeze(0)  # [1, K, N/2, L]
    sin = angles.sin().permute(0, 2, 1).unsqueeze(0)
    x1, x2 = x[:, :, 0::2], x[:, :, 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=3)  # [b, K, N/2, 2, L]
    return out.flatten(2, 3)


class SS2D(nn.Module):
    """pt. (9)–(11) của bài báo (không gồm LayerNorm đầu vào – LN nằm trong block gọi SS2D):
        v_cmon = SiLU(DWConv(Linear(x)))            # nhánh quét
        v_cson = SiLU(Linear(x))                    # nhánh cổng z
        v_rp   = RoPE trên B, C của selective scan  # pt. (10)
        v_M    = Linear(v_cson ⊙ Norm(SS2D(v_rp)))  # pt. (11)
    Đầu vào / đầu ra: [B, H, W, C]."""

    def __init__(self, d_model, d_state=16, d_conv=3, expand=2.0, dt_rank='auto', use_rope=True,
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == 'auto' else dt_rank
        self.use_rope = use_rope
        self.K = 4
        di, N, R, K = self.d_inner, d_state, self.dt_rank, self.K

        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv2d = nn.Conv2d(di, di, kernel_size=d_conv, padding=(d_conv - 1) // 2, groups=di, bias=True)
        self.act = nn.SiLU()

        # x_proj: sinh (dt, B, C) cho mỗi hướng quét. C ~ W_q, B ~ W_k trong pt. (10).
        bound = di ** -0.5
        self.x_proj_weight = nn.Parameter(torch.empty(K, R + 2 * N, di).uniform_(-bound, bound))
        # dt_proj: khởi tạo như Mamba (dt ~ logUniform[dt_min, dt_max]).
        std = R ** -0.5
        self.dt_projs_weight = nn.Parameter(torch.empty(K, di, R).uniform_(-std, std))
        dt = torch.exp(torch.rand(K, di) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        self.dt_projs_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1(dt)

        # A: khi dùng RoPE, 2 phần tử của một cặp xoay dùng chung A (xem chú thích đầu file).
        n_a = N // 2 if use_rope else N
        A = torch.arange(1, n_a + 1, dtype=torch.float32).repeat(K * di, 1)
        self.A_logs = nn.Parameter(torch.log(A))  # [K*di, n_a]
        self.A_logs._no_weight_decay = True
        self.Ds = nn.Parameter(torch.ones(K * di))
        self.Ds._no_weight_decay = True

        self.out_norm = nn.LayerNorm(di)
        self.out_proj = nn.Linear(di, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _A(self):
        A = -torch.exp(self.A_logs.float())
        return A.repeat_interleave(2, dim=1) if self.use_rope else A  # [K*di, N]

    def forward_core(self, x, force_ref=False):
        """x: [b, d, H, W] -> [b, H, W, d]"""
        b, d, H, W = x.shape
        L, K, N, R = H * W, self.K, self.d_state, self.dt_rank
        x_hw = x.reshape(b, d, L)
        x_wh = x.transpose(2, 3).reshape(b, d, L)
        xs = torch.stack([x_hw, x_wh], dim=1)
        xs = torch.cat([xs, xs.flip(-1)], dim=1)  # [b, 4, d, L]

        x_dbl = torch.einsum('bkdl,kcd->bkcl', xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
        dts = torch.einsum('bkrl,kdr->bkdl', dts, self.dt_projs_weight)
        if self.use_rope:
            ang = rope_2d_angles(H, W, N, x.device)
            Bs = apply_rope(Bs.float(), ang)
            Cs = apply_rope(Cs.float(), ang)

        out = selective_scan(xs.reshape(b, K * d, L), dts.reshape(b, K * d, L), self._A(),
                             Bs.float().contiguous(), Cs.float().contiguous(), self.Ds,
                             self.dt_projs_bias.reshape(-1), force_ref=force_ref).view(b, K, d, L)

        y_hw = out[:, 0] + out[:, 2].flip(-1)
        y_wh = out[:, 1] + out[:, 3].flip(-1)
        y_wh = y_wh.view(b, d, W, H).transpose(2, 3).reshape(b, d, L)
        y = (y_hw + y_wh).transpose(1, 2).reshape(b, H, W, d)
        return y

    def forward(self, x, force_ref=False):
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)                      # [B, H, W, di]
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))  # v_cmon
        y = self.out_norm(self.forward_core(x, force_ref=force_ref))
        y = y * F.silu(z)                               # v_cson ⊙ Norm(SS2D(.))
        return self.dropout(self.out_proj(y))
