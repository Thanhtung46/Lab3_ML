# [Lab03] Kiểm tra GDLM / MambaIR trên GPU Colab. Chạy từ thư mục repo:  python tests/test_gdlm_cuda.py
# 1) Kernel CUDA mamba_ssm cho cùng kết quả với bản tham chiếu PyTorch (có và không có RoPE).
# 2) Forward + backward + đo thời gian / VRAM cho các cấu hình GDLM ở kích thước thật (224, batch IU 2 view).
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from models.ss2d import SS2D, _selective_scan_cuda  # noqa: E402
from models.gdlm import build_gdlm  # noqa: E402
from models.mambair import MambaIR  # noqa: E402

assert torch.cuda.is_available(), 'Cần runtime GPU'
assert _selective_scan_cuda is not None, 'Chưa cài mamba_ssm (chạy ô cài wheel trước)'
dev = 'cuda'
torch.manual_seed(0)

print('== 1) CUDA vs tham chiếu ==')
for rope in (True, False):
    m = SS2D(64, use_rope=rope).to(dev)
    x = torch.randn(2, 7, 7, 64, device=dev, requires_grad=True)
    y_cuda = m(x)
    g_cuda = torch.autograd.grad(y_cuda.sum(), x)[0]
    y_ref = m(x, force_ref=True)
    g_ref = torch.autograd.grad(y_ref.sum(), x)[0]
    print(f'rope={rope}: max|dy|={(y_cuda - y_ref).abs().max().item():.2e}  max|dgrad|={(g_cuda - g_ref).abs().max().item():.2e}')
    assert torch.allclose(y_cuda, y_ref, atol=1e-3, rtol=1e-3)


class A:
    pass


print('== 2) Thời gian forward+backward riêng GDLM (n ảnh = batch x 2 view) ==')
for inp, size, n_img in [('feature', 'base', 32), ('image', 'tiny', 32), ('image', 'author', 32), ('image', 'author', 8)]:
    a = A(); a.gdlm_input = inp; a.gdlm_size = size
    g = build_gdlm(a, 1024).to(dev)
    n = sum(p.numel() for p in g.parameters()) / 1e6
    x = torch.randn(n_img, 1024, 7, 7, device=dev) if inp == 'feature' else torch.randn(n_img, 3, 224, 224, device=dev)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    try:
        for _ in range(3):
            g(x, return_tokens=True).sum().backward()
        torch.cuda.synchronize()
        print(f'{inp}-{size} ({n_img} ảnh): {n:.2f}M tham số, {(time.time() - t) / 3:.2f}s/bước, '
              f'VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
    except torch.OutOfMemoryError:
        print(f'{inp}-{size} ({n_img} ảnh): {n:.2f}M tham số, HẾT VRAM')
    del g, x; torch.cuda.empty_cache()

print('== 3) MambaIR (ViT-B/16, IU: 393 token, x_size=(1, 393)) ==')
m = MambaIR(768).to(dev)
y = m(torch.randn(16, 393, 768, device=dev), (1, 393)); y.sum().backward()
print('MambaIR OK', tuple(y.shape))
print('TẤT CẢ ĐẠT')
