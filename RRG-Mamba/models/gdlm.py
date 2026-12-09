# [Lab03 – nhóm tự cài đặt, 29/11/2026] GDLM – Global Dependency Learning Module (RRG-Mamba, IJCAI-25, mục 4.2).
# Repo tác giả (Eleanorhxd/RRG-Mamba @87a2a53) KHÔNG có mã GDLM; file này do nhóm viết lại từ mô tả của bài báo.
#
# Một khối GDLM (GDLMBlock) theo pt. (7)–(11):
#   v_P   = v_S + DPB(v_S)                         (7)  DPB: theo [Chu et al., 2023] = CPVT/PEG, tức DWConv 3x3
#   v_con = Conv(v_P)                              (8)  nhánh tích chập cục bộ (DWConv 3x3 -> GELU -> 1x1)
#   v_M   = Linear(v_cson ⊙ Norm(SS2D(v_rp)))      (9)–(11)  xem models/ss2d.py (RoPE xoay B, C)
#
# GIẢ ĐỊNH của nhóm (bài báo không nêu, ghi vào báo cáo):
#   a) DPB: Chu et al. 2023 là CPVT (Conditional Positional Encoding) – mã hóa vị trí bằng DWConv 3x3 cộng vào đầu vào,
#      khớp đúng dạng pt. (7). ("Dynamic position bias" của CrossFormer là bias cho attention, không áp dụng được cho SSM.)
#   b) pt. (8) và (11) có thêm kết nối residual (x + f(x)) như VMamba, để chồng nhiều khối vẫn train được.
#   c) Không có head attention trong SSM -> tham số num_heads chỉ giữ lại cho khớp giao diện code tác giả.
#
# Hai chế độ đầu vào (--gdlm_input):
#   'image'   : như CODE tác giả – backbone kiểu VMamba chạy trên ảnh thô [B,3,224,224], 4 tầng + PatchMerging.
#   'feature' : như BÀI BÁO – chạy trên bản đồ đặc trưng DenseNet [B,1024,7,7]: v_S = LN(Proj(Flat(v))) (pt. 6).
# Cách ghép vào mô hình (--gdlm_fusion, xem models/model.py):
#   'concat'  (mặc định, như BÀI BÁO pt. 12): chuỗi v_M [HW x C] ghép THEO KÊNH với chuỗi đặc trưng ảnh
#             -> [HW x 2C] đi vào encoder (đây là đặc trưng decoder thực sự dùng).
#   'add_gbl' (như CODE tác giả): vector GDLM cộng vào gbl_feats. Kiểm tra 29/11/2026 cho thấy decoder R2Gen
#             KHÔNG dùng gbl_feats (fc_feats bị bỏ qua trong _forward/_prepare_feature) -> GDLM không nhận
#             gradient, không ảnh hưởng đầu ra. Giữ lại chỉ để minh họa lỗi trong báo cáo.
import torch
import torch.nn as nn

from models.ss2d import SS2D


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class DPB(nn.Module):
    """pt. (7): v_P = v_S + DPB(v_S). DPB = DWConv 3x3 (CPVT/PEG). Vào/ra: [B, H, W, C]."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x):
        return x + self.proj(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class LocalConv(nn.Module):
    """pt. (8): v_con = Conv(v_P), thêm residual (giả định b). Vào/ra: [B, H, W, C]."""

    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.GELU()
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        y = self.pw(self.act(self.dw(x.permute(0, 3, 1, 2))))
        return x + y.permute(0, 2, 3, 1)


class GDLMBlock(nn.Module):
    def __init__(self, dim, d_state=16, expand=2.0, drop_path=0.0, use_rope=True, use_dpb=True):
        super().__init__()
        self.dpb = DPB(dim) if use_dpb else nn.Identity()
        self.conv = LocalConv(dim)
        self.norm = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, d_state=d_state, expand=expand, use_rope=use_rope)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):  # [B, H, W, C]
        x = self.dpb(x)                                   # (7)
        x = self.conv(x)                                  # (8)
        return x + self.drop_path(self.ss2d(self.norm(x)))  # (9)–(11) + residual


class PatchMerging2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        H, W = x.shape[1], x.shape[2]
        if H % 2 or W % 2:
            x = nn.functional.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


# Cấu hình cho chế độ 'feature' (bài báo có GDLM-T/S/B ở Bảng 5 nhưng không nêu thông số) – GIẢ ĐỊNH của nhóm.
FEATURE_CFGS = {'tiny': dict(dim=256, depth=2), 'small': dict(dim=384, depth=4), 'base': dict(dim=512, depth=6)}
# Cấu hình cho chế độ 'image'. 'author' = đúng giá trị code tác giả truyền vào; T/S/B theo VMamba v1.
IMAGE_CFGS = {'author': dict(embed_dim=96, depths=[3, 6, 21, 6]),
              'tiny': dict(embed_dim=96, depths=[2, 2, 9, 2]),
              'small': dict(embed_dim=96, depths=[2, 2, 27, 2]),
              'base': dict(embed_dim=128, depths=[2, 2, 27, 2])}


class GDLM(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1024, embed_dim=96,
                 depths=(3, 6, 21, 6), num_heads=(2, 4, 8, 16), input_type='image', feat_dim=1024,
                 feat_depth=6, d_state=16, expand=2.0, drop_path_rate=0.1, use_rope=True, use_dpb=True, **kwargs):
        super().__init__()
        assert input_type in ('image', 'feature')
        self.input_type = input_type
        self.num_heads = num_heads  # không dùng (SSM không có head), giữ cho khớp giao diện tác giả
        blk = dict(d_state=d_state, expand=expand, use_rope=use_rope, use_dpb=use_dpb)

        if input_type == 'image':
            self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.embed_norm = nn.LayerNorm(embed_dim)
            dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
            self.stages = nn.ModuleList()
            self.downsamples = nn.ModuleList()
            dim, k = embed_dim, 0
            for i, dep in enumerate(depths):
                self.stages.append(nn.Sequential(*[GDLMBlock(dim, drop_path=dpr[k + j], **blk) for j in range(dep)]))
                k += dep
                if i < len(depths) - 1:
                    self.downsamples.append(PatchMerging2D(dim))
                    dim *= 2
            self.num_features = dim
        else:
            # pt. (6): v_S = LN(Proj(Flat(v)))
            dim = embed_dim
            self.proj = nn.Linear(feat_dim, dim)
            self.embed_norm = nn.LayerNorm(dim)
            dpr = torch.linspace(0, drop_path_rate, feat_depth).tolist()
            self.stages = nn.ModuleList([nn.Sequential(*[GDLMBlock(dim, drop_path=dpr[j], **blk)
                                                         for j in range(feat_depth)])])
            self.downsamples = nn.ModuleList()
            self.num_features = dim

        self.norm = nn.LayerNorm(self.num_features)
        self.head = nn.Linear(self.num_features, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, return_tokens=False):
        """'image':   x [B, 3, H, W]          (224 -> lưới cuối 7x7, trùng lưới DenseNet-121)
           'feature': x [B, C_feat, h, w] (vd. DenseNet [B,1024,7,7])
           return_tokens=False -> [B, num_classes]           (LN -> AvgPool -> Linear, như giao diện tác giả)
           return_tokens=True  -> [B, h, w, num_classes]     (chuỗi v_M theo từng vị trí, dùng cho pt. 12)"""
        if self.input_type == 'image':
            x = self.embed_norm(self.patch_embed(x).permute(0, 2, 3, 1))
        else:
            x = self.embed_norm(self.proj(x.permute(0, 2, 3, 1)))
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        x = self.norm(x)
        if return_tokens:
            return self.head(x)
        return self.head(x.mean(dim=(1, 2)))  # LN -> AvgPool -> Linear


def build_gdlm(args, num_features):
    """Tạo GDLM từ cờ dòng lệnh. num_features = số chiều gbl_feats của visual extractor (DenseNet-121: 1024)."""
    input_type = getattr(args, 'gdlm_input', 'image')
    size = getattr(args, 'gdlm_size', 'author' if input_type == 'image' else 'base')
    common = dict(num_classes=num_features, use_rope=not getattr(args, 'gdlm_no_rope', False),
                  use_dpb=not getattr(args, 'gdlm_no_dpb', False))
    if input_type == 'image':
        cfg = IMAGE_CFGS[size]
        return GDLM(img_size=224, patch_size=4, in_chans=3, embed_dim=cfg['embed_dim'], depths=cfg['depths'],
                    num_heads=[2, 4, 8, 16], input_type='image', **common)
    cfg = FEATURE_CFGS['base' if size == 'author' else size]
    return GDLM(input_type='feature', feat_dim=num_features, embed_dim=cfg['dim'], feat_depth=cfg['depth'], **common)
