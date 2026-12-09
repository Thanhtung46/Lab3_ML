# [Lab03 – TV3 Cường, 26/11/2026] Bản vá của models/model.py gốc (RRG-Mamba commit 87a2a53). Bản gốc: model.py.orig
#  1) Bỏ `from RRG-Mamba import GDLM` (sai cú pháp; repo không có GDLM). GDLM (nhóm cài lại, models/gdlm.py)
#     import lười và CHỈ khi chạy với cờ --use_gdlm (mặc định tắt => bản "w/o GDLM" = CAMANet + ContraNorm + adapter).
#     Cờ phụ: --gdlm_input image|feature, --gdlm_size author|tiny|small|base, --gdlm_no_rope, --gdlm_no_dpb.
#  2) Sửa lỗi thụt lề ở khối m_feats (gây IndentationError).
#  3) Hỗ trợ cả ảnh 2 view (IU X-Ray, images: B×2×C×H×W) lẫn 1 view (MIMIC/ViX-Ray, B×C×H×W);
#     bản gốc luôn gọi images[:, 0] / images[:, 1] nên sai với dữ liệu 1 ảnh.
#  Cách ghép GDLM giữ nguyên như code tác giả: đầu ra GDLM (1024-d) CỘNG vào gbl_feats.
import torch
import torch.nn as nn
import numpy as np

from modules.visual_extractor import VisualExtractor
from modules.my_encoder_decoder import EncoderDecoder as r2gen
from modules.standard_trans import EncoderDecoder as st_trans
from modules.cam_attn_con import  CamAttnCon
from modules.my_encoder_decoder import LayerNorm
from modules.old_forebacklearning import ForeBackLearning


class R2GenModel(nn.Module):
    def __init__(self, args, tokenizer, logger = None, config = None):
        super(R2GenModel, self).__init__()
        self.args = args
        self.addcls = args.addcls
        self.vis = args.vis
        self.tokenizer = tokenizer
        self.visual_extractor = VisualExtractor(args, logger, config)
        self.fbl = args.fbl
        self.wmse = args.wmse
        self.attn_cam = args.attn_cam
        
        
        self.use_gdlm = getattr(args, 'use_gdlm', False)
        self.Mamba = None
        self.gdlm_input = getattr(args, 'gdlm_input', 'image')
        self.gdlm_fusion = getattr(args, 'gdlm_fusion', 'concat')
        feat_dim = self.visual_extractor.num_features
        if self.use_gdlm:
            from models.gdlm import build_gdlm  # nhóm cài đặt lại, xem models/gdlm.py
            # --gdlm_input image  : như code tác giả (img 224, patch 4, embed 96, depths [3,6,21,6] khi --gdlm_size author)
            # --gdlm_input feature: như bài báo (chạy trên bản đồ đặc trưng DenseNet, pt. 6–12)
            # num_classes = số chiều đặc trưng của backbone (DenseNet-121: 1024; tác giả cố định 1024 nên ResNet-101 lỗi)
            self.Mamba = build_gdlm(args, feat_dim)
            if self.gdlm_fusion == 'concat':
                # pt. (12): Concat(v_G, v_M) theo kênh -> encoder nhận 2C chiều (att_embed: Linear(d_vf, d_model))
                feat_dim = 2 * feat_dim
                args.d_vf = feat_dim

        if self.fbl:
            #self.fore_back_learn = ForeBackLearning(fore_t=args.fore_t, back_t=args.back_t, norm=LayerNorm(self.visual_extractor.num_features))
            self.fore_back_learn = ForeBackLearning(norm=LayerNorm(feat_dim))
        if self.attn_cam:
            self.attn_cam_con = CamAttnCon(method=args.attn_method, topk= args.topk, layer_id=args.layer_id, vis=args.vis)
        self.sub_back = args.sub_back
        self.records = []
        if args.ed_name == 'r2gen':
            self.encoder_decoder = r2gen(args, tokenizer)
        elif args.ed_name == 'st_trans':
            self.encoder_decoder = st_trans(args, tokenizer)
        else:
            raise NotImplementedError
        # if args.dataset_name == 'iu_xray':
        #     self.forward = self.forward_iu_xray
        # else:
        #     self.forward = self.forward_mimic_cxr

    def __str__(self):
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)


    def _apply_gdlm(self, images, patch_feats, gbl_feats):
        """Chạy GDLM và ghép vào đặc trưng ảnh. patch_feats: [B, n_views*h*w, C]; gbl_feats: [B, C]."""
        n_views = images.shape[1] if images.dim() == 5 else 1
        B, Ltot, C = patch_feats.shape
        if self.gdlm_input == 'feature':
            side = int(round((Ltot // n_views) ** 0.5))
            assert n_views * side * side == Ltot, \
                f'--gdlm_input feature cần lưới vuông cho mỗi view (nhận {Ltot} token, {n_views} view)'
            inp = patch_feats.reshape(B * n_views, side, side, C).permute(0, 3, 1, 2)  # [B*nv, C, h, w]
        else:
            inp = images.flatten(0, 1) if images.dim() == 5 else images              # [B*nv, 3, 224, 224]

        if self.gdlm_fusion == 'add_gbl':  # như code tác giả (không có tác dụng – xem models/gdlm.py)
            m_feats = self.Mamba(inp).view(B, n_views, -1).mean(dim=1)
            assert m_feats.shape == gbl_feats.shape, \
                f'GDLM trả về {tuple(m_feats.shape)}, cần {tuple(gbl_feats.shape)} để cộng vào gbl_feats'
            return patch_feats, gbl_feats + m_feats

        # 'concat' – pt. (12): ghép v_M (theo từng vị trí) với chuỗi đặc trưng ảnh theo kênh
        m_tok = self.Mamba(inp, return_tokens=True)                                   # [B*nv, h, w, C]
        m_tok = m_tok.reshape(B, -1, m_tok.shape[-1])                                 # [B, nv*h*w, C], cùng thứ tự token
        assert m_tok.shape == patch_feats.shape, \
            f'GDLM trả về lưới {tuple(m_tok.shape)}, cần {tuple(patch_feats.shape)} để ghép (dùng --gdlm_fusion add_gbl nếu lưới khác)'
        return torch.cat((patch_feats, m_tok), dim=-1), gbl_feats

    def forward(self, images, targets=None,labels=None, mode='train'):# update_opts=update_opts这些额外添加
        fore_map, total_attns, weights, attns, idxs, align_attns_train = None, None, None, None, None, None
        clip_loss, logits = None, None
        if self.addcls:
            
            patch_feats, gbl_feats, logits, cams = self.visual_extractor(images)

            if self.use_gdlm:
                patch_feats, gbl_feats = self._apply_gdlm(images, patch_feats, gbl_feats)

            #if self.fbl and labels is not None:
            if self.fbl:
                fore_rep, back_rep, fore_map = self.fore_back_learn(patch_feats, cams, logits)
                if self.sub_back:
                    patch_feats = patch_feats - back_rep
                patch_feats = torch.cat((fore_rep, patch_feats), dim=1)

        else:
            patch_feats, gbl_feats = self.visual_extractor(images)
        if mode == 'train':
            output, fore_rep_encoded, target_embed, align_attns, clip_loss = self.encoder_decoder(gbl_feats, patch_feats, targets, mode='forward')
            if self.addcls and self.attn_cam:
                total_attns, idxs, align_attns_train = self.attn_cam_con(fore_rep_encoded, target_embed, align_attns, targets)
                # print(weights)
        elif mode == 'sample':
            output, _, attns = self.encoder_decoder(gbl_feats, patch_feats, mode='sample')
            # output = None
        else:
            raise ValueError
        if mode == 'train':
            if self.addcls:
                return output, logits, cams, fore_map, total_attns, idxs, align_attns_train, clip_loss
            else:
                return output, clip_loss
        # return output, attns
        
        return output, attns, logits



