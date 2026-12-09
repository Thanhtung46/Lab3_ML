"""Environment and account readiness checks for RRG-Mamba (T4 & L4)."""

import glob
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import warnings
import zipfile
import torch

from scripts import (
    BASE_DIR,
    DATA_DIR,
    MODEL_MD5,
    REPO_DIR,
    RUNS_DIR,
    CheckReport,
    ensure_drive,
    enter_repo,
    find_procs,
)


def _sh(cmd: str):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def _md5(path: str) -> str:
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def check_all() -> None:
    """Run full environment, wheel, repo, dataset, and GPU smoke-test checks."""
    warnings.filterwarnings('ignore')
    rep = CheckReport(width=42)
    ensure_drive()

    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    whl_dir = f'{BASE_DIR}/wheels_l4' if cap == (8, 9) else f'{BASE_DIR}/wheels'
    rep.chk(
        'GPU T4 (sm_75) hoặc L4 (sm_89)',
        cap in [(7, 5), (8, 9)],
        f"{torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) -> {os.path.basename(whl_dir)}"
        if cap else 'KHÔNG CÓ GPU – Runtime > Change runtime type > T4/L4',
    )
    rep.chk(
        'Python 3.13 + torch 2.14.1',
        sys.version_info[:2] == (3, 13) and torch.__version__.startswith('2.14.1'),
        f'py {sys.version.split()[0]} | torch {torch.__version__}',
    )

    if importlib.util.find_spec('mamba_ssm') is None:
        _sh(f'pip install -q --no-deps {whl_dir}/causal_conv1d-*.whl {whl_dir}/mamba_ssm-*.whl')
    _sh('pip install -q einops timm yacs torchcam ml_collections')

    try:
        from mamba_ssm import Mamba
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # noqa: F401
        from causal_conv1d import causal_conv1d_fn  # noqa: F401
        x = torch.randn(2, 16, 32, device='cuda', requires_grad=True)
        Mamba(d_model=32).cuda()(x).sum().backward()
        rep.chk(
            'mamba-ssm + causal-conv1d (GPU fwd/bwd)',
            True,
            f"{importlib.metadata.version('mamba-ssm')} / {importlib.metadata.version('causal-conv1d')}",
        )
    except Exception as e:
        rep.chk('mamba-ssm + causal-conv1d (GPU fwd/bwd)', False, repr(e)[:150])

    deps = ['einops', 'timm', 'yacs', 'torchcam', 'ml_collections', 'cv2', 'pandas', 'scipy']
    miss = [m for m in deps if importlib.util.find_spec(m) is None]
    rep.chk('Thư viện phụ', not miss, 'thiếu: ' + ', '.join(miss) if miss else ' '.join(deps))
    rep.chk(
        'Wheel + requirements trên Drive',
        len(glob.glob(f'{whl_dir}/*.whl')) == 2 and os.path.exists(f'{BASE_DIR}/requirements_colab.txt'),
        ', '.join(os.path.basename(f) for f in glob.glob(f'{whl_dir}/*.whl')),
    )

    need = [
        'modules/ContraNorm.py', 'modules/Bi_direct_adapter.py', 'modules/forebacklearning.py',
        'modules/old_forebacklearning.py', 'modules/standard_trans.py', 'modules/logger.py',
        'modules/metrics.py', 'modules/loss.py', 'modules/balanced_sampler.py', 'config_swin.py',
        'swintrans', 'vit', 'configs', 'pycocoevalcap/meteor', 'pycocoevalcap/rouge',
        'pycocoevalcap/tokenizer', 'pycocoevalcap/meteor/data/paraphrase-en.gz',
        'models/gdlm.py', 'models/ss2d.py', 'models/mambair.py',
    ]
    missing_mods = [p for p in need if not os.path.exists(f'{REPO_DIR}/{p}')]
    rep.chk(
        f'Module khôi phục ({len(need)} mục)',
        not missing_mods,
        'thiếu: ' + ', '.join(missing_mods) if missing_mods else 'đủ (gồm GDLM, SS2D, mambaIR)',
    )
    model_py = f'{REPO_DIR}/models/model.py'
    if os.path.exists(model_py):
        m_md5 = _md5(model_py)
        rep.chk('model.py đã vá (có GDLM)', m_md5 == MODEL_MD5, 'md5 ' + m_md5[:8])
    else:
        rep.chk('model.py đã vá (có GDLM)', False, f'không thấy {model_py}')

    utils_py = f'{REPO_DIR}/modules/utils.py'
    if os.path.exists(utils_py):
        utils_txt = open(utils_py, encoding='utf-8').read()
        rep.chk('utils.py có cờ GDLM', all(f in utils_txt for f in ['--use_gdlm', '--gdlm_input', '--gdlm_fusion', '--gdlm_no_rope']))
    else:
        rep.chk('utils.py có cờ GDLM', False, f'không thấy {utils_py}')

    ve_py = f'{REPO_DIR}/modules/visual_extractor.py'
    if os.path.exists(ve_py):
        ve_txt = open(ve_py, encoding='utf-8').read()
        rep.chk('visual_extractor.py có import CAM + mambaIR', all(f in ve_txt for f in ['from .cam import CAM', 'self.mambaIR = MambaIR']))
    else:
        rep.chk('visual_extractor.py có import CAM + mambaIR', False, f'không thấy {ve_py}')

    orig_miss = [f for f in ['models/model.py.orig', 'modules/utils.py.orig', 'modules/visual_extractor.py.orig'] if not os.path.exists(f'{REPO_DIR}/{f}')]
    rep.chk('Bản gốc *.orig', not orig_miss, 'thiếu: ' + ', '.join(orig_miss) if orig_miss else 'đủ 3 file')

    zip_path = f'{BASE_DIR}/data/iu_xray.zip'
    rep.chk('iu_xray.zip trên Drive', os.path.exists(zip_path), '%.0f MB' % (os.path.getsize(zip_path) / 2**20) if os.path.exists(zip_path) else '')
    if os.path.exists(zip_path) and (not os.path.exists(f'{DATA_DIR}/annotation.json') or not os.path.isdir(f'{DATA_DIR}/images')):
        zipfile.ZipFile(zip_path).extractall('/content/data')
    if os.path.exists(DATA_DIR):
        shutil.copy(f'{REPO_DIR}/files/iu_xray/labels.json', f'{DATA_DIR}/labels.json')

    try:
        ann = json.load(open(f'{DATA_DIR}/annotation.json'))
        lab = json.load(open(f'{DATA_DIR}/labels.json'))
        imgs = [ip for v in ann.values() for it in v for ip in it['image_path']]
        mi = sum(not os.path.exists(f'{DATA_DIR}/images/{ip}') for ip in imgs)
        ml = sum('-'.join(it['id'].split('-')[:2]) not in lab for v in ann.values() for it in v)
        rep.chk('Ảnh IU giải nén ở /content/data', mi == 0 and ml == 0, f"{ {k: len(v) for k, v in ann.items()} } | thiếu ảnh {mi} | thiếu nhãn {ml}")
    except Exception as e:
        rep.chk('Ảnh IU giải nén ở /content/data', False, repr(e)[:150])

    dang_train = bool(find_procs('main.py', '--exp_name'))
    gpu_free = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0

    for name, extra in [('w/o GDLM', ''), ('có GDLM feature-base', ' --use_gdlm --gdlm_input feature --gdlm_size base')]:
        if dang_train or gpu_free < 4:
            rep.skip(f'Smoke test ảnh thật – {name}', f'bỏ qua: đang train nền (GPU trống {gpu_free:.1f} GB) – không phải lỗi')
            continue
        try:
            enter_repo()
            from modules.utils import parse_args
            from modules.tokenizers import Tokenizer
            from models.model import R2GenModel
            from modules.dataloaders import R2DataLoader

            sys.argv = ['main.py'] + (
                '--data_dir /content/data --label_path labels.json --dataset_name iu_xray --max_seq_length 60 --threshold 3 '
                '--batch_size 4 --num_workers 2 --ve_name densenet121 --ed_name r2gen --cfg configs/swin_tiny_patch4_window7_224.yaml --seed 9233 '
                '--addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15' + extra
            ).split()
            args, config = parse_args()
            tok = Tokenizer(args)
            dl = R2DataLoader(args, tok, split='train', shuffle=True)
            b = next(iter(dl))
            images, rids = b[1].cuda(), b[2].cuda()
            torch.cuda.reset_peak_memory_stats()
            model = R2GenModel(args, tok, None, config).cuda().train()
            out = model(images, rids, mode='train')
            out[0].mean().backward()
            rep.chk(
                f'Smoke test ảnh thật – {name}',
                True,
                f'batch {tuple(images.shape)} -> {tuple(out[0].shape)}, backward OK, '
                f'{sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M tham số, '
                f'VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GB',
            )
            del model, out
            torch.cuda.empty_cache()
        except Exception:
            rep.chk(f'Smoke test ảnh thật – {name}', False, traceback.format_exc()[-400:])

    java = _sh('java -version').stderr.split('\n')[0]
    rep.chk('Java (cho METEOR)', bool(java), java)

    if os.path.isdir(REPO_DIR):
        try:
            enter_repo(clear_prefixes=('pycocoevalcap', 'modules'))
            from modules.metrics import compute_scores
            s = compute_scores({0: ['the heart is normal in size .']}, {0: ['the heart is normal .']})
            rep.chk('Tính BLEU/METEOR/ROUGE (CPU)', s.get('METEOR', 0) > 0, {k: round(v, 3) for k, v in s.items()})
        except Exception as e:
            rep.chk('Tính BLEU/METEOR/ROUGE (CPU)', False, repr(e)[:150])
    else:
        rep.chk('Tính BLEU/METEOR/ROUGE (CPU)', False, f'không thấy {REPO_DIR}')

    rep.print_summary('CÀI ĐẶT HOÀN TẤT', 'CÒN {} MỤC CHƯA ĐẠT')


def check_account() -> None:
    """Lightweight read-only check after switching Colab accounts (does not touch GPU)."""
    ensure_drive()
    rep = CheckReport(width=58)

    rep.chk(
        'GPU / Python / torch',
        torch.cuda.is_available(),
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không GPU'} | py {sys.version.split()[0]} | torch {torch.__version__}",
    )
    rep.chk('Thấy thư mục dự án qua lối tắt MyDrive', os.path.isdir(REPO_DIR), REPO_DIR)
    try:
        t = f'{RUNS_DIR}/_kiem_tra_ghi_{int(time.time())}.txt'
        open(t, 'w').write('ok')
        os.remove(t)
        rep.chk('Quyền GHI vào Drive dự án', True, 'ghi + xoá file thử OK')
    except Exception as e:
        rep.chk('Quyền GHI vào Drive dự án', False, repr(e)[:120])

    rep.chk('mamba-ssm trong notebook', importlib.util.find_spec('mamba_ssm') is not None)
    model_py = f'{REPO_DIR}/models/model.py'
    if os.path.exists(model_py):
        m_md5 = _md5(model_py)
        rep.chk('model.py bản có GDLM', m_md5 == MODEL_MD5, m_md5[:8])
    else:
        rep.chk('model.py bản có GDLM', False, f'không thấy {model_py}')

    req_files = ['models/gdlm.py', 'models/ss2d.py', 'models/mambair.py', 'modules/ContraNorm.py', 'modules/Bi_direct_adapter.py', 'pycocoevalcap/meteor/data/paraphrase-en.gz']
    miss = [f for f in req_files if not os.path.exists(f'{REPO_DIR}/{f}')]
    rep.chk('File cài đặt lại đủ', not miss, 'thiếu ' + ', '.join(miss) if miss else 'đủ')

    rep.chk(
        'Dữ liệu IU giải nén',
        os.path.exists(f'{DATA_DIR}/annotation.json') and os.path.exists(f'{DATA_DIR}/labels.json'),
        str({k: len(v) for k, v in json.load(open(f'{DATA_DIR}/annotation.json')).items()}) if os.path.exists(f'{DATA_DIR}/annotation.json') else '',
    )

    tr = find_procs('main.py', '--exp_name')
    if tr:
        maps = open(f'/proc/{min(tr)}/maps').read()
        rep.chk('Tiến trình train dùng kernel CUDA mamba (không phải bản PyTorch chậm)', 'selective_scan' in maps, f'pid {min(tr)}')
    else:
        rep.chk('Tiến trình train đang chạy', False, 'không thấy main.py')

    java = _sh('java -version').stderr.split('\n')[0]
    rep.chk('Java (cho METEOR)', bool(java), java)

    try:
        enter_repo(clear_prefixes=('pycocoevalcap', 'modules'))
        from modules.metrics import compute_scores
        s = compute_scores({0: ['the heart is normal in size .']}, {0: ['the heart is normal .']})
        rep.chk('Tính BLEU/METEOR/ROUGE (CPU)', s.get('METEOR', 0) > 0, {k: round(v, 3) for k, v in s.items()})
    except Exception as e:
        rep.chk('Tính BLEU/METEOR/ROUGE (CPU)', False, repr(e)[:150])

    rep.print_summary('ACCOUNT MỚI ĐÃ SẴN SÀNG', 'CÒN {} MỤC LỖI')
