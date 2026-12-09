"""Training queue launcher, monitoring, skip/reopen, and lock inspection for IU X-Ray."""

import glob
import os
import re
import subprocess
import time
import torch

from scripts import REPO_DIR, RUNS_DIR, ensure_drive, find_procs

BASE_ARGS = (
    '--data_dir /content/data --label_path labels.json --dataset_name iu_xray --max_seq_length 60 --threshold 3 '
    '--batch_size 32 --num_workers 2 --epochs 100 --lr_ve 1e-3 --lr_ed 2e-3 --ve_name densenet121 --ed_name r2gen '
    '--cfg ./configs/swin_tiny_patch4_window7_224.yaml --early_stop 50 --weight_decay 5e-5 --optim Adam '
    '--decay_epochs 50 --warmup_epochs 0 --warmup_lr 1e-4 --lr_scheduler step --decay_rate 0.8 --seed 9233 '
    '--addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15'
)

EXPERIMENTS = {
    'iu_full_gdlm': '--use_gdlm --gdlm_input feature --gdlm_size base --gdlm_fusion concat',
    'iu_wo_gdlm': '',
}


def start_train(nguoi_chay: str = 'Tung', chay_ban=None) -> None:
    """Launch background training queue on Colab with LOCK & auto-resume."""
    ensure_drive()
    if chay_ban is None:
        chay_ban = ['iu_full_gdlm', 'iu_wo_gdlm']

    assert os.path.exists(REPO_DIR), (
        'Không thấy thư mục dự án. Bạn cùng nhóm: mở link thư mục Lab03_RRG_Mamba được chia sẻ (quyền Chỉnh sửa) '
        '-> chuột phải -> Sắp xếp -> Thêm lối tắt -> My Drive, rồi chạy lại.'
    )

    running = find_procs('queue_iu.sh')
    if running:
        print('Hàng đợi ĐANG chạy trên runtime này (pid', running, ') -> không làm gì')
        return
    if not torch.cuda.is_available():
        print('⏸️ Runtime này KHÔNG có GPU (account hết hạn mức?) -> không chạy train. Đổi Runtime -> T4/L4 GPU hoặc dùng account khác.')
        return

    assert os.path.exists('/content/data/iu_xray/annotation.json'), 'Chưa giải nén dữ liệu -> chạy ô 1.1 Kiểm tra toàn bộ trước'

    unknown = [e for e in chay_ban if e not in EXPERIMENTS]
    assert not unknown, f'Tên bản train không hợp lệ: {unknown}. Chỉ hỗ trợ: {list(EXPERIMENTS.keys())}'

    lines = ['#!/bin/bash', f'cd {REPO_DIR}']
    for exp in chay_ban:
        extra = EXPERIMENTS[exp]
        run = f'{RUNS_DIR}/{exp}'
        cmd = (
            f'python main.py --exp_name {exp} {BASE_ARGS} {extra} --save_dir {run}/checkpoints '
            f'--record_dir {run}/records --logs_folder {run}/tensorboard --output {run}/output'
        )
        os.makedirs(f'{run}/checkpoints', exist_ok=True)
        lines += [
            f'if [ -f {run}/DONE ]; then echo "{exp}: bỏ qua – $(head -c 90 {run}/DONE)"',
            f'elif [ -f {run}/LOCK ] && [ $(( $(date +%s) - $(stat -c %Y {run}/LOCK) )) -lt 1200 ]; then echo "{exp}: người khác đang chạy ($(cat {run}/LOCK)), bỏ qua"',
            'else',
            f'  echo "{nguoi_chay} $(date)" > {run}/LOCK; (while true; do sleep 300; touch {run}/LOCK; done) & HB=$!',
            f'  cat <<\'EOF_CMD\' > {run}/command.txt\n{cmd}\nEOF_CMD',
            f'  RES=""; ls {run}/checkpoints/*/*.pth >/dev/null 2>&1 && RES="--resume"',
            f'  echo "=== START {nguoi_chay} $(date) $RES ===" >> {run}/train.log',
            f'  {cmd} $RES >> {run}/train.log 2>&1; CODE=$?',
            f'  kill $HB; rm -f {run}/LOCK',
            f'  echo "EXIT=$CODE $(date)" >> {run}/train.log',
            f'  if [ $CODE -eq 0 ]; then touch {run}/DONE; else exit $CODE; fi',
            'fi',
        ]

    open('/content/queue_iu.sh', 'w').write('\n'.join(lines) + '\n')
    subprocess.Popen('nohup setsid bash /content/queue_iu.sh > /content/queue_iu.log 2>&1 &', shell=True)
    print('Đã chạy nền:', chay_ban, '| người chạy:', nguoi_chay, '| xem /content/queue_iu.log và runs/<exp>/train.log')


def monitor_train(wait: int = 0) -> None:
    """Display training progress, epoch metrics, checkpoints, and GPU usage."""
    ensure_drive()
    if wait > 0:
        time.sleep(wait)

    q_pids = find_procs('queue_iu.sh')
    print('Hàng đợi đang chạy:', q_pids or 'KHÔNG', '| giờ', time.strftime('%H:%M UTC'))

    for exp in ['iu_full_gdlm', 'iu_wo_gdlm']:
        log_path = f'{RUNS_DIR}/{exp}/train.log'
        done_path = f'{RUNS_DIR}/{exp}/DONE'
        dtxt = open(done_path).read() if os.path.exists(done_path) else ''
        status = '| ⏭️ BỎ QUA (chưa train)' if dtxt.startswith('BO_QUA') else ('| DONE' if os.path.exists(done_path) else '')
        print('=' * 25, exp, status)
        if not os.path.exists(log_path):
            print('chưa bắt đầu')
            continue

        txt = open(log_path, errors='ignore').read().replace('\r', '\n')
        rows, ep = {}, None
        for m in re.finditer(r'INFO \t(\w+)\s*: (\S+)', txt):
            k, v = m.group(1), m.group(2)
            if k == 'epoch':
                ep = int(v)
                rows[ep] = {}
            elif ep is not None:
                try:
                    rows[ep][k] = float(v)
                except ValueError:
                    pass

        keys = ['ce_loss', 'val_BLEU_1', 'val_BLEU_4', 'val_METEOR', 'val_ROUGE_L', 'test_BLEU_4', 'test_METEOR', 'test_ROUGE_L']
        if rows:
            print('epoch | ' + ' | '.join(keys))
            for e, r in list(rows.items())[-8:]:
                print(f'{e:5d} | ' + ' | '.join(f'{r.get(k, float("nan")):.4f}' for k in keys))

        bars = [l for l in txt.split('\n') if 'Epoch' in l and 'it' in l]
        if bars:
            print('tiến độ:', bars[-1].strip()[-140:])
        print([l.strip() for l in txt.split('\n') if any(w in l for w in ('START', 'EXIT=', 'Traceback', 'Error', 'current best'))][-4:])
        ckpts = [(os.path.basename(p), time.strftime('%H:%M', time.gmtime(os.path.getmtime(p)))) for p in glob.glob(f'{RUNS_DIR}/{exp}/checkpoints/*/*.pth')]
        print('checkpoint:', ckpts)

    print(subprocess.run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader', shell=True, capture_output=True, text=True).stdout)


def toggle_skip(ban: str = 'iu_wo_gdlm', hanh_dong: str = 'bo_qua') -> None:
    """Skip or re-open an experiment in the training queue without stopping active runs."""
    ensure_drive()
    run = f'{RUNS_DIR}/{ban}'
    done_file = f'{run}/DONE'
    os.makedirs(run, exist_ok=True)
    cu = open(done_file).read().strip() if os.path.exists(done_file) else ''

    if hanh_dong == 'bo_qua':
        if cu and not cu.startswith('BO_QUA'):
            print(f'{ban} đã train XONG thật – không cần bỏ qua')
        elif os.path.exists(f'{run}/LOCK') and time.time() - os.path.getmtime(f'{run}/LOCK') < 1200:
            print(f'⚠️ {ban} đang được train ({open(f"{run}/LOCK").read().strip()}) – không bỏ qua được bằng ô này')
        else:
            open(done_file, 'w').write(
                f'BO_QUA: tạm bỏ khỏi hàng đợi lúc {time.strftime("%d/%m %H:%M UTC")} – chưa train. '
                'Xóa file này (ô BỎ QUA/MỞ LẠI, hanh_dong="mo_lai") khi muốn train.\n'
            )
            print(f'✅ Đã bỏ {ban} khỏi hàng đợi. Bản đang train không bị ảnh hưởng; xong bản đó, hàng đợi sẽ dừng.')
    else:
        if cu.startswith('BO_QUA'):
            os.remove(done_file)
            print(f'✅ Đã mở lại {ban}: chạy ô 2.1 TRAIN với chay_ban=["{ban}"] để train')
        elif cu:
            print(f'{ban} đã train XONG thật – không xóa')
        else:
            print(f'{ban} không bị bỏ qua – không cần làm gì')


def check_lock(ban: str = 'iu_full_gdlm') -> None:
    """Inspect LOCK file, heartbeat age, logged epochs, and checkpoint states (read-only)."""
    ensure_drive()
    run = f'{RUNS_DIR}/{ban}'
    now = time.time()
    if os.path.exists(f'{run}/LOCK'):
        age = now - os.path.getmtime(f'{run}/LOCK')
        status = 'CÒN HIỆU LỰC (người khác bị chặn)' if age < 1200 else 'HẾT HẠN'
        print(f'LOCK: "{open(f"{run}/LOCK").read().strip()}" | nhịp tim cách đây {age/60:.1f} phút ->', status)
    else:
        print('LOCK: không có (không ai đang giữ bản này)')

    log_path = f'{run}/train.log'
    if not os.path.exists(log_path):
        print(f'\nChưa có file log: {log_path} (bản {ban} chưa bắt đầu train)')
    else:
        txt = open(log_path, errors='ignore').read().replace('\r', '\n')
        starts = re.findall(r'=== START[^=]*===', txt)
        print(f'\nCác lần bắt đầu/resume ({len(starts)}):')
        for s in starts:
            print('  ', s)

        eps = [int(e) for e in re.findall(r'INFO \t\s*epoch\s*: (\d+)', txt)]
        if eps:
            dup = sorted({e for e in eps if eps.count(e) > 1})
            miss = sorted(set(range(min(eps), max(eps) + 1)) - set(eps))
            print('\nEpoch đã ghi log:', f'{min(eps)}..{max(eps)}', '| trùng:', dup or 'không', '| thiếu:', miss or 'không')

    ckpt_dir = f'{run}/checkpoints/{ban}'
    if os.path.exists(ckpt_dir):
        for fname in sorted(f for f in os.listdir(ckpt_dir) if f.endswith('.pth')):
            c = torch.load(f'{ckpt_dir}/{fname}', map_location='cpu', weights_only=False)
            mtime = time.strftime('%H:%M', time.gmtime(os.path.getmtime(f'{ckpt_dir}/{fname}')))
            print(f'{fname:24s} epoch {c["epoch"]:3d} | best_epoch {c.get("best_epoch")} | sửa lúc {mtime} UTC')
            del c

    mains = find_procs(f'--exp_name {ban}')
    print('\nTiến trình train bản này trên runtime này:', mains or 'không có')
