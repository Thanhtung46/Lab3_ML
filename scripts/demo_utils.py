"""VRAM cleanup, inference demo, and DenseNet-121 CPU test utilities."""

import gc
import json
import os
import subprocess
import sys
import time
import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from scripts import DATA_DIR, RUNS_DIR, ensure_drive, enter_repo, find_procs


def free_vram(ns=None) -> None:
    """Release cached notebook GPU variables without touching background training."""
    if ns is not None:
        for v in ['model', 'out', 'images', 'rids', 'rmask', 'b', 'x', 'img', 'rid', 'lab', 'gen', 'dl', 'opt', 'g', 'y', 'm']:
            ns.pop(v, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print('notebook đang giữ: %.2f GB (cấp phát) / %.2f GB (cache)' % (torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30))
        print('GPU trống: %.2f GB' % (torch.cuda.mem_get_info()[0] / 2**30))
    print(subprocess.run('nvidia-smi --query-compute-apps=pid,used_memory --format=csv', shell=True, capture_output=True, text=True).stdout)


def run_demo(run_name: str = 'iu_full_gdlm', test_idx=(0, 100, 300), my_images=None) -> None:
    """Generate radiology reports on sample IU X-Ray images using best checkpoint."""
    ensure_drive()
    run_dir = f'{RUNS_DIR}/{run_name}'
    ckpt_path = f'{run_dir}/checkpoints/{run_name}/model_best.pth'

    torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0

    if find_procs('main.py', '--exp_name'):
        print('⏸️ Đang có train chạy nền -> bỏ qua demo, chạy lại khi train xong')
        return
    if not os.path.exists(ckpt_path):
        print(f'⏸️ Chưa có checkpoint {ckpt_path} -> bản {run_name} chưa train')
        return
    if free_gb < 3:
        print(f'⏸️ GPU chỉ còn {free_gb:.1f} GB trống (đang train) -> bỏ qua demo, chạy lại khi train xong')
        return

    cmd_path = f'{run_dir}/command.txt'
    if not os.path.exists(cmd_path):
        print(f'⏸️ Thiếu file {cmd_path} -> không thể khôi phục tham số của bản {run_name}')
        return

    enter_repo()
    from modules.utils import parse_args
    from modules.tokenizers import Tokenizer
    from models.model import R2GenModel
    from modules.dataloaders import R2DataLoader

    cmd = open(cmd_path).read().split()
    sys.argv = ['main.py'] + [a for a in cmd[2:]]
    args, config = parse_args()
    args.batch_size = 1
    tok = Tokenizer(args)

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = R2GenModel(args, tok, None, config)
    model.load_state_dict(ck['state_dict'])
    model = model.cuda().eval()
    print(f'Checkpoint: {run_name} – epoch {ck["epoch"]} (best epoch {ck.get("best_epoch")}) | vocab {len(tok.idx2token)} | GPU trống {free_gb:.1f} GB')

    test_dl = R2DataLoader(args, tok, split='test', shuffle=False)
    tf = test_dl.transform

    def sinh_bao_cao(img2):
        with torch.no_grad():
            out = model(img2.unsqueeze(0).cuda(), mode='sample')[0]
        return tok.decode_batch(out.cpu().numpy())[0]

    def hien(paths, gt, gen, title):
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        for a, p in zip(ax, paths):
            a.imshow(Image.open(p).convert('L'), cmap='gray')
            a.axis('off')
        fig.suptitle(title)
        plt.show()
        if gt:
            print('GỐC   :', gt)
        print('SINH RA:', gen, '\n')

    if my_images:
        assert len(my_images) == 2, f'IU X-Ray cần đúng 2 ảnh (thẳng, nghiêng), nhận được {len(my_images)}'
        for p in my_images:
            assert os.path.exists(p), f'Không tìm thấy file ảnh: {p}'
        hien(my_images, None, sinh_bao_cao(torch.stack([tf(Image.open(p).convert('RGB')) for p in my_images])), 'Ảnh của bạn')
    else:
        ds = test_dl.dataset
        for i in test_idx:
            ex = ds.examples[i]
            _, img, rid, *_ = ds[i]
            hien([os.path.join(ds.image_dir, p) for p in ex['image_path']], tok.decode(rid[1:]), sinh_bao_cao(img), f'test #{i} – {ex["id"]}')

    del model
    torch.cuda.empty_cache()


def test_densenet_cpu() -> None:
    """Run standalone ImageNet-pretrained DenseNet-121 on CPU on one IU X-Ray image."""
    torch.set_num_threads(1)
    ex = json.load(open(f'{DATA_DIR}/annotation.json'))['test'][0]
    img_path = f"{DATA_DIR}/images/{ex['image_path'][0]}"

    w = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1
    m = torchvision.models.densenet121(weights=w).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    x = tf(Image.open(img_path).convert('RGB')).unsqueeze(0)

    t0 = time.time()
    with torch.no_grad():
        fmap = torch.relu(m.features(x))
        probs = m.classifier(fmap.mean((2, 3))).softmax(-1)[0]

    print(f'Ảnh: {ex["id"]} | thời gian CPU: {time.time() - t0:.2f}s | tham số DenseNet-121: {sum(q.numel() for q in m.parameters()) / 1e6:.2f}M')
    print('Bản đồ đặc trưng (đầu vào cho GDLM / encoder):', tuple(fmap.shape), '-> 49 vùng ảnh, mỗi vùng 1024 số')
    print('\nTop-5 đoán theo ImageNet (vô nghĩa với X-quang – đúng như dự kiến):')
    for v, i in zip(*probs.topk(5)):
        print(f'  {w.meta["categories"][i]:25s} {v.item():.1%}')

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(Image.open(img_path).convert('L'), cmap='gray')
    ax[0].set_title('Ảnh X-quang')
    ax[0].axis('off')
    ax[1].imshow(fmap[0].mean(0), cmap='jet')
    ax[1].set_title('Trung bình 1024 kênh đặc trưng (7x7)')
    ax[1].axis('off')
    plt.show()
