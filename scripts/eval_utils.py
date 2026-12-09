"""Full test-set evaluation, learning-curve plotting, experiment comparison, and error analysis."""

import csv
import json
import os
import re
import sys
import time
from collections import Counter

import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm

from scripts import RUNS_DIR, ensure_drive, enter_repo, find_procs


def parse_train_log(log_path: str) -> dict[int, dict[str, float]]:
    """Parse per-epoch metrics from a RRG-Mamba train.log file."""
    if not os.path.exists(log_path):
        return {}
    txt = open(log_path, encoding='utf-8', errors='ignore').read().replace('\r', '\n')
    rows: dict[int, dict[str, float]] = {}
    ep = None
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
    return dict(sorted(rows.items()))


def _token_f1(gt: str, pred: str) -> float:
    """Compute simple unigram token F1 between ground truth and prediction for ranking error cases."""
    gt_toks = gt.lower().split()
    pred_toks = pred.lower().split()
    if not gt_toks or not pred_toks:
        return 0.0
    common = sum((Counter(gt_toks) & Counter(pred_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(gt_toks)
    return 2 * prec * rec / (prec + rec)


def evaluate_test(
    run_name: str = 'iu_full_gdlm',
    batch_size: int = 16,
    checkpoint: str = 'model_best.pth',
    save_outputs: bool = True,
):
    """Evaluate a trained checkpoint on the entire IU X-Ray test split and save metrics & predictions."""
    ensure_drive()
    run_dir = f'{RUNS_DIR}/{run_name}'
    ckpt_path = f'{run_dir}/checkpoints/{run_name}/{checkpoint}'
    cmd_path = f'{run_dir}/command.txt'

    if find_procs('main.py', '--exp_name'):
        print('⏸️ Đang có train chạy nền -> bỏ qua đánh giá, chạy lại khi train xong')
        return None, None
    if not os.path.exists(ckpt_path):
        print(f'⏸️ Không tìm thấy checkpoint: {ckpt_path}')
        return None, None
    if not os.path.exists(cmd_path):
        print(f'⏸️ Thiếu file {cmd_path} -> không thể khôi phục cấu hình của bản {run_name}')
        return None, None

    if not torch.cuda.is_available():
        print('⏸️ Không có GPU -> đánh giá toàn tập test sẽ rất chậm. Hãy bật GPU (T4/L4).')
        return None, None

    torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    if free_gb < 3:
        print(f'⏸️ GPU chỉ còn {free_gb:.1f} GB trống -> giải phóng VRAM trước khi chạy đánh giá')
        return None, None

    enter_repo()
    from models.model import R2GenModel
    from modules.dataloaders import R2DataLoader
    from modules.metrics import compute_scores
    from modules.tokenizers import Tokenizer
    from modules.utils import parse_args

    cmd = open(cmd_path, encoding='utf-8').read().split()
    sys.argv = ['main.py'] + list(cmd[2:])
    args, config = parse_args()
    args.batch_size = batch_size
    tok = Tokenizer(args)

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = R2GenModel(args, tok, None, config)
    model.load_state_dict(ck['state_dict'])
    model = model.cuda().eval()

    test_dl = R2DataLoader(args, tok, split='test', shuffle=False)
    ds = test_dl.dataset
    id_to_paths = {ex['id']: ex.get('image_path', []) for ex in ds.examples}

    gts, res = {}, {}
    predictions = []
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm(test_dl, desc=f'Eval test ({run_name})'):
            image_ids, images, reports_ids = batch[0], batch[1].cuda(), batch[2]
            output = model(images, mode='sample')[0]
            reports = tok.decode_batch(output.cpu().numpy())
            ground_truths = tok.decode_batch(reports_ids[:, 1:].numpy())

            for img_id, gt, pred in zip(image_ids, ground_truths, reports):
                idx = len(predictions)
                gts[idx] = [gt]
                res[idx] = [pred]
                predictions.append({
                    'index': idx,
                    'id': img_id,
                    'image_path': id_to_paths.get(img_id, []),
                    'ground_truth': gt,
                    'prediction': pred,
                    'token_f1': round(_token_f1(gt, pred), 4),
                    'gt_len': len(gt.split()),
                    'pred_len': len(pred.split()),
                })

    elapsed = time.time() - t0
    scores = compute_scores(gts, res)

    # Optionally compute CIDEr if pycocoevalcap.cider is available and not already in scores
    if 'CIDEr' not in scores:
        try:
            from pycocoevalcap.cider.cider import Cider
            cider_score, _ = Cider().compute_score(gts, res)
            scores['CIDEr'] = float(cider_score)
        except Exception:
            pass

    metrics_payload = {
        'run_name': run_name,
        'checkpoint': checkpoint,
        'epoch': ck.get('epoch'),
        'best_epoch': ck.get('best_epoch'),
        'num_samples': len(predictions),
        'eval_seconds': round(elapsed, 2),
        'metrics': {k: round(float(v), 6) for k, v in scores.items()},
    }

    print(f'\n📊 Kết quả đánh giá toàn tập test: {run_name} ({len(predictions)} mẫu, {elapsed:.1f}s)')
    print(f'   Checkpoint: {checkpoint} | epoch={ck.get("epoch")} | best_epoch={ck.get("best_epoch")}')
    print('-' * 56)
    for k, v in scores.items():
        print(f'   {k:12s}: {float(v):.4f}')
    print('-' * 56)

    if save_outputs:
        eval_dir = f'{run_dir}/eval'
        os.makedirs(eval_dir, exist_ok=True)
        metrics_path = f'{eval_dir}/test_metrics.json'
        preds_path = f'{eval_dir}/test_predictions.json'
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
        with open(preds_path, 'w', encoding='utf-8') as f:
            json.dump(predictions, f, ensure_ascii=False, indent=2)
        print(f'✅ Đã lưu:\n   - {metrics_path}\n   - {preds_path}')

    del model
    torch.cuda.empty_cache()
    return metrics_payload, predictions


def plot_training_curves(
    exps=('iu_full_gdlm', 'iu_wo_gdlm'),
    save_path: str | None = None,
) -> None:
    """Plot training CE loss and validation/test metrics from train.log files."""
    ensure_drive()
    logs = {}
    for exp in exps:
        rows = parse_train_log(f'{RUNS_DIR}/{exp}/train.log')
        if rows:
            logs[exp] = rows

    if not logs:
        print('⏸️ Chưa có dữ liệu epoch trong train.log để vẽ biểu đồ.')
        return

    panels = [
        ('ce_loss', 'Train CE Loss', 'Loss'),
        ('val_BLEU_4', 'Validation BLEU-4', 'BLEU-4'),
        ('val_METEOR', 'Validation METEOR', 'METEOR'),
        ('val_ROUGE_L', 'Validation ROUGE-L', 'ROUGE-L'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (metric, title, ylabel) in zip(axes.flat, panels):
        for exp, rows in logs.items():
            xs = [e for e, r in rows.items() if metric in r]
            ys = [rows[e][metric] for e in xs]
            if xs:
                ax.plot(xs, ys, marker='o', markersize=3, linewidth=1.6, label=exp)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle('RRG-Mamba (IU X-Ray) — Training & Validation Curves', fontsize=13)
    plt.tight_layout()

    if save_path is None:
        save_path = f'{RUNS_DIR}/training_curves.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f'✅ Đã lưu biểu đồ: {save_path}')
    plt.show()


def compare_experiments(
    exps=('iu_full_gdlm', 'iu_wo_gdlm'),
    save_csv: bool = True,
) -> list[dict]:
    """Print and optionally export a comparison table across experiments (test_metrics.json or train.log)."""
    ensure_drive()
    metric_keys = ['BLEU_1', 'BLEU_2', 'BLEU_3', 'BLEU_4', 'METEOR', 'ROUGE_L', 'CIDEr']
    table = []

    for exp in exps:
        eval_file = f'{RUNS_DIR}/{exp}/eval/test_metrics.json'
        if os.path.exists(eval_file):
            data = json.load(open(eval_file, encoding='utf-8'))
            row = {'exp': exp, 'source': 'eval_test', 'epoch': data.get('best_epoch') or data.get('epoch')}
            for k in metric_keys:
                row[k] = data.get('metrics', {}).get(k)
            table.append(row)
            continue

        # Fallback: select epoch with best val_BLEU_4 from train.log and report its test_* metrics
        rows = parse_train_log(f'{RUNS_DIR}/{exp}/train.log')
        if not rows:
            print(f'⏭️ {exp}: chưa có test_metrics.json hoặc train.log')
            continue
        best_ep = max(rows.keys(), key=lambda e: rows[e].get('val_BLEU_4', -1.0))
        r = rows[best_ep]
        row = {'exp': exp, 'source': f'train.log@ep{best_ep}', 'epoch': best_ep}
        for k in metric_keys:
            row[k] = r.get(f'test_{k}')
        table.append(row)

    if not table:
        print('⏸️ Chưa có kết quả nào để so sánh.')
        return []

    header = f"{'Experiment':18s} | {'Source':15s} | " + ' | '.join(f'{k:7s}' for k in metric_keys)
    print(header)
    print('-' * len(header))
    for row in table:
        vals = ' | '.join(f'{row[k]:7.4f}' if row[k] is not None else f'{"-":>7s}' for k in metric_keys)
        print(f"{row['exp']:18s} | {str(row['source']):15s} | {vals}")

    if len(table) >= 2:
        a, b = table[0], table[1]
        diffs = ' | '.join(
            f'{(a[k] - b[k]):+7.4f}' if (a[k] is not None and b[k] is not None) else f'{"-":>7s}'
            for k in metric_keys
        )
        print('-' * len(header))
        print(f"{'Delta (1 - 2)':18s} | {'':15s} | {diffs}")

    if save_csv:
        csv_path = f'{RUNS_DIR}/comparison_summary.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['exp', 'source', 'epoch'] + metric_keys)
            writer.writeheader()
            writer.writerows(table)
        print(f'\n✅ Đã xuất bảng so sánh: {csv_path}')

    return table


def export_error_cases(
    run_name: str = 'iu_full_gdlm',
    n_best: int = 5,
    n_worst: int = 5,
) -> str | None:
    """Export best and worst test predictions to Markdown for qualitative error analysis."""
    ensure_drive()
    preds_path = f'{RUNS_DIR}/{run_name}/eval/test_predictions.json'
    if not os.path.exists(preds_path):
        print(f'⏸️ Chưa có {preds_path} -> chạy evaluate_test("{run_name}") trước.')
        return None

    preds = json.load(open(preds_path, encoding='utf-8'))
    ranked = sorted(preds, key=lambda x: x.get('token_f1', 0.0))
    worst = ranked[:n_worst]
    best = list(reversed(ranked[-n_best:]))

    lines = [f'# Error Analysis – {run_name}\n']
    lines.append(f'Tổng số mẫu test: **{len(preds)}**\n')

    lines.append(f'## Top {len(best)} mẫu dự đoán tốt nhất (theo token F1)\n')
    for ex in best:
        lines.append(f"### Test #{ex['index']} — `{ex['id']}` (F1={ex['token_f1']:.4f})")
        lines.append(f"- **Ground Truth:** {ex['ground_truth']}")
        lines.append(f"- **Prediction:** {ex['prediction']}\n")

    lines.append(f'## Top {len(worst)} mẫu dự đoán kém nhất (theo token F1)\n')
    for ex in worst:
        lines.append(f"### Test #{ex['index']} — `{ex['id']}` (F1={ex['token_f1']:.4f})")
        lines.append(f"- **Ground Truth:** {ex['ground_truth']}")
        lines.append(f"- **Prediction:** {ex['prediction']}\n")

    out_path = f'{RUNS_DIR}/{run_name}/eval/error_analysis.md'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'✅ Đã xuất phân tích lỗi ({len(best)} tốt nhất + {len(worst)} kém nhất): {out_path}')
    return out_path
