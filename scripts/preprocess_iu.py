"""EDA-driven image, text, and label preprocessing pipeline for IU X-Ray (RRG-Mamba).

Outputs a drop-in directory `<out_dir>/iu_xray/` containing:
  - images/                  : preprocessed chest X-ray images (Pad-to-square + CLAHE + Resize)
  - annotation.json          : cleaned annotations (strictly preserves val/test integrity)
  - labels.json              : copied CheXpert 14-class labels
  - class_weights.json       : train-only pos_weight for BCEWithLogitsLoss (--addcls)
  - preprocessing_report.json: before/after summary for Lab 03 report

Usage (CLI):
  python -m scripts.preprocess_iu \
      --src_dir data/iu_xray \
      --out_dir data_preproc/iu_xray \
      --pad_square --clahe --remove_xxxx --max_dup_normal 5
"""

import argparse
import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

CHEXPERT_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion', 'Lung Opacity',
    'No Finding', 'Pleural Effusion', 'Pleural Other', 'Pneumonia',
    'Pneumothorax', 'Support Devices',
]
NO_FINDING_IDX = 8


# ---------------------------------------------------------------------------
# 1. Image preprocessing: Pad-to-square + CLAHE + Resize
# ---------------------------------------------------------------------------

def pad_to_square(im: Image.Image, fill: int = 0) -> Image.Image:
    """Pad an image symmetrically to a square to preserve cardiothoracic aspect ratio."""
    w, h = im.size
    if w == h:
        return im
    side = max(w, h)
    pad_left = (side - w) // 2
    pad_top = (side - h) // 2
    pad_right = side - w - pad_left
    pad_bottom = side - h - pad_top
    return ImageOps.expand(im, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill)


def apply_clahe(im: Image.Image, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> Image.Image:
    """Apply CLAHE on grayscale channel to enhance subtle lung/pleural lesions, then convert to RGB."""
    gray = np.asarray(im.convert('L'), dtype=np.uint8)
    if _HAS_CV2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(gray)
        return Image.fromarray(enhanced, mode='L').convert('RGB')
    # Fallback when opencv-python is not installed locally
    return ImageOps.autocontrast(im.convert('L'), cutoff=1).convert('RGB')


def preprocess_single_image(
    src_path: str,
    dst_path: str,
    pad_square: bool = True,
    clahe: bool = True,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    target_size: int | None = 256,
) -> tuple[float, float]:
    """Preprocess one X-ray image and save to dst_path. Returns (mean, std) in [0, 1]."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with Image.open(src_path) as im:
        out = im.convert('L')
        if pad_square:
            out = pad_to_square(out, fill=0)
        if clahe:
            out = apply_clahe(out, clip_limit=clip_limit, tile_grid_size=(tile_size, tile_size))
        else:
            out = out.convert('RGB')
        if target_size is not None:
            out = out.resize((target_size, target_size), Image.BICUBIC)
        out.save(dst_path)
        arr = np.asarray(out, dtype=np.float32) / 255.0
        return float(arr.mean()), float(arr.std())


# ---------------------------------------------------------------------------
# 2. Text preprocessing: remove XXXX de-identification artifacts & normalize
# ---------------------------------------------------------------------------

def clean_report_text(report: str, remove_xxxx: bool = True) -> str:
    """Clean IU X-Ray report text while preserving clinical sentence structure."""
    text = report.strip()
    if remove_xxxx:
        # Remove de-identification placeholders like XXXX, XXXX-XXXX, XXXXX
        text = re.sub(r'\b[xX]{2,}(?:-[xX]{2,})*\b', ' ', text)
    # Normalize repeated punctuation and extra whitespace
    text = re.sub(r'\s+([.,;:])', r'\1', text)
    text = re.sub(r'\.{2,}', '.', text)
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r'\s{2,}', ' ', text).strip()
    # Guard against empty report after aggressive cleaning
    return text if text else report.strip()


# ---------------------------------------------------------------------------
# 3. Class-imbalance handling: deduplicate excess normal train reports & pos_weight
# ---------------------------------------------------------------------------

def deduplicate_normal_train(
    train_items: list[dict],
    labels_map: dict[str, list[int]],
    max_dup_normal: int = 0,
) -> tuple[list[dict], int]:
    """Optionally cap exact duplicate 'No Finding' reports in the train split only.

    Args:
        train_items: List of annotation dicts in the train split.
        labels_map: Mapping from patient-study key to 14-class binary vector.
        max_dup_normal: Max occurrences of an identical normal report to keep (0 = disabled).

    Returns:
        (filtered_items, num_removed)
    """
    if max_dup_normal <= 0:
        return list(train_items), 0

    kept = []
    normal_counts: Counter[str] = Counter()
    removed = 0
    for item in train_items:
        key = '-'.join(item['id'].split('-')[:2])
        vec = labels_map.get(key)
        is_normal_only = vec is not None and vec[NO_FINDING_IDX] == 1 and sum(vec) == 1
        norm_key = item['report'].strip().lower()
        if is_normal_only:
            if normal_counts[norm_key] >= max_dup_normal:
                removed += 1
                continue
            normal_counts[norm_key] += 1
        kept.append(item)
    return kept, removed


def compute_class_weights(
    train_items: list[dict],
    labels_map: dict[str, list[int]],
    max_pos_weight: float = 20.0,
) -> dict:
    """Compute train-only pos_weight = N_neg / N_pos for 14 CheXpert classes."""
    mat = np.array(
        [labels_map['-'.join(it['id'].split('-')[:2])] for it in train_items],
        dtype=np.float64,
    )
    n_total = len(mat)
    pos_counts = mat.sum(axis=0)
    neg_counts = n_total - pos_counts
    raw_weights = np.where(pos_counts > 0, neg_counts / np.maximum(pos_counts, 1.0), 1.0)
    clipped_weights = np.clip(raw_weights, 1.0, max_pos_weight)

    return {
        'labels': CHEXPERT_LABELS,
        'train_samples': int(n_total),
        'pos_counts': [int(x) for x in pos_counts],
        'pos_weight_raw': [round(float(x), 4) for x in raw_weights],
        'pos_weight_clipped': [round(float(x), 4) for x in clipped_weights],
        'max_pos_weight': max_pos_weight,
    }


# ---------------------------------------------------------------------------
# 4. End-to-end dataset preprocessing entry point
# ---------------------------------------------------------------------------

def preprocess_iu_dataset(
    src_dir: str,
    out_dir: str,
    pad_square: bool = True,
    clahe: bool = True,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    target_size: int | None = 256,
    remove_xxxx: bool = True,
    clean_all_splits: bool = False,
    max_dup_normal: int = 0,
    max_pos_weight: float = 20.0,
    num_workers: int = 4,
    limit: int | None = None,
) -> dict:
    """Run full IU X-Ray preprocessing and write a drop-in RRG-Mamba dataset folder."""
    ann_src = os.path.join(src_dir, 'annotation.json')
    lab_src = os.path.join(src_dir, 'labels.json')
    img_src = os.path.join(src_dir, 'images')
    assert os.path.exists(ann_src), f'Missing {ann_src}'
    assert os.path.exists(lab_src), f'Missing {lab_src}'
    assert os.path.isdir(img_src), f'Missing {img_src}'

    os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
    ann = json.load(open(ann_src, encoding='utf-8'))
    labels_map = json.load(open(lab_src, encoding='utf-8'))

    out_ann = {}
    xxxx_before, xxxx_after = {}, {}
    removed_dups = 0

    for split in ['train', 'val', 'test']:
        items = ann[split][:limit] if limit else list(ann[split])
        xxxx_before[split] = sum(bool(re.search(r'\b[xX]{2,}\b', it['report'])) for it in items)

        if split == 'train' and max_dup_normal > 0:
            items, removed_dups = deduplicate_normal_train(items, labels_map, max_dup_normal)

        apply_text_clean = remove_xxxx and (split == 'train' or clean_all_splits)
        cleaned_items = []
        for it in items:
            new_it = dict(it)
            if apply_text_clean:
                new_it['raw_report'] = it['report']
                new_it['report'] = clean_report_text(it['report'], remove_xxxx=True)
            cleaned_items.append(new_it)

        xxxx_after[split] = sum(bool(re.search(r'\b[xX]{2,}\b', it['report'])) for it in cleaned_items)
        out_ann[split] = cleaned_items

    # Deduplicate image paths across selected items and process in parallel
    img_tasks = []
    seen_paths = set()
    train_paths = set()
    for split, items in out_ann.items():
        for it in items:
            for rel_p in it['image_path']:
                if split == 'train':
                    train_paths.add(rel_p)
                if rel_p not in seen_paths:
                    seen_paths.add(rel_p)
                    img_tasks.append((
                        rel_p,
                        os.path.join(img_src, rel_p),
                        os.path.join(out_dir, 'images', rel_p),
                    ))

    train_means, train_stds = [], []

    def _run_one(task):
        rel_p, sp, dp = task
        m, s = preprocess_single_image(
            sp, dp,
            pad_square=pad_square,
            clahe=clahe,
            clip_limit=clip_limit,
            tile_size=tile_size,
            target_size=target_size,
        )
        return rel_p, m, s

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for rel_p, m, s in pool.map(_run_one, img_tasks):
            if rel_p in train_paths:
                train_means.append(m)
                train_stds.append(s)

    # Save annotation.json, labels.json, class_weights.json, preprocessing_report.json
    with open(os.path.join(out_dir, 'annotation.json'), 'w', encoding='utf-8') as f:
        json.dump(out_ann, f, ensure_ascii=False, indent=2)
    shutil.copy(lab_src, os.path.join(out_dir, 'labels.json'))

    class_weights = compute_class_weights(out_ann['train'], labels_map, max_pos_weight=max_pos_weight)
    with open(os.path.join(out_dir, 'class_weights.json'), 'w', encoding='utf-8') as f:
        json.dump(class_weights, f, ensure_ascii=False, indent=2)

    report = {
        'config': {
            'pad_square': pad_square,
            'clahe': clahe,
            'clahe_backend': 'cv2' if _HAS_CV2 else 'PIL.autocontrast',
            'clip_limit': clip_limit,
            'tile_size': tile_size,
            'target_size': target_size,
            'remove_xxxx': remove_xxxx,
            'clean_all_splits': clean_all_splits,
            'max_dup_normal': max_dup_normal,
            'limit': limit,
        },
        'splits_after': {k: len(v) for k, v in out_ann.items()},
        'removed_duplicate_normal_train': removed_dups,
        'images_processed': len(img_tasks),
        'xxxx_reports_before': xxxx_before,
        'xxxx_reports_after': xxxx_after,
        'train_image_intensity': {
            'mean': round(float(np.mean(train_means)), 4) if train_means else None,
            'std': round(float(np.mean(train_stds)), 4) if train_stds else None,
        },
    }
    with open(os.path.join(out_dir, 'preprocessing_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print('✅ Tiền xử lý hoàn tất ->', out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _parse_cli():
    p = argparse.ArgumentParser(description='EDA-driven preprocessing for IU X-Ray (RRG-Mamba)')
    p.add_argument('--src_dir', type=str, default='data/iu_xray', help='Input IU X-Ray folder')
    p.add_argument('--out_dir', type=str, default='data_preproc/iu_xray', help='Output preprocessed folder')
    p.add_argument('--pad_square', action='store_true', default=True, help='Pad images to square before resize')
    p.add_argument('--no_pad_square', action='store_false', dest='pad_square')
    p.add_argument('--clahe', action='store_true', default=True, help='Apply CLAHE contrast enhancement')
    p.add_argument('--no_clahe', action='store_false', dest='clahe')
    p.add_argument('--clip_limit', type=float, default=2.0, help='CLAHE clipLimit')
    p.add_argument('--tile_size', type=int, default=8, help='CLAHE tileGridSize')
    p.add_argument('--target_size', type=int, default=256, help='Output image size (px)')
    p.add_argument('--remove_xxxx', action='store_true', default=True, help='Remove XXXX placeholders in train')
    p.add_argument('--keep_xxxx', action='store_false', dest='remove_xxxx')
    p.add_argument('--clean_all_splits', action='store_true', default=False, help='Also clean XXXX in val/test')
    p.add_argument('--max_dup_normal', type=int, default=0, help='Cap identical No-Finding train reports (0=off)')
    p.add_argument('--max_pos_weight', type=float, default=20.0, help='Max clip value for CheXpert pos_weight')
    p.add_argument('--num_workers', type=int, default=4, help='Parallel threads for image processing')
    p.add_argument('--limit', type=int, default=None, help='Process only first N samples per split (for testing)')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_cli()
    preprocess_iu_dataset(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        pad_square=args.pad_square,
        clahe=args.clahe,
        clip_limit=args.clip_limit,
        tile_size=args.tile_size,
        target_size=args.target_size,
        remove_xxxx=args.remove_xxxx,
        clean_all_splits=args.clean_all_splits,
        max_dup_normal=args.max_dup_normal,
        max_pos_weight=args.max_pos_weight,
        num_workers=args.num_workers,
        limit=args.limit,
    )
