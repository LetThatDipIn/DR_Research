from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image as PILImage


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def detect_fastai_api() -> str:
    try:
        from fastai.vision import load_learner  # noqa: F401
        from fastai.vision.image import Image as FastAIImage  # noqa: F401
        return 'v1'
    except Exception:
        from fastai.learner import load_learner  # noqa: F401
        return 'v2'


def load_classifier(model_path: Path, fastai_api: str):
    if fastai_api == 'v1':
        from fastai.vision import load_learner

        return load_learner(path=str(model_path.parent), file=model_path.name)

    from fastai.learner import load_learner

    return load_learner(model_path)


def fastai_input_from_hwc01(img_hwc01: np.ndarray, fastai_api: str):
    if fastai_api == 'v1':
        from fastai.vision.image import Image as FastAIImage

        arr = (np.clip(img_hwc01, 0.0, 1.0) * 255).astype(np.uint8)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
        return FastAIImage(tensor)

    return PILImage.fromarray((np.clip(img_hwc01, 0.0, 1.0) * 255).astype(np.uint8))


def predict_prob_dr(learner, img_hwc01: np.ndarray, fastai_api: str) -> float:
    pred_tuple = learner.predict(fastai_input_from_hwc01(img_hwc01, fastai_api))
    probs = pred_tuple[2]
    if hasattr(probs, 'detach'):
        probs = probs.detach().cpu().numpy()
    probs = np.asarray(probs)
    return float(probs[1])


def to_tensor_nchw(img_hwc01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_hwc01).permute(2, 0, 1).unsqueeze(0).float()


def to_numpy_hwc01(img_nchw: torch.Tensor) -> np.ndarray:
    return np.clip(img_nchw.squeeze(0).detach().cpu().permute(1, 2, 0).numpy(), 0.0, 1.0)


def build_enhancer(project_root: Path, ckpt_path: Path, device: torch.device):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from net.CIDNet import CIDNet

    model = CIDNet().to(device)
    model.trans.gated = True
    model.trans.gated2 = True
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'), strict=True)
    model.eval()
    return model


def cidnet_enhance_nchw(
    original_nchw: torch.Tensor,
    enhancer,
    gamma: float = 1.0,
    alpha_s: float = 1.0,
    alpha_i: float = 1.0,
) -> torch.Tensor:
    factor = 8
    height, width = original_nchw.shape[2], original_nchw.shape[3]
    padded_h = ((height + factor) // factor) * factor
    padded_w = ((width + factor) // factor) * factor
    pad_h = padded_h - height if height % factor != 0 else 0
    pad_w = padded_w - width if width % factor != 0 else 0
    x = F.pad(original_nchw, (0, pad_w, 0, pad_h), 'reflect')

    with torch.no_grad():
        enhancer.trans.alpha_s = alpha_s
        enhancer.trans.alpha = alpha_i
        y = torch.clamp(enhancer(x ** gamma), 0.0, 1.0)

    return y[:, :, :height, :width]


def fix4_enhance(
    original: torch.Tensor,
    enhanced_raw: torch.Tensor,
    alpha_r: float = 0.60,
    alpha_g: float = 0.35,
    alpha_b: float = 0.15,
    bright_min: float = 0.25,
    bright_max: float = 0.50,
    max_brightness: float = 0.70,
) -> torch.Tensor:
    enhanced = original.clone()
    enhanced[:, 0, :, :] = alpha_r * enhanced_raw[:, 0, :, :] + (1 - alpha_r) * original[:, 0, :, :]
    enhanced[:, 1, :, :] = alpha_g * enhanced_raw[:, 1, :, :] + (1 - alpha_g) * original[:, 1, :, :]
    enhanced[:, 2, :, :] = alpha_b * enhanced_raw[:, 2, :, :] + (1 - alpha_b) * original[:, 2, :, :]

    brightness = original.mean(dim=[1, 2, 3], keepdim=True)
    blend_alpha = torch.clamp((bright_max - brightness) / (bright_max - bright_min), 0.0, 1.0)
    enhanced = blend_alpha * enhanced + (1.0 - blend_alpha) * original

    enh_mean = enhanced.mean(dim=[1, 2, 3], keepdim=True)
    ori_mean = original.mean(dim=[1, 2, 3], keepdim=True)
    target_mean = torch.clamp(ori_mean * 2.0, max=max_brightness)
    scale = torch.clamp(target_mean / (enh_mean + 1e-6), max=1.0)
    enhanced = torch.clamp(enhanced * scale, 0.0, 1.0)
    return enhanced


def stats_match_enhancement(enhanced_nchw: torch.Tensor, target_means: np.ndarray, target_stds: np.ndarray) -> torch.Tensor:
    image = to_numpy_hwc01(enhanced_nchw)
    img_means = image.mean(axis=(0, 1))
    img_stds = image.std(axis=(0, 1))
    img_stds = np.maximum(img_stds, 1e-6)

    normalized = (image - img_means.reshape(1, 1, 3)) / img_stds.reshape(1, 1, 3)
    matched = normalized * target_stds.reshape(1, 1, 3) + target_means.reshape(1, 1, 3)
    matched = np.clip(matched, 0.0, 1.0).astype(np.float32)
    return to_tensor_nchw(matched).to(enhanced_nchw.device)


def load_eval_frame(labels_csv: Path, img_root: Path, eval_csv_with_order: Path | None, eval_limit: int, seed: int) -> pd.DataFrame:
    if eval_csv_with_order is not None and eval_csv_with_order.exists():
        ref = pd.read_csv(eval_csv_with_order)
        if not {'image', 'y_true'}.issubset(ref.columns):
            raise KeyError(f'Expected columns image,y_true in {eval_csv_with_order}')
        out = ref[['image', 'y_true']].copy()
        out['image'] = out['image'].astype(str)
        out['y_true'] = out['y_true'].astype(int)
        out['path'] = out['image'].map(lambda x: img_root / f'{x}.jpeg')
        out = out[out['path'].map(lambda p: p.exists())].reset_index(drop=True)
        return out

    labels = pd.read_csv(labels_csv)[['image', 'level']].copy()
    labels['y_true'] = (labels['level'].astype(int) > 1).astype(int)
    labels['path'] = labels['image'].astype(str).map(lambda x: img_root / f'{x}.jpeg')
    labels = labels[labels['path'].map(lambda p: p.exists())].reset_index(drop=True)
    if eval_limit > 0 and len(labels) > eval_limit:
        labels = (
            labels.groupby('y_true', group_keys=False)
            .apply(lambda group: group.sample(n=max(1, int(round(eval_limit * len(group) / len(labels)))), random_state=seed))
            .reset_index(drop=True)
        )
        if len(labels) > eval_limit:
            labels = labels.sample(n=eval_limit, random_state=seed).reset_index(drop=True)
    return labels[['image', 'y_true', 'path']]


def compute_train_rgb_stats(
    labels_csv: Path,
    img_root: Path,
    max_images: int,
    seed: int,
) -> Dict[str, object]:
    labels = pd.read_csv(labels_csv)[['image']].copy()
    labels['image'] = labels['image'].astype(str)
    labels['path'] = labels['image'].map(lambda x: img_root / f'{x}.jpeg')
    labels = labels[labels['path'].map(lambda p: p.exists())].reset_index(drop=True)

    if max_images > 0 and len(labels) > max_images:
        labels = labels.sample(n=max_images, random_state=seed).reset_index(drop=True)

    total_sum = np.zeros(3, dtype=np.float64)
    total_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for index, path in enumerate(labels['path'].tolist(), start=1):
        img = np.asarray(PILImage.open(path).convert('RGB'), dtype=np.float32) / 255.0
        pixels = img.reshape(-1, 3)
        total_sum += pixels.sum(axis=0)
        total_sq_sum += (pixels ** 2).sum(axis=0)
        total_pixels += pixels.shape[0]
        if index % 1000 == 0 or index == len(labels):
            print(f'train-stats progress {index}/{len(labels)}', flush=True)

    means = total_sum / max(total_pixels, 1)
    variances = (total_sq_sum / max(total_pixels, 1)) - (means ** 2)
    variances = np.maximum(variances, 1e-12)
    stds = np.sqrt(variances)

    return {
        'num_images': int(len(labels)),
        'num_pixels': int(total_pixels),
        'means': means.tolist(),
        'stds': stds.tolist(),
    }


def metrics_from_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (probs >= threshold).astype(np.int64)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    return {
        'accuracy': float((pred == y_true).mean()),
        'sensitivity': float(tp / max(tp + fn, 1)),
        'specificity': float(tn / max(tn + fp, 1)),
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='SME: Statistics-Matched Enhancement evaluation')
    parser.add_argument('--project-root', type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument('--dataset-root', type=str, default='/mnt/Storage/dataformajor/extension/diabetic')
    parser.add_argument('--img-root', type=str, default='resized_train_cropped/resized_train_cropped')
    parser.add_argument('--labels-csv', type=str, default='trainLabels_cropped.csv')
    parser.add_argument('--baseline-pkl', type=str, default='export.pkl')
    parser.add_argument('--enhancer-ckpt', type=str, default='weights/LOLv1/wo_perc.pth')
    parser.add_argument('--eval-order-csv', type=str, default='test6_outputs/test6_per_image_probs.csv')
    parser.add_argument('--eval-limit', type=int, default=2000)
    parser.add_argument('--train-stats-max-images', type=int, default=0, help='0 means full training distribution')
    parser.add_argument('--stats-cache-json', type=str, default='results/reference_stats/sme_train_rgb_stats.json')
    parser.add_argument('--output-prefix', type=str, default='results/predictions/sme_eval')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--thr-default', type=float, default=0.5)
    parser.add_argument('--thr-fix4', type=float, default=0.3)
    parser.add_argument('--thr-sme', type=float, default=0.5)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    project_root = Path(args.project_root).resolve()
    dataset_root = Path(args.dataset_root).resolve()
    img_root = (dataset_root / args.img_root).resolve()
    labels_csv = (dataset_root / args.labels_csv).resolve()
    baseline_pkl = (dataset_root / args.baseline_pkl).resolve()
    enhancer_ckpt = (project_root / args.enhancer_ckpt).resolve()
    eval_order_csv = (dataset_root / args.eval_order_csv).resolve() if args.eval_order_csv else None
    stats_cache_json = (project_root / args.stats_cache_json).resolve()
    output_prefix = (project_root / args.output_prefix).resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    required = [img_root, labels_csv, baseline_pkl, enhancer_ckpt]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f'Missing required path: {path}')

    fastai_api = detect_fastai_api()
    print(f'fastai_api={fastai_api}', flush=True)

    if stats_cache_json.exists():
        stats_payload = json.loads(stats_cache_json.read_text())
        print(f'Loaded cached train stats: {stats_cache_json}', flush=True)
    else:
        print('Computing train RGB stats ...', flush=True)
        stats_payload = compute_train_rgb_stats(
            labels_csv=labels_csv,
            img_root=img_root,
            max_images=args.train_stats_max_images,
            seed=args.seed,
        )
        stats_cache_json.parent.mkdir(parents=True, exist_ok=True)
        stats_cache_json.write_text(json.dumps(stats_payload, indent=2))
        print(f'Saved train stats cache: {stats_cache_json}', flush=True)

    target_means = np.asarray(stats_payload['means'], dtype=np.float32)
    target_stds = np.asarray(stats_payload['stds'], dtype=np.float32)
    print(f'target_means={target_means.tolist()} target_stds={target_stds.tolist()}', flush=True)

    eval_df = load_eval_frame(
        labels_csv=labels_csv,
        img_root=img_root,
        eval_csv_with_order=eval_order_csv,
        eval_limit=args.eval_limit,
        seed=args.seed,
    )
    print(f'eval_n={len(eval_df)}', flush=True)

    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    print(f'device={device}', flush=True)
    classifier = load_classifier(baseline_pkl, fastai_api)
    enhancer = build_enhancer(project_root, enhancer_ckpt, device)

    n = len(eval_df)
    probs_original = np.zeros(n, dtype=np.float32)
    probs_raw = np.zeros(n, dtype=np.float32)
    probs_fix4 = np.zeros(n, dtype=np.float32)
    probs_sme = np.zeros(n, dtype=np.float32)

    for i, row in enumerate(eval_df.itertuples(index=False), start=1):
        image = np.asarray(PILImage.open(row.path).convert('RGB'), dtype=np.float32) / 255.0
        x = to_tensor_nchw(image).to(device)
        raw = cidnet_enhance_nchw(x, enhancer, gamma=1.0, alpha_s=1.0, alpha_i=1.0)
        fix4 = fix4_enhance(x, raw)
        sme = stats_match_enhancement(raw, target_means, target_stds)

        probs_original[i - 1] = predict_prob_dr(classifier, image, fastai_api)
        probs_raw[i - 1] = predict_prob_dr(classifier, to_numpy_hwc01(raw), fastai_api)
        probs_fix4[i - 1] = predict_prob_dr(classifier, to_numpy_hwc01(fix4), fastai_api)
        probs_sme[i - 1] = predict_prob_dr(classifier, to_numpy_hwc01(sme), fastai_api)

        if device.type == 'cuda' and (i % 32 == 0):
            torch.cuda.empty_cache()
        if i % 100 == 0 or i == n:
            print(f'inference progress {i}/{n}', flush=True)

    y_true = eval_df['y_true'].astype(int).to_numpy()
    per_image = pd.DataFrame(
        {
            'image': eval_df['image'].astype(str),
            'y_true': y_true,
            'prob_original': probs_original,
            'prob_raw_lol': probs_raw,
            'prob_fix4': probs_fix4,
            'prob_sme': probs_sme,
            'pred_original': (probs_original >= args.thr_default).astype(np.int64),
            'pred_raw_lol': (probs_raw >= args.thr_default).astype(np.int64),
            'pred_fix4': (probs_fix4 >= args.thr_fix4).astype(np.int64),
            'pred_sme': (probs_sme >= args.thr_sme).astype(np.int64),
        }
    )

    summary_rows: List[Dict[str, object]] = []
    for name, prob_key, threshold in [
        ('Baseline', 'prob_original', args.thr_default),
        ('Raw_LOL', 'prob_raw_lol', args.thr_default),
        ('Fix4', 'prob_fix4', args.thr_fix4),
        ('SME', 'prob_sme', args.thr_sme),
    ]:
        metrics = metrics_from_probs(y_true, per_image[prob_key].to_numpy(), threshold)
        summary_rows.append({'experiment': name, 'threshold': threshold, **metrics})

    summary_df = pd.DataFrame(summary_rows).sort_values('accuracy', ascending=False).reset_index(drop=True)

    thr_grid = np.arange(0.10, 0.91, 0.01)
    sweep_rows = []
    for threshold in thr_grid:
        metrics = metrics_from_probs(y_true, probs_sme, float(threshold))
        sweep_rows.append({'experiment': 'SME_threshold_sweep', 'threshold': float(threshold), **metrics})
    sweep_df = pd.DataFrame(sweep_rows).sort_values('accuracy', ascending=False).reset_index(drop=True)

    out_per_image = output_prefix.with_suffix('.per_image.csv')
    out_summary = output_prefix.with_suffix('.summary.csv')
    out_sweep = output_prefix.with_suffix('.sme_threshold_sweep.csv')
    out_meta = output_prefix.with_suffix('.meta.json')

    per_image.to_csv(out_per_image, index=False)
    summary_df.to_csv(out_summary, index=False)
    sweep_df.to_csv(out_sweep, index=False)
    out_meta.write_text(
        json.dumps(
            {
                'elapsed_sec': time.time() - t0,
                'fastai_api': fastai_api,
                'device': str(device),
                'eval_n': int(n),
                'stats_cache_json': str(stats_cache_json),
                'target_means': target_means.tolist(),
                'target_stds': target_stds.tolist(),
                'args': vars(args),
            },
            indent=2,
        )
    )

    print('\nSME evaluation complete.', flush=True)
    print(f'  per-image: {out_per_image}', flush=True)
    print(f'  summary : {out_summary}', flush=True)
    print(f'  sweep   : {out_sweep}', flush=True)
    print(f'  meta    : {out_meta}', flush=True)


if __name__ == '__main__':
    main()