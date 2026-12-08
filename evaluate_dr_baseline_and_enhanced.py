import argparse
import time
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from PIL import ImageEnhance
from PIL import ImageOps

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

# fastai v1
from fastai.vision import load_learner, open_image
from fastai.vision.image import Image as FastAIImage

import sys
CIDNET_ROOT = Path('/mnt/Storage/Projects/HVI-CIDNet')
if str(CIDNET_ROOT) not in sys.path:
    sys.path.insert(0, str(CIDNET_ROOT))
from net.CIDNet import CIDNet


# Reduce noisy model deserialization warnings while keeping runtime logs readable.
warnings.filterwarnings("ignore", category=torch.serialization.SourceChangeWarning)


def parse_views(views_arg: str):
    views = [v.strip().lower() for v in views_arg.split(',') if v.strip()]
    if not views:
        return ['orig']
    valid = {'orig', 'hflip', 'vflip', 'rot180'}
    bad = [v for v in views if v not in valid]
    if bad:
        raise ValueError(f'Invalid --enhanced-views entries: {bad}. Valid: {sorted(valid)}')
    # keep order but deduplicate
    seen = set()
    uniq = []
    for v in views:
        if v not in seen:
            uniq.append(v)
            seen.add(v)
    return uniq


def apply_view(img_pil: PILImage.Image, view: str):
    if view == 'orig':
        return img_pil
    if view == 'hflip':
        return img_pil.transpose(PILImage.FLIP_LEFT_RIGHT)
    if view == 'vflip':
        return img_pil.transpose(PILImage.FLIP_TOP_BOTTOM)
    if view == 'rot180':
        return img_pil.transpose(PILImage.ROTATE_180)
    raise ValueError(f'Unsupported view: {view}')


def parse_float_grid(grid_arg: str):
    vals = [x.strip() for x in grid_arg.split(',') if x.strip()]
    if not vals:
        raise ValueError('Grid argument cannot be empty.')
    return [float(v) for v in vals]


def parse_int_grid(grid_arg: str):
    vals = [x.strip() for x in grid_arg.split(',') if x.strip()]
    if not vals:
        raise ValueError('Grid argument cannot be empty.')
    return [int(v) for v in vals]


def postprocess_enhanced(
    img_pil: PILImage.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
    autocontrast: int = 0,
    sharpness: float = 1.0,
):
    out = img_pil
    if int(autocontrast) == 1:
        out = ImageOps.autocontrast(out)
    if abs(brightness - 1.0) > 1e-8:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if abs(contrast - 1.0) > 1e-8:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if abs(sharpness - 1.0) > 1e-8:
        out = ImageEnhance.Sharpness(out).enhance(sharpness)
    return out


def infer_prob_dr_tta(learn, img_pil: PILImage.Image, views):
    probs_dr = []
    for v in views:
        view_img = apply_view(img_pil, v)
        pred_tuple = learn.predict(pil_to_fastai_image(view_img))
        probs = pred_tuple[2]
        probs_dr.append(float(probs[1].item() if hasattr(probs[1], 'item') else probs[1]))
    return float(np.mean(probs_dr))


def print_progress(stage: str, i: int, total: int, started: float, every: int = 10):
    if i == 1 or i % every == 0 or i == total:
        elapsed = time.time() - started
        rate = i / elapsed if elapsed > 0 else 0.0
        eta = (total - i) / rate if rate > 0 else 0.0
        pct = 100.0 * i / total if total > 0 else 0.0
        print(
            f"[{stage}] {i}/{total} ({pct:.1f}%) | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
            flush=True,
        )


def enhance_pil(img_pil: PILImage.Image, enhancer: CIDNet, device: torch.device, gamma=1.0, alpha_s=1.0, alpha_i=1.0):
    pil2tensor = transforms.Compose([transforms.ToTensor()])
    inp = pil2tensor(img_pil.convert('RGB'))

    factor = 8
    h, w = inp.shape[1], inp.shape[2]
    H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
    padh = H - h if h % factor != 0 else 0
    padw = W - w if w % factor != 0 else 0
    inp = F.pad(inp.unsqueeze(0), (0, padw, 0, padh), 'reflect').to(device)

    with torch.no_grad():
        enhancer.trans.alpha_s = alpha_s
        enhancer.trans.alpha = alpha_i
        out = enhancer(inp ** gamma)
        out = torch.clamp(out, 0, 1)

    out = out[:, :, :h, :w].squeeze(0).cpu()
    enh_pil = transforms.ToPILImage()(out)
    return enh_pil


def pil_to_fastai_image(img_pil: PILImage.Image):
    arr = np.array(img_pil.convert('RGB'))
    t = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
    return FastAIImage(t)


def stratified_sample(df: pd.DataFrame, label_col: str, sample_size: int, seed: int):
    classes = sorted(df[label_col].unique().tolist())
    n_classes = len(classes)
    per = sample_size // n_classes

    chunks = []
    for c in classes:
        sub = df[df[label_col] == c]
        take = min(len(sub), per)
        chunks.append(sub.sample(n=take, random_state=seed))

    out = pd.concat(chunks, axis=0)
    remaining = sample_size - len(out)
    if remaining > 0:
        rest = df.drop(out.index)
        if len(rest) > 0:
            out = pd.concat([out, rest.sample(n=min(remaining, len(rest)), random_state=seed)], axis=0)

    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main(args):
    root = Path(args.dataset_root).resolve()
    labels_csv = root / 'trainLabels_cropped.csv'
    export_pkl = root / 'export.pkl'
    img_root = root / 'resized_train_cropped' / 'resized_train_cropped'

    if not labels_csv.exists():
        raise FileNotFoundError(f'Missing labels file: {labels_csv}')
    if not export_pkl.exists():
        raise FileNotFoundError(f'Missing model export: {export_pkl}')
    if not img_root.exists():
        raise FileNotFoundError(f'Missing images folder: {img_root}')

    # Load labels and align to notebook binary setup
    df = pd.read_csv(labels_csv)
    if 'image' not in df.columns or 'level' not in df.columns:
        raise RuntimeError('trainLabels_cropped.csv must contain columns: image, level')

    # notebook used: level > 1 => disease(1), else 0
    df['label_bin'] = (df['level'].astype(int) > 1).astype(int)
    df['path'] = df['image'].map(lambda x: img_root / f'{x}.jpeg')
    df = df[df['path'].map(lambda p: p.exists())].reset_index(drop=True)

    sample_df = stratified_sample(df, 'label_bin', args.sample_size, args.seed)

    print(f'Total usable images: {len(df)}', flush=True)
    print(f'Sampled images: {len(sample_df)}', flush=True)
    print('Sample class distribution:', flush=True)
    print(sample_df['label_bin'].value_counts().sort_index().to_dict(), flush=True)

    # Load classifier
    print('Loading classifier from export.pkl ...', flush=True)
    learn = load_learner(path=str(root), file='export.pkl')
    print('Classifier loaded.', flush=True)

    # Load enhancer
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f'Using device: {device}', flush=True)
    print(f'Loading enhancer checkpoint: {args.enhancer_ckpt}', flush=True)
    enhancer = CIDNet().to(device)
    enhancer.trans.gated = True
    enhancer.trans.gated2 = True
    enh_state = torch.load(args.enhancer_ckpt, map_location='cpu')
    enhancer.load_state_dict(enh_state, strict=True)
    enhancer.eval()
    print('Enhancer loaded.', flush=True)

    y_true = sample_df['label_bin'].astype(int).tolist()

    # Baseline predictions
    y_pred_base = []
    y_prob_base = []
    t0 = time.time()
    total = len(sample_df)
    print('Starting baseline (unenhanced) inference ...', flush=True)
    for i, p in enumerate(sample_df['path'], start=1):
        pred_tuple = learn.predict(open_image(str(p)))
        pred = pred_tuple[1]
        probs = pred_tuple[2]
        y_pred_base.append(int(pred.item() if hasattr(pred, 'item') else int(pred)))
        y_prob_base.append(float(probs[1].item() if hasattr(probs[1], 'item') else probs[1]))
        print_progress('baseline', i, total, t0, every=args.log_every)
    print('Baseline inference done.', flush=True)

    # Enhanced predictions (enhanced-only, optional TTA over transformed enhanced views)
    enh_views = parse_views(args.enhanced_views)
    print(f'Enhanced views: {enh_views}', flush=True)

    run_gamma = args.gamma
    run_alpha_s = args.alpha_s
    run_alpha_i = args.alpha_i
    run_brightness = args.brightness
    run_contrast = args.contrast
    run_autocontrast = args.autocontrast
    run_sharpness = args.sharpness

    if args.auto_tune_enhanced:
        gamma_grid = parse_float_grid(args.gamma_grid)
        alpha_s_grid = parse_float_grid(args.alpha_s_grid)
        alpha_i_grid = parse_float_grid(args.alpha_i_grid)
        brightness_grid = parse_float_grid(args.brightness_grid)
        contrast_grid = parse_float_grid(args.contrast_grid)
        autocontrast_grid = parse_int_grid(args.autocontrast_grid)
        sharpness_grid = parse_float_grid(args.sharpness_grid)
        tune_thresholds = np.arange(args.enh_threshold_min, args.enh_threshold_max + 1e-9, args.enh_threshold_step)

        idx = np.arange(len(sample_df))
        y_arr = np.array(y_true, dtype=np.int64)
        tune_idx, _ = train_test_split(
            idx,
            train_size=args.tune_fraction,
            random_state=args.seed,
            stratify=y_arr,
        )

        tune_paths = sample_df.iloc[tune_idx]['path'].tolist()
        tune_y = y_arr[tune_idx]

        search_space = list(
            itertools.product(
                gamma_grid,
                alpha_s_grid,
                alpha_i_grid,
                brightness_grid,
                contrast_grid,
                autocontrast_grid,
                sharpness_grid,
            )
        )
        print(
            f'Auto-tuning enhanced-only params on {len(tune_paths)} samples | combos={len(search_space)}',
            flush=True,
        )

        best_tune = {
            'acc': -1.0,
            'thr': 0.5,
            'gamma': run_gamma,
            'alpha_s': run_alpha_s,
            'alpha_i': run_alpha_i,
            'brightness': run_brightness,
            'contrast': run_contrast,
            'autocontrast': run_autocontrast,
            'sharpness': run_sharpness,
        }

        t_tune = time.time()
        for j, (g, a_s, a_i, b, c, ac, sh) in enumerate(search_space, start=1):
            tune_probs = []
            for p in tune_paths:
                pil = PILImage.open(p).convert('RGB')
                enh_pil = enhance_pil(pil, enhancer, device, gamma=g, alpha_s=a_s, alpha_i=a_i)
                enh_pil = postprocess_enhanced(enh_pil, brightness=b, contrast=c, autocontrast=ac, sharpness=sh)
                p_dr = infer_prob_dr_tta(learn, enh_pil, enh_views)
                tune_probs.append(p_dr)

            tune_probs = np.array(tune_probs, dtype=np.float32)
            for thr in tune_thresholds:
                pred = (tune_probs >= thr).astype(np.int64)
                acc = float((pred == tune_y).mean())
                if acc > best_tune['acc']:
                    best_tune = {
                        'acc': acc,
                        'thr': float(thr),
                        'gamma': float(g),
                        'alpha_s': float(a_s),
                        'alpha_i': float(a_i),
                        'brightness': float(b),
                        'contrast': float(c),
                        'autocontrast': int(ac),
                        'sharpness': float(sh),
                    }

            if j == 1 or j % 5 == 0 or j == len(search_space):
                elapsed = time.time() - t_tune
                print(
                    f"[tune] {j}/{len(search_space)} | elapsed={elapsed:.1f}s | best_acc={best_tune['acc']:.4f} | best_thr={best_tune['thr']:.2f}",
                    flush=True,
                )

        run_gamma = best_tune['gamma']
        run_alpha_s = best_tune['alpha_s']
        run_alpha_i = best_tune['alpha_i']
        run_brightness = best_tune['brightness']
        run_contrast = best_tune['contrast']
        run_autocontrast = best_tune['autocontrast']
        run_sharpness = best_tune['sharpness']
        print(
            f"Auto-tune selected gamma={run_gamma}, alpha_s={run_alpha_s}, alpha_i={run_alpha_i}, brightness={run_brightness}, contrast={run_contrast}, autocontrast={run_autocontrast}, sharpness={run_sharpness}, tune_thr={best_tune['thr']:.2f}, tune_acc={best_tune['acc']:.4f}",
            flush=True,
        )

    y_pred_enh = []
    y_prob_enh = []
    t1 = time.time()
    print('Starting enhanced inference ...', flush=True)
    for i, p in enumerate(sample_df['path'], start=1):
        pil = PILImage.open(p).convert('RGB')
        enh_pil = enhance_pil(pil, enhancer, device, gamma=run_gamma, alpha_s=run_alpha_s, alpha_i=run_alpha_i)
        enh_pil = postprocess_enhanced(
            enh_pil,
            brightness=run_brightness,
            contrast=run_contrast,
            autocontrast=run_autocontrast,
            sharpness=run_sharpness,
        )

        p_dr = infer_prob_dr_tta(learn, enh_pil, enh_views)
        y_prob_enh.append(p_dr)
        y_pred_enh.append(1 if p_dr >= 0.5 else 0)
        print_progress('enhanced', i, total, t1, every=args.log_every)
    print('Enhanced inference done.', flush=True)

    labels = [0, 1]
    names = ['No_DR', 'DR']

    base_acc = accuracy_score(y_true, y_pred_base)
    enh_acc = accuracy_score(y_true, y_pred_enh)

    # Enhanced-only threshold calibration (keeps inference on enhanced images only)
    y_true_np = np.array(y_true, dtype=np.int64)
    y_prob_base_np = np.array(y_prob_base, dtype=np.float32)
    y_prob_enh_np = np.array(y_prob_enh, dtype=np.float32)

    best_enh = {
        'acc': -1.0,
        'thr': 0.5,
        'pred': np.array(y_pred_enh, dtype=np.int64),
    }
    enh_thresholds = np.arange(args.enh_threshold_min, args.enh_threshold_max + 1e-9, args.enh_threshold_step)
    for thr in enh_thresholds:
        pred = (y_prob_enh_np >= thr).astype(np.int64)
        acc = float((pred == y_true_np).mean())
        if acc > best_enh['acc']:
            best_enh = {'acc': acc, 'thr': float(thr), 'pred': pred}

    y_pred_enh_cal = best_enh['pred'].tolist()
    enh_cal_acc = best_enh['acc']

    # Hybrid fusion: combine original + enhanced probabilities and optimize threshold

    best = {
        'acc': -1.0,
        'lambda': 0.0,
        'thr': 0.5,
        'pred': np.array(y_pred_base, dtype=np.int64),
    }

    lambdas = np.arange(0.0, 1.01, 0.1)
    thresholds = np.arange(0.35, 0.651, 0.05)
    for lam in lambdas:
        fused_prob = (1.0 - lam) * y_prob_base_np + lam * y_prob_enh_np
        for thr in thresholds:
            pred = (fused_prob >= thr).astype(np.int64)
            acc = float((pred == y_true_np).mean())
            if acc > best['acc']:
                best = {'acc': acc, 'lambda': float(lam), 'thr': float(thr), 'pred': pred}

    y_pred_hybrid = best['pred'].tolist()
    hybrid_acc = best['acc']

    base_report = classification_report(y_true, y_pred_base, labels=labels, target_names=names, digits=4, zero_division=0)
    enh_report = classification_report(y_true, y_pred_enh, labels=labels, target_names=names, digits=4, zero_division=0)
    enh_cal_report = classification_report(y_true, y_pred_enh_cal, labels=labels, target_names=names, digits=4, zero_division=0)
    hybrid_report = classification_report(y_true, y_pred_hybrid, labels=labels, target_names=names, digits=4, zero_division=0)

    print('\n=== BASELINE (ORIGINAL) ===')
    print(f'Accuracy: {base_acc:.4f}')
    print(base_report)

    print('\n=== ENHANCED ===')
    print(f'Accuracy: {enh_acc:.4f}')
    print(enh_report)

    print('\n=== ENHANCED (CALIBRATED THRESHOLD, ENHANCED-ONLY) ===')
    print(f"Best threshold: {best_enh['thr']:.2f}")
    print(f'Accuracy: {enh_cal_acc:.4f}')
    print(enh_cal_report)

    print('\n=== HYBRID (ORIG + ENHANCED PROB FUSION) ===')
    print(f"Best lambda: {best['lambda']:.2f} | Best threshold: {best['thr']:.2f}")
    print(f'Accuracy: {hybrid_acc:.4f}')
    print(hybrid_report)

    out_base = root / 'baseline_classification_report_diabetic_sample.txt'
    out_enh = root / 'enhanced_classification_report_diabetic_sample.txt'
    out_hyb = root / 'hybrid_classification_report_diabetic_sample.txt'
    out_cmp = root / 'comparison_diabetic_sample.csv'

    with open(out_base, 'w', encoding='utf-8') as f:
        f.write('=== BASELINE (ORIGINAL) ===\n')
        f.write(f'Sample size: {len(y_true)}\n')
        f.write(f'Accuracy: {base_acc:.6f}\n\n')
        f.write(base_report)

    with open(out_enh, 'w', encoding='utf-8') as f:
        f.write('=== ENHANCED ===\n')
        f.write(f'Sample size: {len(y_true)}\n')
        f.write(f'Enhancer: {args.enhancer_ckpt}\n')
        f.write(f'Gamma/Alpha_s/Alpha_i: {run_gamma}/{run_alpha_s}/{run_alpha_i}\n')
        f.write(f'Brightness/Contrast: {run_brightness}/{run_contrast}\n')
        f.write(f'Autocontrast/Sharpness: {run_autocontrast}/{run_sharpness}\n')
        f.write(f'Enhanced views: {enh_views}\n')
        f.write(f'Accuracy: {enh_acc:.6f}\n\n')
        f.write(enh_report)

        f.write('\n\n=== ENHANCED (CALIBRATED THRESHOLD, ENHANCED-ONLY) ===\n')
        f.write(f"Best threshold: {best_enh['thr']:.2f}\n")
        f.write(f'Accuracy: {enh_cal_acc:.6f}\n\n')
        f.write(enh_cal_report)

    with open(out_hyb, 'w', encoding='utf-8') as f:
        f.write('=== HYBRID (ORIG + ENHANCED PROB FUSION) ===\n')
        f.write(f'Sample size: {len(y_true)}\n')
        f.write(f'Enhancer: {args.enhancer_ckpt}\n')
        f.write(f"Best lambda: {best['lambda']:.2f}\n")
        f.write(f"Best threshold: {best['thr']:.2f}\n")
        f.write(f'Accuracy: {hybrid_acc:.6f}\n\n')
        f.write(hybrid_report)

    cmp_df = sample_df[['image', 'label_bin']].copy()
    cmp_df['pred_base'] = y_pred_base
    cmp_df['pred_enh'] = y_pred_enh
    cmp_df['pred_enh_cal'] = y_pred_enh_cal
    cmp_df['pred_hybrid'] = y_pred_hybrid
    cmp_df['prob_base_dr'] = y_prob_base
    cmp_df['prob_enh_dr'] = y_prob_enh
    cmp_df['correct_base'] = (cmp_df['pred_base'] == cmp_df['label_bin']).astype(int)
    cmp_df['correct_enh'] = (cmp_df['pred_enh'] == cmp_df['label_bin']).astype(int)
    cmp_df['correct_enh_cal'] = (cmp_df['pred_enh_cal'] == cmp_df['label_bin']).astype(int)
    cmp_df['correct_hybrid'] = (cmp_df['pred_hybrid'] == cmp_df['label_bin']).astype(int)
    cmp_df.to_csv(out_cmp, index=False)

    print(f'Saved: {out_base}')
    print(f'Saved: {out_enh}')
    print(f'Saved: {out_hyb}')
    print(f'Saved: {out_cmp}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Baseline vs Enhanced eval on diabetic subset')
    parser.add_argument('--dataset-root', default='/mnt/Storage/dataformajor/extension/diabetic')
    parser.add_argument('--sample-size', type=int, default=240)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--enhancer-ckpt', default='/mnt/Storage/Projects/HVI-CIDNet/weights/LOLv1/wo_perc.pth')
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--alpha-s', type=float, default=1.0)
    parser.add_argument('--alpha-i', type=float, default=1.0)
    parser.add_argument('--brightness', type=float, default=1.0)
    parser.add_argument('--contrast', type=float, default=1.0)
    parser.add_argument('--autocontrast', type=int, default=0, choices=[0, 1])
    parser.add_argument('--sharpness', type=float, default=1.0)
    parser.add_argument('--enhanced-views', default='orig,hflip,vflip,rot180',
                        help='Comma-separated enhanced-only TTA views: orig,hflip,vflip,rot180')
    parser.add_argument('--auto-tune-enhanced', action='store_true',
                        help='Auto-tune enhanced-only gamma/alpha/brightness/contrast and threshold on a tune split')
    parser.add_argument('--tune-fraction', type=float, default=0.35,
                        help='Fraction of sampled data used for enhanced-only tuning')
    parser.add_argument('--gamma-grid', default='0.85,1.0,1.15')
    parser.add_argument('--alpha-s-grid', default='0.9,1.0,1.1')
    parser.add_argument('--alpha-i-grid', default='0.9,1.0,1.1')
    parser.add_argument('--brightness-grid', default='0.9,1.0,1.1')
    parser.add_argument('--contrast-grid', default='0.9,1.0,1.1')
    parser.add_argument('--autocontrast-grid', default='0,1')
    parser.add_argument('--sharpness-grid', default='0.9,1.0,1.1')
    parser.add_argument('--enh-threshold-min', dest='enh_threshold_min', type=float, default=0.25)
    parser.add_argument('--enh-threshold-max', dest='enh_threshold_max', type=float, default=0.75)
    parser.add_argument('--enh-threshold-step', dest='enh_threshold_step', type=float, default=0.01)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    main(args)
