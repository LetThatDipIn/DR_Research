from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_REF_IMAGE_DIR = '/mnt/Storage/dataformajor/extension/diabetic/resized_train_cropped/resized_train_cropped'
DEFAULT_REF_LABELS_CSV = '/mnt/Storage/dataformajor/extension/diabetic/trainLabels_cropped.csv'
DEFAULT_REF_STATS_JSON = str(PROJECT_ROOT / 'results/reference_stats/sme_reference_rgb_statistics.json')
DEFAULT_ENHANCED_DIR = '/mnt/Storage/dataformajor/extension/diabetic/enhanced_train_test4'
DEFAULT_SME_GLOBAL_OUT = str(PROJECT_ROOT / 'results/reference_stats/sme_global_outputs')
DEFAULT_SME_PERIMAGE_OUT = str(PROJECT_ROOT / 'results/reference_stats/sme_perimage_outputs')


def load_image_01(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def save_image_01(arr_01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_8 = (np.clip(arr_01, 0, 1) * 255.0).round().astype(np.uint8)
    Image.fromarray(arr_8).save(path)


def fundus_mask(rgb_01: np.ndarray, threshold: float) -> np.ndarray:
    return rgb_01.max(axis=-1) > threshold


def channel_stats(rgb_01: np.ndarray, mask: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    pixels = rgb_01.reshape(-1, 3) if mask is None else rgb_01[mask]
    if len(pixels) == 0:
        return np.zeros(3, dtype=np.float64), np.ones(3, dtype=np.float64)
    means = pixels.mean(axis=0)
    stds = pixels.std(axis=0) + 1e-8
    return means.astype(np.float64), stds.astype(np.float64)


def collect_paths(image_dir: Path, pattern: str, max_images: int = 0, seed: int = 42) -> List[Path]:
    paths = sorted(image_dir.rglob(pattern))
    if max_images > 0 and len(paths) > max_images:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=max_images, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    return paths


def build_reference_paths(
    ref_image_dir: Path,
    ref_glob: str,
    labels_csv: Path | None,
    label_col: str,
    healthy_value: int,
    ref_sample_n: int,
    seed: int,
) -> List[Path]:
    all_paths = collect_paths(ref_image_dir, ref_glob, max_images=0, seed=seed)
    if not all_paths:
        raise FileNotFoundError(f'No reference images found in {ref_image_dir} with {ref_glob}')

    if labels_csv is None:
        paths = all_paths
    else:
        df = pd.read_csv(labels_csv)
        if 'image' not in df.columns:
            raise KeyError(f"Expected 'image' column in {labels_csv}")
        if label_col not in df.columns:
            raise KeyError(f"Expected label column '{label_col}' in {labels_csv}")
        df = df[df[label_col].astype(int) == int(healthy_value)].copy()

        stem_to_path = {}
        for path in all_paths:
            stem_to_path.setdefault(path.stem, path)

        selected = []
        for image_id in df['image'].astype(str).tolist():
            key = Path(image_id).stem
            if key in stem_to_path:
                selected.append(stem_to_path[key])
        paths = sorted(set(selected))

    if not paths:
        raise RuntimeError('Reference image list is empty after filtering.')

    if ref_sample_n > 0 and len(paths) > ref_sample_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=ref_sample_n, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    return paths


def compute_reference_stats(args) -> None:
    ref_image_dir = Path(args.ref_image_dir)
    labels_csv = Path(args.ref_labels_csv) if args.ref_labels_csv else None
    stats_json = Path(args.ref_stats_json)

    paths = build_reference_paths(
        ref_image_dir=ref_image_dir,
        ref_glob=args.ref_image_glob,
        labels_csv=labels_csv,
        label_col=args.ref_label_col,
        healthy_value=args.ref_healthy_value,
        ref_sample_n=args.ref_sample_n,
        seed=args.seed,
    )

    print(f'Computing reference stats from {len(paths)} images...')
    means_list = []
    stds_list = []

    for i, path in enumerate(paths, start=1):
        try:
            img = load_image_01(path)
            mask = fundus_mask(img, args.mask_threshold)
            if int(mask.sum()) < args.min_mask_pixels:
                continue
            means, stds = channel_stats(img, mask)
            means_list.append(means)
            stds_list.append(stds)
        except Exception as exc:
            print(f'  skip {path.name}: {exc}')
        if i % 200 == 0 or i == len(paths):
            print(f'  progress {i}/{len(paths)}')

    if not means_list:
        raise RuntimeError('No valid reference images after mask filtering.')

    means_arr = np.stack(means_list, axis=0)
    stds_arr = np.stack(stds_list, axis=0)
    mu_ref = np.median(means_arr, axis=0)
    sigma_ref = np.median(stds_arr, axis=0)

    payload = {
        'mu_ref': mu_ref.tolist(),
        'sigma_ref': sigma_ref.tolist(),
        'n_images': int(len(means_arr)),
        'mask_threshold': float(args.mask_threshold),
        'mean_spread_std': means_arr.std(axis=0).tolist(),
        'std_spread_std': stds_arr.std(axis=0).tolist(),
        'ref_image_dir': str(ref_image_dir.resolve()),
        'ref_labels_csv': str(labels_csv.resolve()) if labels_csv is not None else None,
        'ref_label_col': args.ref_label_col,
        'ref_healthy_value': int(args.ref_healthy_value),
    }

    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(payload, indent=2))

    print('\nReference statistics (median over images):')
    print(f"  mu_ref    = [{mu_ref[0]:.4f}, {mu_ref[1]:.4f}, {mu_ref[2]:.4f}] (R,G,B)")
    print(f"  sigma_ref = [{sigma_ref[0]:.4f}, {sigma_ref[1]:.4f}, {sigma_ref[2]:.4f}]")
    print(f'\nSaved -> {stats_json}')


def image_stats_for_paths(
    paths: Iterable[Path],
    mask_threshold: float,
    min_mask_pixels: int,
    log_every: int = 200,
) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    means = []
    stds = []
    valid_paths = []
    total = len(paths)
    for i, path in enumerate(paths, start=1):
        img = load_image_01(path)
        mask = fundus_mask(img, mask_threshold)
        if int(mask.sum()) < min_mask_pixels:
            if i % log_every == 0 or i == total:
                print(f'  global-stats progress {i}/{total} | valid={len(valid_paths)}')
            continue
        mu, sigma = channel_stats(img, mask)
        means.append(mu)
        stds.append(sigma)
        valid_paths.append(path)
        if i % log_every == 0 or i == total:
            print(f'  global-stats progress {i}/{total} | valid={len(valid_paths)}')
    if not means:
        raise RuntimeError('No valid images for statistics extraction.')
    return np.stack(means, 0), np.stack(stds, 0), valid_paths


def apply_sme(args) -> None:
    stats_json = Path(args.ref_stats_json)
    if not stats_json.exists():
        raise FileNotFoundError(f'Missing reference stats json: {stats_json}. Run --compute-ref first.')

    payload = json.loads(stats_json.read_text())
    mu_ref = np.asarray(payload['mu_ref'], dtype=np.float64)
    sigma_ref = np.asarray(payload['sigma_ref'], dtype=np.float64)

    in_dir = Path(args.enhanced_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f'Enhanced input directory not found: {in_dir}')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = collect_paths(in_dir, args.enhanced_glob, max_images=args.max_images, seed=args.seed)
    if not paths:
        raise RuntimeError(f'No enhanced images found in {in_dir} with {args.enhanced_glob}')

    print(f'Applying SME mode={args.mode} on {len(paths)} images -> {out_dir}')

    global_mu_enh = None
    global_sigma_enh = None
    if args.mode == 'global':
        print('Computing global enhanced statistics...')
        means_arr, stds_arr, valid_paths = image_stats_for_paths(paths, args.mask_threshold, args.min_mask_pixels)
        global_mu_enh = np.median(means_arr, axis=0)
        global_sigma_enh = np.median(stds_arr, axis=0)
        paths = valid_paths
        print(
            f"Global enhanced stats: mu=[{global_mu_enh[0]:.4f},{global_mu_enh[1]:.4f},{global_mu_enh[2]:.4f}] "
            f"sigma=[{global_sigma_enh[0]:.4f},{global_sigma_enh[1]:.4f},{global_sigma_enh[2]:.4f}]"
        )

    before_means = []
    after_means = []

    for i, path in enumerate(paths, start=1):
        img = load_image_01(path)
        mask = fundus_mask(img, args.mask_threshold)
        if int(mask.sum()) < args.min_mask_pixels:
            continue

        if args.mode == 'perimage':
            mu_enh, sigma_enh = channel_stats(img, mask)
        else:
            mu_enh = global_mu_enh
            sigma_enh = global_sigma_enh

        scale = sigma_ref / np.maximum(sigma_enh, 1e-8)
        out = (img - mu_enh.reshape(1, 1, 3)) * scale.reshape(1, 1, 3) + mu_ref.reshape(1, 1, 3)
        out = np.clip(out, 0.0, 1.0)
        out[~mask] = img[~mask]

        save_image_01(out, out_dir / path.name)

        before_means.append(channel_stats(img, mask)[0])
        after_means.append(channel_stats(out, mask)[0])

        if i % 200 == 0 or i == len(paths):
            print(f'  progress {i}/{len(paths)}')

    before_arr = np.stack(before_means, 0)
    after_arr = np.stack(after_means, 0)

    print('\nBefore-SME mean channels (avg across images):')
    print(f"  R={before_arr[:,0].mean():.4f}, G={before_arr[:,1].mean():.4f}, B={before_arr[:,2].mean():.4f}")
    print('After-SME mean channels (avg across images):')
    print(f"  R={after_arr[:,0].mean():.4f}, G={after_arr[:,1].mean():.4f}, B={after_arr[:,2].mean():.4f}")
    print('Target reference means:')
    print(f"  R={mu_ref[0]:.4f}, G={mu_ref[1]:.4f}, B={mu_ref[2]:.4f}")

    report = {
        'mode': args.mode,
        'input_dir': str(in_dir.resolve()),
        'output_dir': str(out_dir.resolve()),
        'n_input': int(len(paths)),
        'mu_ref': mu_ref.tolist(),
        'sigma_ref': sigma_ref.tolist(),
        'before_mean_of_means': before_arr.mean(axis=0).tolist(),
        'after_mean_of_means': after_arr.mean(axis=0).tolist(),
        'mask_threshold': float(args.mask_threshold),
    }
    if global_mu_enh is not None:
        report['mu_enh_global'] = global_mu_enh.tolist()
        report['sigma_enh_global'] = global_sigma_enh.tolist()

    report_path = out_dir / 'sme_report.json'
    report_path.write_text(json.dumps(report, indent=2))
    print(f'Report -> {report_path}')


def stats_only(path_dir: Path, glob_pat: str, mask_threshold: float, max_images: int, min_mask_pixels: int, seed: int) -> None:
    paths = collect_paths(path_dir, glob_pat, max_images=max_images, seed=seed)
    if not paths:
        raise RuntimeError(f'No images found in {path_dir} with {glob_pat}')

    means = []
    for path in paths:
        img = load_image_01(path)
        mask = fundus_mask(img, mask_threshold)
        if int(mask.sum()) < min_mask_pixels:
            continue
        mu, _ = channel_stats(img, mask)
        means.append(mu)

    if not means:
        raise RuntimeError('No valid masked images in stats-only run.')
    means_arr = np.stack(means, axis=0)
    print(f'{path_dir} n={len(means_arr)}')
    print(f"  R: mean={means_arr[:,0].mean():.4f} std={means_arr[:,0].std():.4f}")
    print(f"  G: mean={means_arr[:,1].mean():.4f} std={means_arr[:,1].std():.4f}")
    print(f"  B: mean={means_arr[:,2].mean():.4f} std={means_arr[:,2].std():.4f}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Statistics-Matched Enhancement (SME)')

    parser.add_argument('--compute-ref', action='store_true', help='Compute reference statistics and write JSON')
    parser.add_argument('--apply', choices=['global', 'perimage'], default=None, help='Apply SME transform')
    parser.add_argument('--stats-only', type=str, default=None, help='Print masked RGB stats for a directory')

    parser.add_argument('--ref-image-dir', type=str, default=DEFAULT_REF_IMAGE_DIR)
    parser.add_argument('--ref-image-glob', type=str, default='*.jpeg')
    parser.add_argument('--ref-labels-csv', type=str, default=DEFAULT_REF_LABELS_CSV)
    parser.add_argument('--ref-label-col', type=str, default='level')
    parser.add_argument('--ref-healthy-value', type=int, default=0)
    parser.add_argument('--ref-sample-n', type=int, default=1000)
    parser.add_argument('--ref-stats-json', type=str, default=DEFAULT_REF_STATS_JSON)

    parser.add_argument('--enhanced-dir', type=str, default=DEFAULT_ENHANCED_DIR)
    parser.add_argument('--enhanced-glob', type=str, default='*.jpeg')
    parser.add_argument('--out-dir', type=str, default='')
    parser.add_argument('--max-images', type=int, default=0)

    parser.add_argument('--mask-threshold', type=float, default=0.08)
    parser.add_argument('--min-mask-pixels', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.stats_only:
        stats_only(
            path_dir=Path(args.stats_only),
            glob_pat=args.enhanced_glob,
            mask_threshold=args.mask_threshold,
            max_images=args.max_images,
            min_mask_pixels=args.min_mask_pixels,
            seed=args.seed,
        )
        return

    if args.compute_ref:
        compute_reference_stats(args)
        return

    if args.apply:
        args.mode = args.apply
        if not args.out_dir:
            args.out_dir = DEFAULT_SME_GLOBAL_OUT if args.mode == 'global' else DEFAULT_SME_PERIMAGE_OUT
        apply_sme(args)
        return

    parser.print_help()


if __name__ == '__main__':
    main()