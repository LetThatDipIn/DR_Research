from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from statistics_utils import compare_methods


TRUE_COL_CANDIDATES = (
    'y_true',
    'true_label',
    'label_bin',
    'label',
    'target',
)


def detect_true_col(columns: Iterable[str]) -> str:
    cols = list(columns)
    for name in TRUE_COL_CANDIDATES:
        if name in cols:
            return name
    raise KeyError(
        'Could not auto-detect ground-truth column. '
        f'Tried: {TRUE_COL_CANDIDATES}. Use --y-true-col explicitly.'
    )


def auto_detect_pred_columns(columns: Iterable[str]) -> Dict[str, str]:
    cols = list(columns)
    selected: Dict[str, str] = {}
    for col in cols:
        lower = col.lower()
        if 'pred' in lower and lower not in ('pred', 'prediction'):
            method_name = col
            selected[method_name] = col
    if not selected:
        raise KeyError('No prediction columns found. Pass --method Name=column at least twice.')
    return selected


def parse_method_args(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f"Invalid --method '{item}'. Expected format Name=column_name")
        name, col = item.split('=', 1)
        name = name.strip()
        col = col.strip()
        if not name or not col:
            raise ValueError(f"Invalid --method '{item}'. Empty name/column not allowed.")
        out[name] = col
    return out


def render_table(report: Dict, method_order: List[str], metrics: Tuple[str, ...]) -> str:
    width_method = max(12, max(len(m) for m in method_order) + 2)
    pct = lambda v: f"{100 * v:5.2f}"

    lines = []
    header = f"{'Method':<{width_method}}" + ''.join(f"{m:>28}" for m in metrics)
    lines.append(header)
    lines.append('-' * (width_method + 28 * len(metrics)))

    for method in method_order:
        row = f"{method:<{width_method}}"
        for mname in metrics:
            d = report['metrics'][method][mname]
            cell = f"{pct(d['point'])} [{pct(d['lo'])}, {pct(d['hi'])}]"
            row += f"{cell:>28}"
        lines.append(row)
    return '\n'.join(lines)


def serialize_report(report: Dict) -> Dict:
    serial = {'metrics': report['metrics'], 'mcnemar': {}}
    for method, obj in report['mcnemar'].items():
        if is_dataclass(obj):
            serial['mcnemar'][method] = asdict(obj)
        else:
            serial['mcnemar'][method] = {
                'b01': int(getattr(obj, 'b01')),
                'b10': int(getattr(obj, 'b10')),
                'statistic': float(getattr(obj, 'statistic')),
                'pvalue': float(getattr(obj, 'pvalue')),
            }
    return serial


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run bootstrap CIs + McNemar tests from a prediction CSV using statistics_utils.py'
    )
    parser.add_argument('--csv', required=True, help='Path to CSV with ground truth and prediction columns')
    parser.add_argument('--y-true-col', default=None, help='Ground truth column name (auto-detected if omitted)')
    parser.add_argument(
        '--method',
        action='append',
        default=[],
        help='Method mapping in the form Name=column_name (repeat for each method).',
    )
    parser.add_argument('--reference', required=True, help='Reference method name for McNemar comparisons')
    parser.add_argument('--metrics', nargs='+', default=['accuracy', 'sensitivity', 'specificity'])
    parser.add_argument('--n-boot', type=int, default=4000)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--pos-label', type=int, default=1)
    parser.add_argument('--out-prefix', required=True, help='Output file prefix without extension')
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    df = pd.read_csv(csv_path)

    y_true_col = args.y_true_col or detect_true_col(df.columns)
    if y_true_col not in df.columns:
        raise KeyError(f'Ground truth column not found: {y_true_col}')

    if args.method:
        method_to_col = parse_method_args(args.method)
    else:
        autodetected = auto_detect_pred_columns(df.columns)
        method_to_col = {k: v for k, v in autodetected.items()}

    for method, col in method_to_col.items():
        if col not in df.columns:
            raise KeyError(f"Column '{col}' for method '{method}' not found in CSV")

    preds = {method: df[col].astype(int).to_numpy() for method, col in method_to_col.items()}
    y_true = df[y_true_col].astype(int).to_numpy()

    if args.reference not in preds:
        raise KeyError(
            f"Reference '{args.reference}' missing from methods: {list(preds.keys())}. "
            'Set --reference to one of your --method names.'
        )

    metrics = tuple(args.metrics)
    report = compare_methods(
        y_true=y_true,
        preds=preds,
        reference=args.reference,
        metrics=metrics,
        n_boot=args.n_boot,
        alpha=args.alpha,
        pos_label=args.pos_label,
        verbose=True,
    )

    out_prefix = Path(args.out_prefix).expanduser().resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    table_text = render_table(report, list(preds.keys()), metrics)
    txt_path = out_prefix.with_suffix('.table.txt')
    txt_path.write_text(table_text)

    serial_report = serialize_report(report)
    json_path = out_prefix.with_suffix('.report.json')
    json_path.write_text(json.dumps(serial_report, indent=2))

    mc_rows = []
    for method, result in serial_report['mcnemar'].items():
        mc_rows.append(
            {
                'method': method,
                'b01': result['b01'],
                'b10': result['b10'],
                'statistic': result['statistic'],
                'pvalue': result['pvalue'],
            }
        )
    mcnemar_csv = out_prefix.with_suffix('.mcnemar.csv')
    pd.DataFrame(mc_rows).to_csv(mcnemar_csv, index=False)

    print('\nSaved outputs:')
    print(f'  table   : {txt_path}')
    print(f'  json    : {json_path}')
    print(f'  mcnemar : {mcnemar_csv}')


if __name__ == '__main__':
    main()