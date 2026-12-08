"""
statistics_utils.py — drop-in statistical tests for the paper.

Usage:
    from statistics_utils import mcnemar_paired, bootstrap_ci, compare_methods, report_table

    # inputs are 1-D numpy arrays of predicted labels and the ground truth,
    # aligned to the same test-set ordering.
    y_true    = np.array([...])   # (n,)
    baseline  = np.array([...])   # (n,)  predictions from the baseline classifier
    raw_lol   = np.array([...])
    fix4      = np.array([...])
    selective = np.array([...])

    compare_methods(
        y_true,
        {"Baseline": baseline, "Raw LOL": raw_lol, "Fix4": fix4,
         "Selective": selective},
        reference="Baseline",
        metrics=("accuracy", "sensitivity"),
    )

What you get:
    - Pairwise McNemar's χ² (with continuity correction) for every method vs a
      chosen reference, on the error-discordance contingency table.
    - Bootstrap 95% CIs for accuracy, sensitivity (recall of the positive class),
      specificity, and macro-F1 — for every method.
    - A printable table you can paste into the paper.

No heavy dependencies beyond numpy, sklearn, and statsmodels (one
`pip install statsmodels` if you don't have it).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Tuple

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
)

try:
    from statsmodels.stats.contingency_tables import mcnemar as _sm_mcnemar
    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False


# ---------------------------------------------------------------------------
# Metric zoo. Each metric is a pure function (y_true, y_pred) -> float.
# ---------------------------------------------------------------------------
def _accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def _sensitivity(y_true, y_pred, pos_label=1):
    """Recall of the positive class. Binary by default; pass pos_label for multi."""
    return recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)


def _specificity(y_true, y_pred, pos_label=1):
    """TN / (TN + FP)."""
    cm = confusion_matrix(y_true, y_pred, labels=sorted(np.unique(y_true)))
    # assumes 2 classes: rows/cols ordered ascending -> cm = [[TN, FP], [FN, TP]]
    if cm.shape == (2, 2):
        tn, fp = cm[0, 0], cm[0, 1]
        return tn / max(tn + fp, 1)
    return float("nan")


def _macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def _recall_class(y_true, y_pred, cls):
    """Per-class recall (useful for DRUSEN recall on OCT)."""
    return recall_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0)


METRIC_FNS: Dict[str, Callable] = {
    "accuracy":    _accuracy,
    "sensitivity": _sensitivity,    # binary only, assumes pos_label=1
    "specificity": _specificity,    # binary only
    "macro_f1":    _macro_f1,
}


# ---------------------------------------------------------------------------
# McNemar's test on paired predictions
# ---------------------------------------------------------------------------
@dataclass
class McNemarResult:
    b01: int           # baseline correct, method wrong
    b10: int           # baseline wrong,   method correct
    statistic: float
    pvalue: float
    def pretty(self) -> str:
        sig = "***" if self.pvalue < 1e-3 else "**" if self.pvalue < 1e-2 else "*" if self.pvalue < 5e-2 else ""
        return f"b01={self.b01} b10={self.b10} χ²={self.statistic:.2f} p={self.pvalue:.2e} {sig}"


def mcnemar_paired(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    correction: bool = True,
    exact_threshold: int = 25,
) -> McNemarResult:
    """
    McNemar's test comparing two classifiers on the same test set.

    Contingency table is built over disagreements on correctness:
      b01 = samples where A is right and B is wrong
      b10 = samples where A is wrong and B is right

    Uses the exact binomial when (b01 + b10) is small (< exact_threshold),
    falling back to the chi-square approximation with continuity correction.
    """
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    a_right = (pred_a == y_true); b_right = (pred_b == y_true)
    b01 = int(((a_right)  & (~b_right)).sum())
    b10 = int(((~a_right) & ( b_right)).sum())

    if _HAS_STATSMODELS:
        table = [[0, b01], [b10, 0]]
        use_exact = (b01 + b10) < exact_threshold
        res = _sm_mcnemar(table, exact=use_exact, correction=correction and not use_exact)
        return McNemarResult(b01=b01, b10=b10, statistic=float(res.statistic), pvalue=float(res.pvalue))

    # minimal fallback: χ² with continuity correction. Good enough if n is not tiny.
    n = b01 + b10
    if n == 0:
        return McNemarResult(b01, b10, 0.0, 1.0)
    stat = (abs(b01 - b10) - 1) ** 2 / n
    # survival of χ²₁: p = erfc(sqrt(stat/2))
    from math import erfc, sqrt
    p = erfc(sqrt(stat / 2))
    return McNemarResult(b01, b10, float(stat), float(p))


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Percentile bootstrap CI for a metric on a single (y_true, y_pred) pair.

    Returns (point_estimate, lower, upper) at the (1-alpha)*100% level.
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    n = len(y_true)
    point = metric_fn(y_true, y_pred)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = metric_fn(y_true[idx], y_pred[idx])
    lo = float(np.quantile(vals, alpha / 2))
    hi = float(np.quantile(vals, 1 - alpha / 2))
    return float(point), lo, hi


# ---------------------------------------------------------------------------
# One-call reporter
# ---------------------------------------------------------------------------
def compare_methods(
    y_true: np.ndarray,
    preds: Dict[str, np.ndarray],
    reference: Optional[str] = None,
    metrics: Iterable[str] = ("accuracy", "sensitivity"),
    n_boot: int = 1000,
    alpha: float = 0.05,
    pos_label: int = 1,
    verbose: bool = True,
) -> Dict:
    """
    Builds a per-method report of bootstrap CIs for each metric, plus pairwise
    McNemar results against a chosen reference method.

    Prints a formatted table when verbose=True. Returns the full dict too.
    """
    if reference is not None and reference not in preds:
        raise KeyError(f"reference '{reference}' not in preds")

    report = {"metrics": {}, "mcnemar": {}}
    y_true = np.asarray(y_true)

    # CIs
    for method, yhat in preds.items():
        report["metrics"][method] = {}
        for mname in metrics:
            fn = METRIC_FNS[mname]
            if mname in ("sensitivity", "specificity"):
                fn = (lambda a, b, _fn=fn, _pl=pos_label: _fn(a, b, pos_label=_pl))
            pt, lo, hi = bootstrap_ci(y_true, yhat, fn, n_boot=n_boot, alpha=alpha)
            report["metrics"][method][mname] = {"point": pt, "lo": lo, "hi": hi}

    # pairwise McNemar vs reference
    if reference is not None:
        ref_pred = preds[reference]
        for method, yhat in preds.items():
            if method == reference:
                continue
            report["mcnemar"][method] = mcnemar_paired(y_true, ref_pred, yhat)

    if verbose:
        _print_report(report, list(preds.keys()), reference, metrics, alpha)
    return report


def _print_report(report, method_order, reference, metrics, alpha):
    width_method = max(12, max(len(m) for m in method_order) + 2)
    pct = lambda v: f"{100*v:5.2f}"
    ci_str = lambda d: f"{pct(d['point'])} [{pct(d['lo'])}, {pct(d['hi'])}]"
    print(f"\n{'Method':<{width_method}}" + "".join(f"{m:>28}" for m in metrics))
    print("-" * (width_method + 28 * len(list(metrics))))
    for m in method_order:
        row = f"{m:<{width_method}}"
        for mname in metrics:
            row += f"{ci_str(report['metrics'][m][mname]):>28}"
        print(row)
    if reference is None:
        return
    print(f"\nMcNemar's test vs {reference!r} (exact or χ² with continuity correction):")
    for m in method_order:
        if m == reference: continue
        r = report["mcnemar"][m]
        print(f"  {m:<{width_method-2}}  {r.pretty()}")


# ---------------------------------------------------------------------------
# Tiny self-test so you can confirm the file runs
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 2, size=n)
    # simulate: baseline 93% accurate, raw_lol 88%, fix4 93.3%, selective 93.5%
    def corrupt(y, acc):
        flips = rng.random(size=len(y)) > acc
        out = y.copy()
        out[flips] = 1 - out[flips]
        return out
    preds = {
        "Baseline":  corrupt(y, 0.9315),
        "Raw LOL":   corrupt(y, 0.8800),
        "Fix4":      corrupt(y, 0.9335),
        "Selective": corrupt(y, 0.9350),
    }
    compare_methods(y, preds, reference="Baseline",
                    metrics=("accuracy", "sensitivity", "specificity"))
