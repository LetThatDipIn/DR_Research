"""
run_stats.py — load your saved predictions and run the full stats report.

STEP 1: edit PRED_FILES below to point at your actual files.
STEP 2: run `python run_stats.py`. It prints a table you paste into the paper.

Supports .csv, .npy, .pkl, .pickle, .parquet. If your file is something else,
the inspector at the bottom will tell you what it saw.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pickle

from stats_utils import compare_methods


# =====================================================================
# EDIT THIS BLOCK
# =====================================================================
# Point each entry at the file containing that method's predictions.
# If one file contains everything (common pattern: a CSV with columns
# y_true, pred_baseline, pred_raw_lol, ...), set SINGLE_FILE instead and
# leave PRED_FILES as None.

SINGLE_FILE = None  # e.g. "test_predictions.csv"  — or None if one file per method

PRED_FILES = {
    # "display name in table" : ("path/to/file", "key_or_column_for_y_pred", "key_or_column_for_y_true"),
    # y_true column can be None if only one file needs to provide it.
    "Baseline":  ("preds_baseline.csv",  "y_pred", "y_true"),
    "Raw LOL":   ("preds_raw_lol.csv",   "y_pred", None),
    "Fix4":      ("preds_fix4.csv",      "y_pred", None),
    "Selective": ("preds_selective.csv", "y_pred", None),
    # add/remove rows to match what you actually saved:
    # "CLAHE-1.0": ("preds_clahe_1.csv", "y_pred", None),
    # "CLAHE-2.0": ("preds_clahe_2.csv", "y_pred", None),
    # "CLAHE-4.0": ("preds_clahe_4.csv", "y_pred", None),
}

REFERENCE = "Baseline"
METRICS   = ("accuracy", "sensitivity", "specificity")
POS_LABEL = 1   # for binary DR: 1 = has DR, 0 = no DR. Flip if your labels are reversed.
# =====================================================================


def _load_any(path: str | Path):
    """Load whatever the file is and return a pandas DataFrame or a dict-like."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing: {p.resolve()}")
    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p)
    if ext == ".npy":
        arr = np.load(p, allow_pickle=True)
        # if it's a 0-d object array wrapping a dict, unwrap
        if arr.dtype == object and arr.ndim == 0:
            return arr.item()
        return arr
    if ext in (".pkl", ".pickle"):
        with open(p, "rb") as f:
            return pickle.load(f)
    if ext == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"unsupported file type: {ext}")


def _extract_column(obj, key):
    """Pull a 1-D array out of a DataFrame/dict/ndarray/Series given a column key."""
    if isinstance(obj, pd.DataFrame):
        if key not in obj.columns:
            raise KeyError(f"column '{key}' not in columns {list(obj.columns)}")
        return np.asarray(obj[key])
    if isinstance(obj, dict):
        if key not in obj:
            raise KeyError(f"key '{key}' not in dict keys {list(obj.keys())}")
        return np.asarray(obj[key])
    if isinstance(obj, pd.Series):
        return np.asarray(obj)
    if isinstance(obj, np.ndarray):
        # a plain array; key is ignored
        return obj
    raise TypeError(f"don't know how to extract from {type(obj)}")


def _inspect(path):
    """Verbose description of a file's structure — use this if loading fails."""
    obj = _load_any(path)
    print(f"\n  {path}  →  {type(obj).__name__}")
    if isinstance(obj, pd.DataFrame):
        print(f"    shape: {obj.shape}")
        print(f"    columns: {list(obj.columns)}")
        print(f"    head:\n{obj.head(3).to_string(index=False)}")
    elif isinstance(obj, dict):
        for k, v in list(obj.items())[:10]:
            shape = getattr(v, "shape", f"len={len(v)}" if hasattr(v, "__len__") else "scalar")
            print(f"    {k!r}: {type(v).__name__} {shape}")
    elif isinstance(obj, np.ndarray):
        print(f"    shape: {obj.shape}  dtype: {obj.dtype}")
        print(f"    first 5: {obj.ravel()[:5]}")


def main():
    # -------- single-file mode --------
    if SINGLE_FILE is not None:
        df = _load_any(SINGLE_FILE)
        if not isinstance(df, (pd.DataFrame, dict)):
            raise TypeError("SINGLE_FILE must load as a DataFrame or dict (need column names).")
        # find y_true
        y_true_key = next((k for k in ("y_true", "true", "label", "y", "dr_grade", "target")
                           if (isinstance(df, pd.DataFrame) and k in df.columns)
                              or (isinstance(df, dict) and k in df)),
                          None)
        if y_true_key is None:
            keys = df.columns.tolist() if isinstance(df, pd.DataFrame) else list(df.keys())
            raise KeyError(f"couldn't auto-find y_true column. Available: {keys}. "
                           "Rename one of them to 'y_true' or edit this script.")
        y_true = _extract_column(df, y_true_key)
        preds = {}
        source_keys = df.columns.tolist() if isinstance(df, pd.DataFrame) else list(df.keys())
        for k in source_keys:
            if k == y_true_key: continue
            preds[k] = _extract_column(df, k)
        print(f"loaded {len(preds)} methods from {SINGLE_FILE}: {list(preds.keys())}")

    # -------- per-method-file mode --------
    else:
        preds = {}
        y_true = None
        for method, (path, pred_key, true_key) in PRED_FILES.items():
            obj = _load_any(path)
            preds[method] = _extract_column(obj, pred_key)
            if true_key is not None and y_true is None:
                y_true = _extract_column(obj, true_key)
        if y_true is None:
            raise RuntimeError("no file declared y_true. Set true_key on at least one method.")

    # -------- alignment check --------
    n = len(y_true)
    for m, p in preds.items():
        if len(p) != n:
            raise ValueError(f"length mismatch: y_true has {n}, {m} has {len(p)}. "
                             "Predictions must correspond to the same test-set ordering.")

    print(f"\nTest set size: {n}")
    print(f"Positive rate in y_true: {np.mean(np.asarray(y_true) == POS_LABEL):.3f}")

    # -------- run the report --------
    compare_methods(
        y_true, preds,
        reference=REFERENCE,
        metrics=METRICS,
        pos_label=POS_LABEL,
        n_boot=1000,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[!] {type(e).__name__}: {e}")
        print("\nRunning inspector on the files so you can see what's inside:")
        paths = ([SINGLE_FILE] if SINGLE_FILE else [p for (p, _, _) in PRED_FILES.values()])
        for p in paths:
            try: _inspect(p)
            except Exception as ee: print(f"\n  {p}  →  error: {ee}")
