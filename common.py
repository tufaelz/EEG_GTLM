import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)


def load_arrays(graph_dir):
    d = np.load(Path(graph_dir) / "arrays.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def load_splits(path):
    with open(path) as f:
        return json.load(f)


def window_mask(subject_ids, subjects):
    return np.isin(subject_ids, np.array(subjects, dtype=subject_ids.dtype))


def subject_metrics(subject_ids, y_true, p_window, threshold=0.5):
    """Average window probabilities per subject, then score at the subject level."""
    df = pd.DataFrame({"sid": subject_ids, "y": y_true, "p": p_window})
    subj = df.groupby("sid").agg(y=("y", "first"), p=("p", "mean"))
    pred = (subj.p >= threshold).astype(int)
    out = {
        "subj_auroc": roc_auc_score(subj.y, subj.p) if subj.y.nunique() > 1 else np.nan,
        "subj_macro_f1": f1_score(subj.y, pred, average="macro", zero_division=0),
        "subj_precision": precision_score(subj.y, pred, zero_division=0),
        "subj_recall": recall_score(subj.y, pred, zero_division=0),
        "subj_accuracy": accuracy_score(subj.y, pred),
        "win_auroc": roc_auc_score(y_true, p_window) if len(set(y_true)) > 1 else np.nan,
    }
    return out, subj.reset_index()


def summarize(rows: list[dict], out_csv):
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    metrics = [c for c in df.columns if c.startswith(("subj_", "win_"))]
    summary = df.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.round(3)
    summary.to_csv(str(out_csv).replace(".csv", "_summary.csv"))
    show = pd.DataFrame({m: summary[f"{m}_mean"].map("{:.3f}".format) + " ± "
                         + summary[f"{m}_std"].map("{:.3f}".format) for m in metrics})
    print(show.to_string())
    return summary
