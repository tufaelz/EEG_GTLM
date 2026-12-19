import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import load_arrays, load_splits, subject_metrics, summarize, window_mask


def make_models(seed):
    return {
        "LogReg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, random_state=seed)),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, eval_metric="logloss", random_state=seed, n_jobs=-1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = load_arrays(args.graph_dir)
    sids, y = d["subject_id"], d["label"]
    feats = {"PSD-only": d["psd_only"].reshape(len(y), -1),
             "PSD+VG": d["X_nodes"].reshape(len(y), -1)}
    feats = {k: np.nan_to_num(v) for k, v in feats.items()}

    rows, preds = [], []
    for sp in load_splits(args.splits)["splits"]:
        tr = window_mask(sids, sp["train"] + sp["val"])  # no tuning here, so val joins train
        te = window_mask(sids, sp["test"])
        for fname, X in feats.items():
            for mname, build in make_models(args.seed).items():
                clf = build().fit(X[tr], y[tr])
                p = clf.predict_proba(X[te])[:, 1]
                m, subj = subject_metrics(sids[te], y[te], p)
                model = f"{mname} [{fname}]"
                rows.append({"model": model, "repeat": sp["repeat"], "fold": sp["fold"], **m})
                subj["model"], subj["repeat"], subj["fold"] = model, sp["repeat"], sp["fold"]
                preds.append(subj)
        print(f"done repeat {sp['repeat']} fold {sp['fold']}")

    import pandas as pd
    pd.concat(preds).to_csv(out / "classical_subject_predictions.csv", index=False)
    summarize(rows, out / "classical_results.csv")


if __name__ == "__main__":
    main()
