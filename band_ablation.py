import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_arrays, load_splits, subject_metrics, window_mask

ap = argparse.ArgumentParser()
ap.add_argument("--graph_dir", required=True)
ap.add_argument("--splits", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--gain_invariant", action="store_true",
                help="subtract each window's mean dB over all nodes from the absolute-power feature, "
                     "removing overall amplitude/gain differences and keeping only the spatial/band pattern")
args = ap.parse_args()

d = load_arrays(args.graph_dir)
sids, y = d["subject_id"], d["label"]
names = [str(n) for n in d["node_names"]]
bands = sorted({n.split("_")[1] for n in names}, key=lambda b: names.index(next(n for n in names if n.endswith("_" + b))))
psd = d["psd_only"].copy()                            # (W, nodes, 2): [power dB, relative]
if args.gain_invariant:
    psd[:, :, 0] -= psd[:, :, 0].mean(axis=1, keepdims=True)
    print("gain-invariant mode: absolute power has the window's mean dB removed")
print("bands present:", bands)

subsets = {b: [b] for b in bands}
subsets["theta+alpha"] = [b for b in bands if b in ("theta", "alpha")]
subsets["delta+theta+alpha"] = [b for b in bands if b in ("delta", "theta", "alpha")]
subsets["all but delta"] = [b for b in bands if b != "delta"]
subsets["all"] = bands
ftypes = {"abs": [0], "rel": [1], "both": [0, 1]}

splits = load_splits(args.splits)["splits"]
rows = []
for sname, bs in subsets.items():
    idx = [i for i, n in enumerate(names) if n.split("_")[1] in bs]
    for fname, fi in ftypes.items():
        X = np.nan_to_num(psd[:, idx][:, :, fi].reshape(len(y), -1))
        fold_auc, preds = [], []
        for sp in splits:
            tr = window_mask(sids, sp["train"] + sp["val"]); te = window_mask(sids, sp["test"])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, random_state=args.seed))
            clf.fit(X[tr], y[tr])
            m, subj = subject_metrics(sids[te], y[te], clf.predict_proba(X[te])[:, 1])
            fold_auc.append(m["subj_auroc"]); subj["repeat"] = sp["repeat"]; preds.append(subj)
        P = pd.concat(preds)
        pooled = np.mean([roc_auc_score(g.y, g.p) for _, g in P.groupby("repeat")])
        rows.append({"bands": sname, "features": fname, "n_feat": X.shape[1],
                     "fold_auroc": f"{np.nanmean(fold_auc):.3f} ± {np.nanstd(fold_auc):.3f}",
                     "pooled_auroc": round(pooled, 3)})
print(pd.DataFrame(rows).to_string(index=False))