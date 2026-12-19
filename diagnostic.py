import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.signal import csd, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import build_graph_dataset_new as bgd
from common import load_arrays, load_splits, subject_metrics, summarize, window_mask

FS, BANDS, REGIONS = bgd.FS, bgd.BANDS, bgd.REGIONS
BAND_LIST = list(BANDS.values())


# models
def make_models(seed):
    return {
        "LogReg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, random_state=seed)),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, eval_metric="logloss", random_state=seed, n_jobs=-1),
    }


# feature extraction
def mirror_pairs(kept_df, max_dist=0.15):
    """One-to-one (left_idx, right_idx) pairs of kept electrodes that mirror each other."""
    xyz = kept_df[["x", "y", "z"]].to_numpy()
    right = np.where(xyz[:, 0] > 0.05)[0]
    left = np.where(xyz[:, 0] < -0.05)[0]
    target = xyz[right] * np.array([-1, 1, 1])
    D = np.linalg.norm(target[:, None, :] - xyz[left][None, :, :], axis=-1)
    ri, li = linear_sum_assignment(D)
    return [(left[l], right[r]) for r, l in zip(ri, li) if D[r, l] <= max_dist]


def band_power(seg):
    f, pxx = welch(seg, FS, nperseg=4 * FS, axis=-1)
    return np.stack([trapezoid(pxx[:, (f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)], axis=-1)
                     for lo, hi in BAND_LIST], axis=1)  # (n_electrodes, 5)


def clean_for_features(seg, bad, regs):
    """Same treatment as the main pipeline: re-reference on good electrodes, replace bad ones
    by the mean of the good electrodes in their region."""
    good = np.ones(len(seg), bool)
    good[list(bad)] = False
    seg = seg - seg[good].mean(axis=0, keepdims=True)
    for r in set(regs[~good]):
        m = regs == r
        seg[m & ~good] = seg[m & good].mean(axis=0)
    return seg


def window_features(seg, regs, pairs):
    bp = band_power(seg)                                           # (96, 5)
    elec_power = 10 * np.log10(bp + 1e-12).ravel()                 # 480

    lp = np.log(bp + 1e-12)
    asym = np.zeros((len(REGIONS), len(BAND_LIST)))
    for ri, r in enumerate(REGIONS):
        ps = [(l, rr) for l, rr in pairs if regs[rr] == r]
        if ps:
            asym[ri] = np.mean([lp[rr] - lp[l] for l, rr in ps], axis=0)
    reg_bp = np.stack([bp[regs == r].mean(0) for r in REGIONS])    # (5 regions, 5 bands)
    theta, alpha, beta = 1, 2, 3
    ratios = np.r_[np.log10(reg_bp[:, theta] / reg_bp[:, alpha]),
                   np.log10(reg_bp[:, beta] / reg_bp[:, alpha])]
    asym_ratios = np.r_[asym.ravel(), ratios]                      # 25 + 10

    sig = np.stack([seg[regs == r].mean(0) for r in REGIONS])      # (5, T) region averages
    nper = 2 * FS
    f, _ = welch(sig[0], FS, nperseg=nper)
    S = {}
    for i in range(5):
        for j in range(i, 5):
            S[i, j] = csd(sig[i], sig[j], FS, nperseg=nper)[1]
    coh = []
    for i in range(5):
        for j in range(i + 1, 5):
            c = S[i, j] / np.sqrt(S[i, i].real * S[j, j].real + 1e-24)
            for lo, hi in BAND_LIST:
                sel = (f >= lo) & (f < hi)
                coh += [np.mean(np.abs(c[sel]) ** 2), np.mean(np.abs(c[sel].imag))]
    return elec_power, asym_ratios, np.array(coh)


def build_features(npy_dir, graph_dir, notch_hz, win_sec):
    regions = bgd.electrode_regions()
    kept_df = regions[regions.kept].reset_index(drop=True)
    kept_rows, regs = kept_df.row.to_numpy(), kept_df.region.to_numpy()
    pairs = mirror_pairs(kept_df)
    print(f"{len(pairs)} mirrored electrode pairs for the asymmetry features")
    win_len = int(win_sec * FS)

    E, A, C, sids, ys = [], [], [], [], []
    cur, data = None, None
    with open(Path(graph_dir) / "windows.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["subject_id"] != cur:
                cur = r["subject_id"]
                data = bgd.preprocess(np.load(Path(npy_dir) / f"{cur}.npy"), kept_rows, notch_hz)
                print("  features for", cur, flush=True)
            w = r["window"]
            seg = clean_for_features(data[:, w * win_len:(w + 1) * win_len].copy(),
                                     r["bad_electrodes"], regs)
            e, a, c = window_features(seg, regs, pairs)
            E.append(e); A.append(a); C.append(c); sids.append(r["subject_id"]); ys.append(r["label"])
    return (np.stack(E), np.stack(A), np.stack(C)), np.array(sids), np.array(ys)


# parts
def leaky_check(d, seed, out):
    y = d["label"]
    sets = {"PSD-only": d["psd_only"].reshape(len(y), -1), "PSD+VG": d["X_nodes"].reshape(len(y), -1)}
    rows = []
    for name, X in sets.items():
        X = np.nan_to_num(X)
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            clf = make_models(seed)["XGBoost"]().fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        rows.append({"features": name, "split": "RANDOM windows (leaky)",
                     "window_auroc": round(float(np.mean(aucs)), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "leaky_check.csv", index=False)
    print("\n=== PART 1: leaky split (sanity check only, NOT a result) ===")
    print(df.to_string(index=False))
    print("Compare with the subject-wise window AUROC of the same XGBoost models in "
          "classical_results_summary.csv (about 0.47-0.51).\n")


def subject_wise(feature_sets, sids, y, splits, seed, out):
    rows, preds = [], []
    for sp in splits["splits"]:
        tr = window_mask(sids, sp["train"] + sp["val"])
        te = window_mask(sids, sp["test"])
        for fs, X in feature_sets.items():
            X = np.nan_to_num(X)
            for mname, build in make_models(seed).items():
                clf = build().fit(X[tr], y[tr])
                m, subj = subject_metrics(sids[te], y[te], clf.predict_proba(X[te])[:, 1])
                model = f"{mname} [{fs}]"
                rows.append({"model": model, "repeat": sp["repeat"], "fold": sp["fold"], **m})
                subj["model"], subj["repeat"], subj["fold"] = model, sp["repeat"], sp["fold"]
                preds.append(subj)
        print(f"done repeat {sp['repeat']} fold {sp['fold']}", flush=True)
    pd.concat(preds).to_csv(out / "diag_subject_predictions.csv", index=False)
    print("\n=== PART 2: richer features, subject-wise (frozen splits) ===")
    summarize(rows, out / "diag_results.csv")
    print("\nNow run:  python pooled_eval.py --results_dir", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--notch_hz", type=float, default=60.0)   # match build_graph_dataset
    ap.add_argument("--win_sec", type=float, default=10.0)    # match build_graph_dataset
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = load_arrays(args.graph_dir)
    leaky_check(d, args.seed, out)

    cache = Path(args.graph_dir) / "diag_features.npz"
    if cache.exists():
        z = np.load(cache)
        E, A, C, sids, y = z["E"], z["A"], z["C"], z["sids"], z["y"]
    else:
        (E, A, C), sids, y = build_features(args.npy_dir, args.graph_dir, args.notch_hz, args.win_sec)
        np.savez(cache, E=E, A=A, C=C, sids=sids, y=y)
    assert len(sids) == len(d["subject_id"]) and (sids == d["subject_id"]).all(), \
        "windows.jsonl and arrays.npz are out of step; rebuild data/graphs"

    iu = np.triu_indices(d["P"].shape[1], 1)
    P_pairs = d["P"][:, iu[0], iu[1], :].reshape(len(y), -1)
    feature_sets = {"P-pairs": P_pairs, "elec-power": E, "asym+ratios": A, "region-coherence": C}
    print({k: v.shape[1] for k, v in feature_sets.items()}, "features per window")
    subject_wise(feature_sets, sids, y, load_splits(args.splits), args.seed, out)


if __name__ == "__main__":
    main()