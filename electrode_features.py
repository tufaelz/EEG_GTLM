import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

import build_graph_dataset as bgd
from baselines_classical import make_models
from common import load_splits, subject_metrics, summarize, window_mask


def electrode_band_features(seg, bands):
    """seg (n_elec, T) -> (n_elec, n_bands, 2): [absolute dB, relative power]."""
    f, pxx = welch(seg, bgd.FS, nperseg=4 * bgd.FS, axis=-1)
    broad = (f >= bgd.MIN_HZ) & (f <= bgd.MAX_HZ)
    total = trapezoid(pxx[:, broad], f[broad], axis=-1)
    out = np.zeros((seg.shape[0], len(bands), 2), np.float32)
    for j, (lo, hi) in enumerate(bands.values()):
        sel = (f >= lo) & (f < hi)
        bp = trapezoid(pxx[:, sel], f[sel], axis=-1)
        out[:, j, 0] = 10 * np.log10(bp + 1e-12)
        out[:, j, 1] = bp / (total + 1e-12)
    return out


def build(args, cache):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["F"], z["subject_id"], z["label"], list(z["electrodes"]), list(z["bands"])
    bgd.MIN_HZ, bgd.MAX_HZ = args.min_hz, args.max_hz
    bands = bgd.restrict_bands(args.min_hz, args.max_hz)
    reg = bgd.electrode_regions(args.montage)
    kept = reg[reg.kept].reset_index(drop=True)
    kept_rows, regs = kept.row.to_numpy(), kept.region.to_numpy()
    win_len = int(args.win_sec * bgd.FS)
    by_sub = {}
    with open(Path(args.graph_dir) / "windows.jsonl") as f:
        for line in f:
            r = json.loads(line)
            by_sub.setdefault((r["subject_id"], r["label"]), []).append(r["window"])
    F, sids, ys = [], [], []
    for (sid, y), wins in by_sub.items():
        data = bgd.preprocess(np.load(Path(args.npy_dir) / f"{sid}.npy"), kept_rows, args.notch_hz)
        for w in wins:
            res = bgd.clean_window(data[:, w * win_len:(w + 1) * win_len], regs, args.reject_uv, args.min_region_frac)
            assert res is not None, f"window {w} of {sid} fails the artifact rule: use the same settings as the graph build"
            seg, good = res
            feats = electrode_band_features(seg, bands)
            for r in np.unique(regs):                      # bad electrodes: use the region's good-electrode mean
                m = regs == r
                if (~good[m]).any():
                    feats[m & ~good] = feats[m & good].mean(axis=0)
            F.append(feats); sids.append(sid); ys.append(y)
        print(f"  {sid}: {len(wins)} windows")
    F = np.stack(F)
    np.savez_compressed(cache, F=F, subject_id=np.array(sids), label=np.array(ys),
                        electrodes=np.array(kept.electrode), bands=np.array(list(bands)))
    return F, np.array(sids), np.array(ys), list(kept.electrode), list(bands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--montage", choices=bgd.MONTAGES, default="1020-19")
    ap.add_argument("--win_sec", type=float, default=10.0)
    ap.add_argument("--min_hz", type=float, default=0.5)
    ap.add_argument("--max_hz", type=float, default=45.0)
    ap.add_argument("--notch_hz", type=float, default=60.0)
    ap.add_argument("--reject_uv", type=float, default=200.0)
    ap.add_argument("--min_region_frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    F, sids, y, elecs, bands = build(args, Path(args.graph_dir) / "electrode_features.npz")
    print(f"{len(y)} windows, {len(set(sids))} subjects, {len(elecs)} electrodes x {len(bands)} bands {bands}")
    ab, rel = F[..., 0], F[..., 1]
    gi = ab - ab.reshape(len(y), -1).mean(1)[:, None, None]
    flat = lambda *a: np.nan_to_num(np.concatenate([x.reshape(len(y), -1) for x in a], 1))
    feats = {"elec-power": flat(ab, rel), "elec-gain-inv": flat(gi, rel), "elec-rel-only": flat(rel)}

    rows, preds = [], []
    for sp in load_splits(args.splits)["splits"]:
        tr = window_mask(sids, sp["train"] + sp["val"]); te = window_mask(sids, sp["test"])
        for fname, X in feats.items():
            for mname, build_model in make_models(args.seed).items():
                clf = build_model().fit(X[tr], y[tr])
                m, subj = subject_metrics(sids[te], y[te], clf.predict_proba(X[te])[:, 1])
                model = f"{mname} [{fname}]"
                rows.append({"model": model, "repeat": sp["repeat"], "fold": sp["fold"], **m})
                subj["model"], subj["repeat"], subj["fold"] = model, sp["repeat"], sp["fold"]
                preds.append(subj)
        print(f"done repeat {sp['repeat']} fold {sp['fold']}")
    pd.concat(preds).to_csv(out / "electrode_subject_predictions.csv", index=False)
    summarize(rows, out / "electrode_results.csv")


if __name__ == "__main__":
    main()