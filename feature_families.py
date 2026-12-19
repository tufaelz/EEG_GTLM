import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import build_graph_dataset as bgd
from common import load_splits, subject_metrics, summarize, window_mask


def spectral_features(seg, edges, bands):
    f, pxx = welch(seg, bgd.FS, nperseg=4 * bgd.FS, axis=-1)
    broad = (f >= bgd.MIN_HZ) & (f <= bgd.MAX_HZ)
    total = trapezoid(pxx[:, broad], f[broad], axis=-1)
    fine = np.zeros((seg.shape[0], len(edges) - 1, 2), np.float32)
    for j in range(len(edges) - 1):
        sel = (f >= edges[j]) & (f < edges[j + 1] + (1e-9 if j == len(edges) - 2 else 0))
        bp = trapezoid(pxx[:, sel], f[sel], axis=-1)
        fine[:, j, 0] = 10 * np.log10(bp + 1e-12)
        fine[:, j, 1] = bp / (total + 1e-12)
    return fine


def connectivity(seg, bands, seg_len=2 * bgd.FS):
    """coherence and imaginary coherence per band; 2 s Hann segments, 50% overlap."""
    n, T = seg.shape
    step = seg_len // 2
    starts = range(0, T - seg_len + 1, step)
    w = np.hanning(seg_len)
    X = np.stack([np.fft.rfft(seg[:, s:s + seg_len] * w, axis=-1) for s in starts])     # (S, n, nf)
    f = np.fft.rfftfreq(seg_len, 1 / bgd.FS)
    C = np.einsum("sif,sjf->ijf", X, X.conj()) / X.shape[0]                              # (n, n, nf)
    d = np.real(np.einsum("iif->if", C))
    coh = np.zeros((len(bands), n, n), np.float32)
    icoh = np.zeros((len(bands), n, n), np.float32)
    for b, (lo, hi) in enumerate(bands.values()):
        sel = (f >= lo) & (f < hi)
        Cb, db = C[..., sel], d[:, sel]
        num = np.abs(Cb.mean(-1))                           # coherency averaged over the band
        den = np.sqrt(db.mean(-1)[:, None] * db.mean(-1)[None, :]) + 1e-20
        coh[b] = (num / den) ** 2
        icoh[b] = np.abs(np.imag(Cb.mean(-1))) / den
    return coh, icoh


def build(args, cache):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    bgd.MIN_HZ, bgd.MAX_HZ = args.min_hz, args.max_hz
    bands = bgd.restrict_bands(args.min_hz, args.max_hz)
    edges = np.arange(np.ceil(args.min_hz), np.floor(args.max_hz) + 1)
    reg = bgd.electrode_regions(args.montage)
    kept = reg[reg.kept].reset_index(drop=True)
    kept_rows, regs = kept.row.to_numpy(), kept.region.to_numpy()
    win_len = int(args.win_sec * bgd.FS)
    by_sub = {}
    with open(Path(args.graph_dir) / "windows.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            by_sub.setdefault((r["subject_id"], r["label"]), []).append(r["window"])
    SP, CO, IC, S, Y = [], [], [], [], []
    iu = np.triu_indices(len(kept), 1)
    for (sid, y), wins in by_sub.items():
        data = bgd.preprocess(np.load(Path(args.npy_dir) / f"{sid}.npy"), kept_rows, args.notch_hz)
        for w in wins:
            res = bgd.clean_window(data[:, w * win_len:(w + 1) * win_len], regs, args.reject_uv, args.min_region_frac)
            assert res is not None, "use the same settings as the graph build"
            seg, good = res
            fine = spectral_features(seg, edges, bands)
            coh, icoh = connectivity(seg, bands)
            for r in np.unique(regs):               # bad electrodes: borrow the region's good-electrode mean
                m = regs == r
                if (~good[m]).any():
                    fine[m & ~good] = fine[m & good].mean(axis=0)
                    for M in (coh, icoh):
                        M[:, m & ~good, :] = M[:, m & good, :].mean(axis=1, keepdims=True)
                        M[:, :, m & ~good] = M[:, :, m & good].mean(axis=2, keepdims=True)
            SP.append(fine); CO.append(coh[:, iu[0], iu[1]]); IC.append(icoh[:, iu[0], iu[1]])
            S.append(sid); Y.append(y)
        print(f"  {sid}: {len(wins)} windows")
    out = dict(spec=np.stack(SP), coh=np.stack(CO), icoh=np.stack(IC), subject_id=np.array(S), label=np.array(Y),
               electrodes=np.array(kept.electrode), bands=np.array(list(bands)), edges=edges)
    np.savez_compressed(cache, **out)
    return out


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

    d = build(args, Path(args.graph_dir) / "feature_families.npz")
    sids, y = d["subject_id"], d["label"].astype(int)
    n = len(y)
    spec = d["spec"].copy()
    spec[..., 0] -= spec[..., 0].reshape(n, -1).mean(1)[:, None, None]       # gain-invariant dB
    spec, coh, icoh = spec.reshape(n, -1), d["coh"].reshape(n, -1), d["icoh"].reshape(n, -1)
    print(f"{n} windows, {len(set(sids))} subjects | spec-fine {spec.shape[1]} | coh {coh.shape[1]} | icoh {icoh.shape[1]}")
    feats = {"spec-fine": spec, "coh": coh, "icoh": icoh, "spec-fine+icoh": np.concatenate([spec, icoh], 1)}
    feats = {k: np.nan_to_num(v) for k, v in feats.items()}

    rows, preds = [], []
    for sp in load_splits(args.splits)["splits"]:
        tr = window_mask(sids, sp["train"] + sp["val"]); te = window_mask(sids, sp["test"])
        for fname, X in feats.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, random_state=args.seed))
            clf.fit(X[tr], y[tr])
            m, subj = subject_metrics(sids[te], y[te], clf.predict_proba(X[te])[:, 1])
            model = f"LogReg [{fname}]"
            rows.append({"model": model, "repeat": sp["repeat"], "fold": sp["fold"], **m})
            subj["model"], subj["repeat"], subj["fold"] = model, sp["repeat"], sp["fold"]
            preds.append(subj)
        print(f"done repeat {sp['repeat']} fold {sp['fold']}")
    pd.concat(preds).to_csv(out / "families_subject_predictions.csv", index=False)
    summarize(rows, out / "families_results.csv")


if __name__ == "__main__":
    main()