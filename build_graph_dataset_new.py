import argparse
import json
from pathlib import Path

import igraph as ig
import mne
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.sparse import csr_matrix
from scipy.spatial.distance import jensenshannon
from ts2vg import NaturalVG

FS = 250
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 30), "gamma": (30, 45)}
REGIONS = ["frontal", "central", "temporal", "parietal", "occipital"]
LANDMARKS = {
    "frontal": ["Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8"],
    "central": ["Cz", "C3", "C4"],
    "temporal": ["T7", "T8", "P7", "P8"],
    "parietal": ["Pz", "P3", "P4"],
    "occipital": ["O1", "O2", "Oz"],
}
OUTER_RING_MARGIN = 0.15


# electrode selection
def _unit_sphere(ch_pos: dict) -> dict:
    P = np.array(list(ch_pos.values()))
    A = np.c_[2 * P, np.ones(len(P))]
    centre = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
    U = P - centre
    return dict(zip(ch_pos, U / np.linalg.norm(U, axis=1, keepdims=True)))


def electrode_regions() -> pd.DataFrame:
    gsn = _unit_sphere(mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"])
    names = mne.channels.get_builtin_montages()
    std_name = "colin27_1020" if "colin27_1020" in names else "standard_1020"  # renamed in MNE 1.13
    std = _unit_sphere(mne.channels.make_standard_montage(std_name).get_positions()["ch_pos"])
    sites = [(s, r) for r, ss in LANDMARKS.items() for s in ss]
    site_vecs = np.array([std[s] for s, _ in sites])
    z_floor = min(std[s][2] for s, _ in sites) - OUTER_RING_MARGIN
    rows = []
    for idx, (name, v) in enumerate(gsn.items()):  # order E1..E128, Cz = data row order
        i = int(np.argmax(site_vecs @ v))
        kept = bool(v[2] >= z_floor)
        rows.append({"row": idx, "electrode": name, "region": sites[i][1] if kept else "excluded",
                     "nearest_1020_site": sites[i][0],
                     "angle_deg": round(float(np.degrees(np.arccos(np.clip(site_vecs[i] @ v, -1, 1)))), 1),
                     "x": v[0], "y": v[1], "z": v[2], "kept": kept})
    return pd.DataFrame(rows)


def save_region_map(df: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df[["electrode", "region", "nearest_1020_site", "angle_deg", "kept"]].to_csv(
        out / "electrode_regions.csv", index=False)
    # azimuthal projection (top view, nose up)
    theta = np.arccos(np.clip(df.z, -1, 1))
    phi = np.arctan2(df.y, df.x)
    X, Y = theta * np.cos(phi), theta * np.sin(phi)
    colors = {"frontal": "#2a78d6", "central": "#1a9e5a", "temporal": "#e08a00",
              "parietal": "#8e44ad", "occipital": "#d0343a", "excluded": "#bbbbbb"}
    fig, ax = plt.subplots(figsize=(7, 7))
    for r, c in colors.items():
        m = df.region == r
        ax.scatter(X[m], Y[m], c=c, s=140, label=f"{r} ({m.sum()})", edgecolors="white")
    for xi, yi, n in zip(X, Y, df.electrode):
        ax.text(xi, yi, n.replace("E", ""), ha="center", va="center", fontsize=6, color="white")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("HydroCel-129 electrodes by region (top view, nose up)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9, frameon=False)
    fig.savefig(out / "electrode_regions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- subject balancing
def balance_subjects(labels: pd.DataFrame, seed: int, out: Path) -> pd.DataFrame:
    n1, n0 = int((labels.label == 1).sum()), int((labels.label == 0).sum())
    if n1 == n0:
        return labels
    big = 0 if n0 > n1 else 1
    dropped = labels[labels.label == big].sample(n=abs(n0 - n1), random_state=seed)
    dropped.to_csv(out / "dropped_subjects.csv", index=False)
    kept = labels.drop(dropped.index).reset_index(drop=True)
    print(f"Balancing: dropped {len(dropped)} {'HC' if big == 0 else 'MDD'} subjects "
          f"(seed {seed}): {list(dropped.subject_id)}")
    print(f"Now {int((kept.label == 1).sum())} MDD vs {int((kept.label == 0).sum())} HC")
    return kept


# ---------------------------------------------------------------- preprocessing
def preprocess(data: np.ndarray, kept_rows: np.ndarray, notch_hz: float) -> np.ndarray:
    data = data[kept_rows].astype(np.float64)
    data = mne.filter.filter_data(data, FS, 0.5, 45.0, verbose=False)
    data = mne.filter.notch_filter(data, FS, notch_hz, verbose=False)
    data = data - data.mean(axis=0, keepdims=True)  # average reference over kept electrodes
    return data


def bandpass(x, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def clean_window(seg: np.ndarray, regs: np.ndarray, thr: float, min_frac: float):
    """seg: (n_kept_electrodes, T), already filtered + average-referenced.
    Returns (re-referenced seg, good-electrode mask), or None if the window must be rejected."""
    good = np.abs(seg).max(axis=1) <= thr
    if not good.any():
        return None
    seg = seg - seg[good].mean(axis=0, keepdims=True)   # re-reference on clean electrodes only
    good = np.abs(seg).max(axis=1) <= thr
    if not good.any():
        return None
    for r in REGIONS:
        if good[regs == r].mean() < min_frac:
            return None
    return seg, good


# ---------------------------------------------------------------- visibility graph
# A 10 s window gives a 2,500-node graph, so all-pairs shortest paths (needed for diameter
# and global efficiency) dominate run time. Numba does both in one parallel BFS pass,
# about 3x faster than igraph; igraph is the fallback if numba isn't installed.
try:
    import numba as nb

    @nb.njit(parallel=True, cache=True)
    def _bfs_eff_diam(indptr, indices, n):
        inv = np.zeros(n)
        ecc = np.zeros(n, np.int64)
        for s in nb.prange(n):
            dist = np.full(n, -1, np.int64)
            q = np.empty(n, np.int64)
            dist[s] = 0; q[0] = s; head = 0; tail = 1; acc = 0.0
            while head < tail:
                u = q[head]; head += 1
                for k in range(indptr[u], indptr[u + 1]):
                    v = indices[k]
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1; q[tail] = v; tail += 1; acc += 1.0 / dist[v]
            inv[s] = acc
            ecc[s] = dist[q[tail - 1]]
        return inv.sum() / (n * (n - 1)), ecc.max()

    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


def vg_metrics(sig: np.ndarray):
    vg = NaturalVG()
    vg.build(sig)
    E = np.asarray(vg.edges, dtype=np.int64)
    n, m = len(sig), len(E)
    deg = np.bincount(E.ravel(), minlength=n)
    if HAVE_NUMBA:
        A = csr_matrix((np.ones(m), (E[:, 0], E[:, 1])), shape=(n, n))
        A = (A + A.T).tocsr()
        eff, diam = _bfs_eff_diam(A.indptr.astype(np.int64), A.indices.astype(np.int64), n)
    else:
        g = ig.Graph(n=n, edges=E.tolist())
        eff, diam = float(np.mean(g.harmonic_centrality(normalized=True))), g.diameter()
    p = np.bincount(deg) / n
    p = p[p > 0]
    return {
        "avg_degree": 2 * m / n,
        "density": 2 * m / (n * (n - 1)),
        "diameter": float(diam),
        "entropy": float(-(p * np.log2(p)).sum()),
        "efficiency": float(eff),
    }, deg


def degree_hist(deg, max_deg):
    h = np.bincount(np.minimum(deg, max_deg), minlength=max_deg + 1).astype(float)
    return h / h.sum()


# ---------------------------------------------------------------- per window
def process_window(win: np.ndarray, groups: dict):
    node_names, feats, texts, degs, envs, psd = [], [], [], [], [], []
    for region in REGIONS:
        reg_sig = win[groups[region]].mean(axis=0)
        f, pxx = welch(reg_sig, FS, nperseg=4 * FS)  # 0.25 Hz bins, enough for 0.5 Hz delta edge
        broad = (f >= 0.5) & (f <= 45)
        total = trapezoid(pxx[broad], f[broad])
        for band, (lo, hi) in BANDS.items():
            sel = (f >= lo) & (f < hi)
            bp = trapezoid(pxx[sel], f[sel])
            bp_db, rel = 10 * np.log10(bp + 1e-12), bp / (total + 1e-12)
            sig = bandpass(reg_sig, lo, hi)
            m, deg = vg_metrics(sig)
            node_names.append(f"{region}_{band}")
            feats.append([bp_db, rel, m["avg_degree"], m["density"], m["diameter"],
                          m["entropy"], m["efficiency"]])
            psd.append([bp_db, rel])
            degs.append(deg)
            envs.append(np.abs(hilbert(sig)))
            texts.append(
                f"{region.capitalize()} {band}: power {bp_db:.1f} dB, relative {rel:.2f}; "
                f"visibility graph degree {m['avg_degree']:.1f}, density {m['density']:.4f}, "
                f"diameter {m['diameter']:.0f}, entropy {m['entropy']:.2f}, "
                f"efficiency {m['efficiency']:.3f}."
            )
    N = len(node_names)
    max_deg = max(int(d.max()) for d in degs)
    hists = [degree_hist(d, max_deg) for d in degs]
    P = np.zeros((N, N, 3), dtype=np.float32)
    env_corr = np.corrcoef(np.stack(envs))
    deg_corr = np.corrcoef(np.stack(degs))
    for u in range(N):
        for v in range(u + 1, N):
            P[u, v] = P[v, u] = [jensenshannon(hists[u], hists[v], base=2),
                                 deg_corr[u, v], env_corr[u, v]]
    return node_names, np.array(feats, np.float32), texts, P, np.array(psd, np.float32)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--win_sec", type=float, default=10.0)
    ap.add_argument("--max_windows", type=int, default=-1, help="per subject; -1 = all")
    ap.add_argument("--notch_hz", type=float, default=60.0)
    ap.add_argument("--reject_uv", type=float, default=200.0,
                    help="an electrode is 'bad' in a window if its peak |amplitude| exceeds this (uV)")
    ap.add_argument("--min_region_frac", type=float, default=0.5,
                    help="reject a window if any region keeps less than this fraction of good electrodes")
    ap.add_argument("--min_windows", type=int, default=10,
                    help="exclude subjects with fewer usable windows than this")
    ap.add_argument("--seed", type=int, default=42, help="seed for balancing the classes")
    ap.add_argument("--no_balance", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    regions_df = electrode_regions()
    save_region_map(regions_df, out)
    kept_df = regions_df[regions_df.kept].reset_index(drop=True)
    kept_rows = kept_df.row.to_numpy()
    regs = kept_df.region.to_numpy()
    groups = {r: kept_df.index[kept_df.region == r].tolist() for r in REGIONS}  # index into kept rows
    print("Electrodes per region:", {r: len(v) for r, v in groups.items()},
          f"| excluded: {(~regions_df.kept).sum()}")

    labels = pd.read_csv(args.labels, dtype={"subject_id": str})
    win_len = int(args.win_sec * FS)

    # ---- pass 1: artifact screening (cheap: no graphs)
    print("Screening windows for artifacts ...")
    usable = {}
    for sid in labels.subject_id:
        data = preprocess(np.load(Path(args.npy_dir) / f"{sid}.npy"), kept_rows, args.notch_hz)
        n_win = data.shape[1] // win_len
        usable[sid] = [w for w in range(n_win)
                       if clean_window(data[:, w * win_len:(w + 1) * win_len], regs,
                                       args.reject_uv, args.min_region_frac) is not None]
        print(f"  {sid}: {len(usable[sid])}/{n_win} windows usable")
    labels["n_usable"] = labels.subject_id.map(lambda s: len(usable[s]))
    excluded = labels[labels.n_usable < args.min_windows]
    excluded.to_csv(out / "excluded_subjects.csv", index=False)
    labels = labels[labels.n_usable >= args.min_windows].reset_index(drop=True)
    print(f"Excluded {len(excluded)} subjects with < {args.min_windows} usable windows: "
          f"{list(excluded.subject_id)}")
    print(f"Remaining: {int((labels.label == 1).sum())} MDD, {int((labels.label == 0).sum())} HC")
    if not args.no_balance:
        labels = balance_subjects(labels, args.seed, out)

    # ---- pass 2: build graphs
    X, Ps, PSD, sids, ys = [], [], [], [], []
    names = None
    with open(out / "windows.jsonl", "w") as fj:
        for _, row in labels.iterrows():
            sid, y = row["subject_id"], int(row["label"])
            data = preprocess(np.load(Path(args.npy_dir) / f"{sid}.npy"), kept_rows, args.notch_hz)
            wins = usable[sid]
            if args.max_windows > 0:
                wins = wins[:args.max_windows]
            for w in wins:
                seg, good = clean_window(data[:, w * win_len:(w + 1) * win_len], regs,
                                         args.reject_uv, args.min_region_frac)
                groups_w = {r: [i for i in groups[r] if good[i]] for r in REGIONS}
                names, feats, texts, P, psd = process_window(seg, groups_w)
                fj.write(json.dumps({"subject_id": sid, "label": y, "window": w,
                                     "bad_electrodes": np.where(~good)[0].tolist(),
                                     "node_names": names, "node_texts": texts}) + "\n")
                X.append(feats); Ps.append(P); PSD.append(psd); sids.append(sid); ys.append(y)
            print(f"{sid} (label {y}): built {len(wins)} windows")

    np.savez_compressed(out / "arrays.npz", X_nodes=np.stack(X), P=np.stack(Ps),
                        psd_only=np.stack(PSD), subject_id=np.array(sids), label=np.array(ys),
                        node_names=np.array(names))
    print(f"Saved {len(ys)} windows from {len(set(sids))} subjects to {out}")


if __name__ == "__main__":
    main()
