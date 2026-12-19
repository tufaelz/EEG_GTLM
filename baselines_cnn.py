import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

import build_graph_dataset as bgd
from common import load_splits, subject_metrics, summarize

FS_OUT = 125


# models
class EEGNet(nn.Module):
    def __init__(self, n_ch, n_t, F1=8, D=2, F2=16, k1=62, p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(p),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2),
            nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p), nn.Flatten())
        self.fc = nn.Linear(self._n_out(n_ch, n_t), 1)

    def _n_out(self, c, t):
        with torch.no_grad():
            return self.net(torch.zeros(1, 1, c, t)).shape[1]

    def forward(self, x):
        return self.fc(self.net(x.unsqueeze(1))).squeeze(-1)


class ShallowConvNet(nn.Module):
    def __init__(self, n_ch, n_t, F=40, k=13, pool=38, stride=8, p=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, F, (1, k))
        self.spatial = nn.Conv2d(F, F, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(F)
        self.pool = nn.AvgPool2d((1, pool), (1, stride))
        self.drop = nn.Dropout(p)
        with torch.no_grad():
            n = self._feat(torch.zeros(1, n_ch, n_t)).shape[1]
        self.fc = nn.Linear(n, 1)

    def _feat(self, x):
        x = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        x = torch.log(torch.clamp(self.pool(x * x), min=1e-6))
        return self.drop(x).flatten(1)

    def forward(self, x):
        return self.fc(self._feat(x)).squeeze(-1)


class DeepConvNet(nn.Module):
    def __init__(self, n_ch, n_t, k=5, p=0.5):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, (1, k), bias=False), nn.BatchNorm2d(cout), nn.ELU(),
                    nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(p)]
        self.net = nn.Sequential(
            nn.Conv2d(1, 25, (1, k)), nn.Conv2d(25, 25, (n_ch, 1), bias=False),
            nn.BatchNorm2d(25), nn.ELU(), nn.MaxPool2d((1, 3), (1, 3)), nn.Dropout(p),
            *block(25, 50), *block(50, 100), *block(100, 200), nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.fc = nn.Linear(n, 1)

    def forward(self, x):
        return self.fc(self.net(x.unsqueeze(1))).squeeze(-1)


class _ResBlock(nn.Module):
    """Hannun et al. pre-activation block: BN-ReLU-Drop-Conv-BN-ReLU-Drop-Conv (+ shortcut)."""
    def __init__(self, cin, cout, stride, k=16, p=0.2, first=False):
        super().__init__()
        self.first = first
        self.bn1, self.bn2 = nn.BatchNorm1d(cin), nn.BatchNorm1d(cout)
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2 - 1 if stride > 1 else "same")
        self.c2 = nn.Conv1d(cout, cout, k, padding="same")
        self.drop = nn.Dropout(p)
        self.pool = nn.MaxPool1d(stride, ceil_mode=True) if stride > 1 else nn.Identity()
        self.cin, self.cout = cin, cout

    def forward(self, x):
        sc = self.pool(x)
        if self.cout != self.cin:
            sc = F.pad(sc, (0, 0, 0, self.cout - self.cin))  # zero-pad channels, as in the paper
        h = x if self.first else self.drop(F.relu(self.bn1(x)))
        h = self.c1(h)
        h = self.c2(self.drop(F.relu(self.bn2(h))))
        L = min(h.shape[-1], sc.shape[-1])
        return h[..., :L] + sc[..., :L]


class StanfordResNet(nn.Module):
    """34-layer 1-D ResNet (Hannun et al. 2019): stem conv + 16 residual blocks (2 convs each)
    + final layer. Filters start at 32 and double every 4 blocks; every other block halves time.
    The original outputs one label per 256 samples; here global average pooling gives one
    label per window."""
    def __init__(self, n_ch, n_t, base=32, k=16, p=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_ch, base, k, padding="same"),
                                  nn.BatchNorm1d(base), nn.ReLU())
        blocks, cin = [], base
        for i in range(16):
            cout = base * 2 ** (i // 4)
            blocks.append(_ResBlock(cin, cout, stride=2 if i % 2 == 1 else 1, k=k, p=p, first=(i == 0)))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.BatchNorm1d(cin), nn.ReLU())
        self.fc = nn.Linear(cin, 1)

    def forward(self, x):
        h = self.head(self.blocks(self.stem(x)))
        return self.fc(h.mean(-1)).squeeze(-1)


MODELS = {"EEGNet": EEGNet, "ShallowConvNet": ShallowConvNet,
          "DeepConvNet": DeepConvNet, "StanfordResNet": StanfordResNet}


# data
def build_raw_windows(npy_dir, graph_dir, win_sec, notch_hz, cache, montage="modma128"):
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["subject_id"], z["label"]
    regions = bgd.electrode_regions(montage)
    kept_rows = regions[regions.kept].row.to_numpy()
    regs = regions[regions.kept].region.to_numpy()
    kept = pd.read_json(Path(graph_dir) / "windows.jsonl", lines=True, dtype={"subject_id": str})
    win_len = int(win_sec * bgd.FS)
    X, sids, ys = [], [], []
    for sid, g in kept.groupby("subject_id", sort=False):
        data = bgd.preprocess(np.load(Path(npy_dir) / f"{sid}.npy"), kept_rows, notch_hz)
        for w, y, bad in zip(g.window, g.label, g.bad_electrodes):
            seg = data[:, w * win_len:(w + 1) * win_len].copy()
            good = np.ones(len(seg), bool)
            good[list(bad)] = False
            seg = seg - seg[good].mean(axis=0, keepdims=True)   # same re-reference as the graphs
            for r in set(regs[~good]):                           # replace bad electrodes by the
                m = regs == r                                    # mean of the good ones in their region
                seg[m & ~good] = seg[m & good].mean(axis=0)
            X.append(resample_poly(seg, FS_OUT, bgd.FS, axis=-1).astype(np.float32))
            sids.append(sid); ys.append(int(y))
        print(f"{sid}: {len(g)} windows")
    X, sids, ys = np.stack(X), np.array(sids), np.array(ys)
    np.savez(cache, X=X, subject_id=sids, label=ys)
    print(f"Cached raw windows {X.shape} to {cache}")
    return X, sids, ys


# training
def train_one(name, X, y, tr, va, te, device, epochs=60, patience=10, bs=32, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    mu = X[tr].mean(axis=(0, 2), keepdims=True)        # per-channel stats from TRAIN only
    sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    tr_i, va_i, te_i = (np.where(m)[0] for m in (tr, va, te))

    model = MODELS[name](X.shape[1], X.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    use_amp = device == "cuda"

    def predict(idx):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
            for b in np.array_split(idx, max(1, len(idx) // 64)):
                out.append(model(Xt[b].to(device)).float().cpu())
        return torch.cat(out)

    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for b in np.array_split(np.random.permutation(tr_i), max(1, len(tr_i) // bs)):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(Xt[b].to(device)), yt[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        vl = F.binary_cross_entropy_with_logits(predict(va_i), yt[va_i]).item()
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return torch.sigmoid(predict(te_i)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", required=True)
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--montage", choices=bgd.MONTAGES, default="modma128")  # must match build_graph_dataset
    ap.add_argument("--win_sec", type=float, default=10.0)   # must match build_graph_dataset
    ap.add_argument("--notch_hz", type=float, default=60.0)  # must match build_graph_dataset
    ap.add_argument("--min_hz", type=float, default=0.5)     # must match build_graph_dataset
    ap.add_argument("--max_hz", type=float, default=45.0)    # must match build_graph_dataset
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    bgd.MIN_HZ, bgd.MAX_HZ = args.min_hz, args.max_hz   # same analysis range as the graphs
    print(f"raw windows band-passed to {bgd.MIN_HZ}-{bgd.MAX_HZ} Hz")

    X, sids, y = build_raw_windows(args.npy_dir, args.graph_dir, args.win_sec, args.notch_hz,
                                   Path(args.graph_dir) / "raw_windows_125hz.npz", args.montage)
    for n in args.models:
        print(f"{n}: {sum(p.numel() for p in MODELS[n](X.shape[1], X.shape[2]).parameters()):,} params")

    rows, preds = [], []
    for sp in load_splits(args.splits)["splits"]:
        tr, va, te = (np.isin(sids, sp[k]) for k in ("train", "val", "test"))
        assert not (set(sids[tr]) & set(sids[te])), "subject leakage"
        for name in args.models:
            p = train_one(name, X, y, tr, va, te, device, epochs=args.epochs, seed=args.seed)
            m, subj = subject_metrics(sids[te], y[te], p)
            rows.append({"model": name, "repeat": sp["repeat"], "fold": sp["fold"], **m})
            subj["model"], subj["repeat"], subj["fold"] = name, sp["repeat"], sp["fold"]
            preds.append(subj)
            print(f"repeat {sp['repeat']} fold {sp['fold']} {name}: subj AUROC {m['subj_auroc']:.3f}")

    pd.concat(preds).to_csv(out / "cnn_subject_predictions.csv", index=False)
    summarize(rows, out / "cnn_results.csv")


if __name__ == "__main__":
    main()