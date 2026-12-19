import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import load_arrays, load_splits, subject_metrics, summarize, window_mask


class DenseGCN(nn.Module):
    def __init__(self, d_in, d_h=32, dropout=0.3):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d_in, d_h), nn.Linear(d_h, d_h)
        self.out, self.drop = nn.Linear(d_h, 1), nn.Dropout(dropout)

    def forward(self, x, P):
        A = P[..., 2].abs() + torch.eye(x.shape[1], device=x.device)
        dinv = A.sum(-1).rsqrt()
        A = dinv.unsqueeze(-1) * A * dinv.unsqueeze(-2)
        h = self.drop(F.relu(A @ self.l1(x)))
        h = self.drop(F.relu(A @ self.l2(h)))
        return self.out(h.mean(1)).squeeze(-1)


class DenseGATLayer(nn.Module):
    def __init__(self, d_in, d_out, heads=4, d_edge=3):
        super().__init__()
        self.h, self.dk = heads, d_out // heads
        self.qkv = nn.Linear(d_in, 3 * d_out)
        self.edge = nn.Linear(d_edge, heads)  # edge features -> per-head attention bias
        self.proj = nn.Linear(d_out, d_out)

    def forward(self, x, P):
        B, N, _ = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / self.dk ** 0.5 + self.edge(P).permute(0, 3, 1, 2)
        h = (logits.softmax(-1) @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj(h)


class DenseGAT(nn.Module):
    def __init__(self, d_in, d_h=32, heads=4, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(d_in, d_h)
        self.g1, self.g2 = DenseGATLayer(d_h, d_h, heads), DenseGATLayer(d_h, d_h, heads)
        self.n1, self.n2 = nn.LayerNorm(d_h), nn.LayerNorm(d_h)
        self.out, self.drop = nn.Linear(d_h, 1), nn.Dropout(dropout)

    def forward(self, x, P):
        h = self.inp(x)
        h = self.n1(h + self.drop(F.elu(self.g1(h, P))))
        h = self.n2(h + self.drop(F.elu(self.g2(h, P))))
        return self.out(h.mean(1)).squeeze(-1)


def train_one(model_cls, X, P, y, tr, va, te, device, epochs=150, patience=20, seed=0):
    torch.manual_seed(seed)
    mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
    sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    Pt = torch.tensor(np.nan_to_num(P), dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    tr_i, va_i, te_i = (torch.tensor(np.where(m)[0], device=device) for m in (tr, va, te))

    model = model_cls(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for b in tr_i[torch.randperm(len(tr_i), device=device)].split(64):
            loss = F.binary_cross_entropy_with_logits(model(Xn[b], Pt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(model(Xn[va_i], Pt[va_i]), yt[va_i]).item()
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(Xn[te_i], Pt[te_i])).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d = load_arrays(args.graph_dir)
    sids, y = d["subject_id"], d["label"]
    X, P = np.nan_to_num(d["X_nodes"]), d["P"]

    rows, preds = [], []
    for sp in load_splits(args.splits)["splits"]:
        tr, va, te = (window_mask(sids, sp[k]) for k in ("train", "val", "test"))
        for name, cls in (("GCN-2layer", DenseGCN), ("GAT-2layer", DenseGAT)):
            p = train_one(cls, X, P, y, tr, va, te, device, seed=args.seed)
            m, subj = subject_metrics(sids[te], y[te], p)
            rows.append({"model": name, "repeat": sp["repeat"], "fold": sp["fold"], **m})
            subj["model"], subj["repeat"], subj["fold"] = name, sp["repeat"], sp["fold"]
            preds.append(subj)
        print(f"done repeat {sp['repeat']} fold {sp['fold']}")

    pd.concat(preds).to_csv(out / "gnn_subject_predictions.csv", index=False)
    summarize(rows, out / "gnn_results.csv")


if __name__ == "__main__":
    main()
