import argparse, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--repeats", type=int, nargs="*", default=None, help="default: repeats that both models have")
ap.add_argument("--n_boot", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

df = pd.concat([pd.read_csv(f) for d in args.dirs for f in glob.glob(f"{d}/*_subject_predictions.csv")])
def table(m):
    g = df[df.model == m]
    if g.empty: raise SystemExit(f"model not found: {m}\navailable: {sorted(df.model.unique())}")
    return g
ga, gb = table(args.a), table(args.b)
reps = sorted(set(ga.repeat) & set(gb.repeat)) if args.repeats is None else args.repeats
subs = sorted(set(ga.sid) & set(gb.sid))
def mats(g):
    P = np.full((len(reps), len(subs)), np.nan); y = np.zeros(len(subs), int)
    for i, r in enumerate(reps):
        h = g[g.repeat == r].drop_duplicates("sid").set_index("sid").reindex(subs)
        P[i], y = h.p.values, h.y.values.astype(int)
    return P, y
Pa, y = mats(ga); Pb, _ = mats(gb)
assert not np.isnan(Pa).any() and not np.isnan(Pb).any(), "some subjects are missing in one model's predictions"
def auc(P, idx):
    yy = y[idx]
    return np.nan if yy.min() == yy.max() else np.mean([roc_auc_score(yy, P[i, idx]) for i in range(len(reps))])
rng = np.random.default_rng(args.seed)
obs = auc(Pa, np.arange(len(subs))) - auc(Pb, np.arange(len(subs)))
d = []
for _ in range(args.n_boot):
    idx = rng.integers(0, len(subs), len(subs))
    a, b = auc(Pa, idx), auc(Pb, idx)
    if not np.isnan(a) and not np.isnan(b): d.append(a - b)
d = np.array(d)
p = 2 * min((d <= 0).mean(), (d >= 0).mean())
print(f"subjects: {len(subs)} | repeats used: {reps}")
print(f"  {args.a}: pooled AUROC {auc(Pa, np.arange(len(subs))):.3f}")
print(f"  {args.b}: pooled AUROC {auc(Pb, np.arange(len(subs))):.3f}")
print(f"  difference (a - b): {obs:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  bootstrap p ~ {max(p, 1/args.n_boot):.3f}")