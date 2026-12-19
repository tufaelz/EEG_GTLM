import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def auroc_rank(y, p):
    r = rankdata(p)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--n_perm", type=int, default=5000)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    files = sorted(Path(args.results_dir).glob("*_subject_predictions.csv"))
    df = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in files], ignore_index=True)
    models = list(df.model.unique())

    rows = []
    for m in models:
        g = df[df.model == m]
        per_repeat = [roc_auc_score(gr.y, gr.p) for _, gr in g.groupby("repeat")]
        s = g.groupby("sid").agg(y=("y", "first"), p=("p", "mean"))
        y, p = s.y.to_numpy().astype(int), s.p.to_numpy()
        obs = auroc_rank(y, p)

        boots = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(y):
                boots.append(auroc_rank(y[i], p[i]))
        null = np.array([auroc_rank(rng.permutation(y), p) for _ in range(args.n_perm)])
        pval = (1 + (null >= obs).sum()) / (1 + args.n_perm)
        rows.append({"model": m, "n_subjects": len(y),
                     "pooled_auroc_per_repeat": round(float(np.mean(per_repeat)), 3),
                     "auroc_avg_pred": round(obs, 3),
                     "ci95_low": round(float(np.percentile(boots, 2.5)), 3),
                     "ci95_high": round(float(np.percentile(boots, 97.5)), 3),
                     "perm_p": round(pval, 4),
                     "p_bonferroni": round(min(1.0, pval * len(models)), 4)})

    out = pd.DataFrame(rows).sort_values("auroc_avg_pred", ascending=False)
    out.to_csv(Path(args.results_dir) / "pooled_eval.csv", index=False)
    print(out.to_string(index=False))
    print(f"\n{len(models)} models compared. p_bonferroni corrects for having tried that many; "
          f"a model is only convincingly above chance if its p_bonferroni is small AND its CI "
          f"excludes 0.5.")


if __name__ == "__main__":
    main()