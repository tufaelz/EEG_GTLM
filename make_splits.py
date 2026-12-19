import argparse
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from common import load_arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--out", default="splits.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--val_per_class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d = load_arrays(args.graph_dir)
    sids, labels = d["subject_id"], d["label"]
    subjects = np.unique(sids)
    y = np.array([labels[sids == s][0] for s in subjects])
    print(f"{len(subjects)} subjects: {int(y.sum())} MDD, {int((y == 0).sum())} HC, "
          f"{len(sids)} windows")

    splits = []
    for r in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + r)
        rng = np.random.default_rng(args.seed + 1000 + r)
        for k, (tr_idx, te_idx) in enumerate(skf.split(subjects, y)):
            val = []
            for c in (0, 1):
                cand = tr_idx[y[tr_idx] == c]
                val += list(rng.choice(cand, size=args.val_per_class, replace=False))
            train = [i for i in tr_idx if i not in val]
            fold = {
                "repeat": r, "fold": k,
                "train": sorted(subjects[train].tolist()),
                "val": sorted(subjects[val].tolist()),
                "test": sorted(subjects[te_idx].tolist()),
            }
            assert not set(fold["train"]) & set(fold["test"])
            assert not set(fold["val"]) & (set(fold["train"]) | set(fold["test"]))
            splits.append(fold)
            print(f"repeat {r} fold {k}: train {len(train)}  val {len(val)}  test {len(te_idx)} "
                  f"(test MDD {int(y[te_idx].sum())})")

    # ---- leakage check: whole subjects only, never shared between parts
    for sp in splits:
        tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
        assert not (tr & te or tr & va or va & te), "subject appears in two parts"
        assert len(tr | va | te) == len(subjects), "a subject is missing from the fold"
        win_tr = set(np.where(np.isin(sids, list(tr | va)))[0])
        win_te = set(np.where(np.isin(sids, list(te)))[0])
        assert not win_tr & win_te
        assert len(win_te) == int(np.isin(sids, list(te)).sum())  # all windows of a test subject
    for r in range(args.repeats):
        tested = [s for sp in splits if sp["repeat"] == r for s in sp["test"]]
        assert sorted(tested) == sorted(subjects.tolist()), "each subject must be tested once"
    print("Leakage check passed: in every fold each subject (with ALL of its windows) is in "
          "exactly one of train / val / test, and each subject is tested exactly once per repeat.")

    with open(args.out, "w") as f:
        json.dump({"seed": args.seed, "folds": args.folds, "repeats": args.repeats,
                   "splits": splits}, f, indent=1)
    print(f"Saved {len(splits)} folds to {args.out}")


if __name__ == "__main__":
    main()
