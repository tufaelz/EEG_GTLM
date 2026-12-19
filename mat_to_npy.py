import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

FS = 250
SAMPLE_LIMIT = 75_000
EXPECTED_CH = (129, 128)


def load_mat_array(path: Path) -> tuple[str, np.ndarray]:
    """Return (variable_name, 2-D array) for the largest numeric array in the file."""
    try:
        mat = sio.loadmat(path)
        items = {k: v for k, v in mat.items() if not k.startswith("__")}
    except NotImplementedError:  # MATLAB v7.3 = HDF5
        import h5py
        with h5py.File(path, "r") as f:
            items = {k: np.array(f[k]).T for k in f.keys()}
    arrays = {k: v for k, v in items.items()
              if isinstance(v, np.ndarray) and v.ndim == 2 and np.issubdtype(v.dtype, np.number)}
    if not arrays:
        raise ValueError(f"No 2-D numeric array found in {path.name}: {list(items)}")
    name = max(arrays, key=lambda k: arrays[k].size)
    data = arrays[name].astype(np.float64)
    if data.shape[0] > data.shape[1]:  # ensure (channels, samples)
        data = data.T
    return name, data


def _is_non_eeg(v: np.ndarray) -> str | None:
    """Return a reason if this 1-D vector looks like a header/index/label, else None."""
    if v.size < 2:
        return None
    d = np.diff(v)
    if np.allclose(d, d[0]) and d[0] != 0:
        return f"evenly spaced sequence starting {v[0]:g} (step {d[0]:g}) - index/time/header"
    return None


def strip_non_eeg(data: np.ndarray) -> tuple[np.ndarray, list[str]]:
    removed = []
    # first/last column: a channel-number header (1..129) or a label column
    for side, idx in (("first", 0), ("last", -1)):
        reason = _is_non_eeg(data[:, idx])
        if reason:
            removed.append(f"{side} column: {reason}")
            data = np.delete(data, idx, axis=1)
    # first/last row: a sample or time index row
    for side, idx in (("first", 0), ("last", -1)):
        if data.shape[0] in EXPECTED_CH:
            break
        reason = _is_non_eeg(data[idx])
        if reason:
            removed.append(f"{side} row: {reason}")
            data = np.delete(data, idx, axis=0)
    return data, removed


def subject_id_from_filename(fname: str) -> str:
    m = re.search(r"(\d{8})", fname)  # '02010002rest 20150416 1017..mat' -> '02010002'
    return m.group(1) if m else Path(fname).stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subjects_xlsx", default=None)
    args = ap.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.mat"))
    print(f"Found {len(files)} .mat files")

    rows = []
    for f in files:
        sid = subject_id_from_filename(f.name)
        var, data = load_mat_array(f)
        raw_shape = data.shape
        data, removed = strip_non_eeg(data)
        if data.shape[1] < SAMPLE_LIMIT:
            raise ValueError(
                f"{f.name} has only {data.shape[1]} samples after cleaning; "
                f"cannot keep it consistent at {SAMPLE_LIMIT}"
            )
        data = data[:, :SAMPLE_LIMIT]
        flag = "" if data.shape[0] in EXPECTED_CH else "  <-- CHECK: unexpected channel count"
        print(f"{sid}: var='{var}' raw {raw_shape} -> saved {data.shape} "
              f"({data.shape[1] / FS:.1f} s){flag}")
        for r in removed:
            print(f"    removed {r}")
        np.save(out_dir / f"{sid}.npy", data.astype(np.float32))
        rows.append({"subject_id": sid, "n_channels": data.shape[0], "n_samples": data.shape[1],
                     "removed": "; ".join(removed)})

    manifest = pd.DataFrame(rows)
    if args.subjects_xlsx:
        info = pd.read_excel(args.subjects_xlsx, dtype=str)
        info.columns = [c.strip().lower() for c in info.columns]
        id_col = next(c for c in info.columns if "subject" in c or c == "id")
        type_col = next(c for c in info.columns if c in ("type", "group", "label"))
        info["subject_id"] = info[id_col].str.extract(r"(\d+)")[0].str.zfill(8)
        info["label"] = info[type_col].str.upper().str.contains("MDD").astype(int)
        manifest = manifest.merge(info[["subject_id", "label"]], on="subject_id", how="left")
        print(manifest["label"].value_counts(dropna=False))

    manifest.to_csv(out_dir / "labels.csv", index=False)
    print(f"Wrote {len(manifest)} subjects to {out_dir}")


if __name__ == "__main__":
    main()
