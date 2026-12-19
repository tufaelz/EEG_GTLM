import argparse
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4",
        "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
FS_OUT, MAX_SEC = 250, 300


def clean_name(n: str) -> str:
    n = re.sub(r"^EEG[ _-]*", "", n.strip(), flags=re.I)
    return re.sub(r"[-_ ]?(LE|REF)$", "", n, flags=re.I).lower()


def group_label(sid: str) -> int:
    if sid.upper().startswith("MDD"):
        return 1
    if sid.upper().startswith("HS") or sid.upper().startswith("H"):
        return 0
    raise ValueError(f"Cannot tell the group from subject id '{sid}'")


def to_array(raw) -> np.ndarray:
    names = {clean_name(c): c for c in raw.ch_names}
    missing = [c for c in CH19 if c.lower() not in names]
    if missing:
        raise ValueError(f"missing channels {missing}; file has {raw.ch_names}")
    x = raw.get_data(picks=[names[c.lower()] for c in CH19]) * 1e6        # volts -> microvolts
    x = resample_poly(x, FS_OUT // 2, int(round(raw.info["sfreq"])) // 2, axis=-1)  # 256 -> 250 Hz
    return x[:, :MAX_SEC * FS_OUT].astype(np.float32)


def from_edf_dir(edf_dir):
    """yield (subject_id, session_key, loader) for every eyes-closed EDF under edf_dir."""
    for f in sorted(Path(edf_dir).rglob("*.edf")):
        if "eyesclosed" not in f.name.lower():
            continue
        m = re.search(r"sub-([A-Za-z0-9]+)", f.name)
        s = re.search(r"ses-([A-Za-z0-9]+)", f.name)
        if not m:
            continue
        yield m.group(1), (s.group(1) if s else ""), (lambda p=f: mne.io.read_raw_edf(p, preload=True, verbose=False))


def from_eegdash(cache_dir):
    from eegdash import EEGDashDataset
    ds = EEGDashDataset(dataset="nm000114", cache_dir=cache_dir)
    for i, row in ds.description.iterrows():
        if str(row["task"]) != "eyesClosed":
            continue
        sid = str(row["subject"]).replace("sub-", "")
        ses = "" if pd.isna(row.get("session")) else str(row.get("session"))
        yield sid, ses, (lambda i=i: ds.datasets[i].raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--edf_dir", default=None)
    ap.add_argument("--cache_dir", default="./cache")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    items = from_edf_dir(args.edf_dir) if args.edf_dir else from_eegdash(args.cache_dir)
    chosen = {}
    for sid, ses, loader in items:            # keep the earliest session per subject
        if sid in chosen:
            keep = min(ses, chosen[sid][0])
            print(f"{sid}: more than one eyes-closed recording; keeping session '{keep or '-'}'")
            if ses < chosen[sid][0]:
                chosen[sid] = (ses, loader)
        else:
            chosen[sid] = (ses, loader)
    print(f"{len(chosen)} subjects with an eyes-closed recording")

    rows = []
    for sid in sorted(chosen):
        x = to_array(chosen[sid][1]())
        med = float(np.median(np.abs(x)))
        flag = "" if 1 <= med <= 300 else "  <-- CHECK UNITS: median |amplitude| outside 1-300 uV"
        print(f"{sid}: {x.shape} ({x.shape[1] / FS_OUT:.0f} s) median |x| = {med:.1f} uV{flag}")
        np.save(out / f"{sid}.npy", x)
        rows.append({"subject_id": sid, "label": group_label(sid), "n_channels": x.shape[0],
                     "n_samples": x.shape[1], "seconds": round(x.shape[1] / FS_OUT)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "labels.csv", index=False)
    print(df.label.value_counts().rename({1: "MDD", 0: "HC"}).to_string())
    print(f"Wrote {len(df)} subjects to {out}")


if __name__ == "__main__":
    main()