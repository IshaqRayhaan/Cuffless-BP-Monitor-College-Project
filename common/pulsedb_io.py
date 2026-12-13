# Reads labels, demographics and subject IDs of PulseDB subsets and saves small CSVs.
# No signals are loaded here (Train is 13 GB); this is the cheap metadata layer.
import sys
from pathlib import Path
import h5py
import pandas as pd

RAW = Path("data/pulsedb")
OUT = Path("data/processed")

def _decode(f, ref):
    # Subject/Gender are HDF5 references to char arrays; turn them into str.
    return "".join(chr(c) for c in f[ref][()].ravel())

def build_meta(name):
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(RAW / f"{name}.mat", "r") as f:
        g = f["Subset"]
        df = pd.DataFrame({k.lower(): g[k][0, :]
                           for k in ("SBP", "DBP", "Age", "BMI", "Height", "Weight")})
        df["subject"] = [_decode(f, r) for r in g["Subject"][0, :]]
        df["gender"] = [_decode(f, r) for r in g["Gender"][0, :]]
    df["patient"] = df["subject"].str.split("_").str[0]   # grouping key for splits
    df["male"] = (df["gender"] == "M").astype(int)
    df.index.name = "idx"                                  # idx = column in Signals[:, :, idx]
    df.to_csv(OUT / f"meta_{name}.csv")
    print(name, len(df), "segments,", df["patient"].nunique(), "patients")

if __name__ == "__main__":
    for name in sys.argv[1:]:
        build_meta(name)