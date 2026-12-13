# Loads one split (train/val/calfree/aami): preprocessed segments + labels + demographics.
# Drops QC-failed segments; train/val membership comes from common/splits/train_val_split.json.
import json
from pathlib import Path
import numpy as np, pandas as pd

P = Path("data/processed")
FILES = {"train": "VitalDB_Train_Subset", "val": "VitalDB_Train_Subset",
         "calfree": "VitalDB_CalFree_Test_Subset", "aami": "VitalDB_AAMI_Test_Subset"}

def load(split, qc_ok=True):
    """Returns dict: z (memory-mapped, index with idx), idx (rows kept), meta (rows aligned with idx)."""
    name = FILES[split]
    meta = pd.read_csv(P / f"meta_{name}.csv", index_col="idx")
    keep = np.ones(len(meta), bool)
    if split in ("train", "val"):
        sp = json.load(open("common/splits/train_val_split.json"))
        keep &= meta["patient"].isin(sp[f"{split}_patients"]).to_numpy()
    if qc_ok:
        keep &= np.load(P / f"qc_{name}.npy") == 0
    idx = np.flatnonzero(keep)
    return {"z": np.load(P / f"z_{name}.npy", mmap_mode="r"), "idx": idx, "meta": meta.iloc[idx]}

if __name__ == "__main__":
    for s in FILES:
        d = load(s)
        print(f"{s:8s} segments {len(d['idx']):6d} | patients {d['meta']['patient'].nunique():4d}")