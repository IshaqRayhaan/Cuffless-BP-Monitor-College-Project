# Makes the patient-wise train/val split inside PulseDB Train (fixed seed), saves it as JSON.
# Also prints the mean-predictor MAE on val/test sets: the number every model must beat.
import json
from pathlib import Path
import numpy as np, pandas as pd

SEED, VAL_FRAC = 42, 0.15
META = Path("data/processed")
OUT = Path("common/splits")
OUT.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(META / "meta_VitalDB_Train_Subset.csv", index_col="idx")
patients = sorted(tr["patient"].unique())
np.random.default_rng(SEED).shuffle(patients)
n_val = round(VAL_FRAC * len(patients))
val_p, train_p = sorted(patients[:n_val]), sorted(patients[n_val:])
assert not set(val_p) & set(train_p)
with open(OUT / "train_val_split.json", "w") as f:
    json.dump({"seed": SEED, "val_frac": VAL_FRAC,
               "train_patients": train_p, "val_patients": val_p}, f, indent=1)

trn = tr[tr["patient"].isin(train_p)]
sets = {"train": trn,
        "val": tr[tr["patient"].isin(val_p)],
        "CalFree": pd.read_csv(META / "meta_VitalDB_CalFree_Test_Subset.csv"),
        "AAMI_Test": pd.read_csv(META / "meta_VitalDB_AAMI_Test_Subset.csv")}
print("patients: train", len(train_p), "| val", len(val_p))
for lab in ("sbp", "dbp"):
    m = trn[lab].mean()
    print(f"{lab.upper()} train mean = {m:.1f}")
    for k, d in sets.items():
        print(f"  {k:10s} n={len(d):6d}  mean-predictor MAE={np.abs(d[lab] - m).mean():5.2f}  label SD={d[lab].std():5.2f}")