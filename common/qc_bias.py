# Checks if QC rejection is concentrated in some patients or biased toward certain BP/age values.
# If kept-vs-rejected labels differ much, QC changes the task difficulty and must be reported.
import numpy as np, pandas as pd
from pathlib import Path

P = Path("data/processed")
for name in ["VitalDB_Train_Subset", "VitalDB_CalFree_Test_Subset", "VitalDB_AAMI_Test_Subset"]:
    m = pd.read_csv(P / f"meta_{name}.csv")
    m["rejected"] = np.load(P / f"qc_{name}.npy") != 0
    print(name)
    print(m.groupby("rejected")[["sbp", "dbp", "age"]].mean().round(1).to_string())
    r = m.groupby("patient")["rejected"].mean()
    print(f"  patients with any rejection: {(r > 0).mean():.0%} | with >20% rejected: {(r > 0.2).sum()}"
          f" | top-5 patient rates: {r.sort_values().tail(5).round(2).tolist()}")
    print(f"  SBP SD kept {m.loc[~m.rejected, 'sbp'].std():.1f} vs all {m['sbp'].std():.1f}")