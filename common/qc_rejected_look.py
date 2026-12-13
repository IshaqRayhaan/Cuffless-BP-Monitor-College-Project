# Plots segments from the most heavily QC-rejected Train patients and compares beat-interval
# variability of rejected vs kept segments, to test the "irregular rhythm" hypothesis.
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from common.preprocess import periodicity, MIN_DIST, MIN_PROM, FS

name, P = "VitalDB_Train_Subset", "data/processed/"
meta = pd.read_csv(P + f"meta_{name}.csv", index_col="idx")
meta["rej"] = np.load(P + f"qc_{name}.npy") != 0
z = np.load(P + f"z_{name}.npy", mmap_mode="r")
rng = np.random.default_rng(0)

g = meta.groupby("patient").agg(n=("rej", "size"), rate=("rej", "mean"), age=("age", "first"))
top = g[g.n >= 100].sort_values("rate", ascending=False).head(4)
print(top.round(2).to_string())

# Figure: per patient, 2 rejected + 1 kept segment (z-scored, as the QC sees them)
t = np.arange(1250) / FS
fig, ax = plt.subplots(4, 3, figsize=(13, 9))
for r, p in enumerate(top.index):
    m = meta[meta.patient == p]
    rej, ok = m.index[m.rej], m.index[~m.rej]
    picks = list(rng.choice(rej, 2, replace=False)) + (list(rng.choice(ok, 1)) if len(ok) else [])
    for c in range(3):
        a = ax[r, c]; a.set_xticks([]); a.set_yticks([])
        if c < len(picks):
            i = picks[c]; s = np.asarray(z[i])
            a.plot(t, s, lw=0.8)
            tag = "REJ" if meta.at[i, "rej"] else "ok"
            a.set_title(f"{p} age {top.loc[p, 'age']:.0f} {tag} per={periodicity(s):.2f}", fontsize=8)
fig.tight_layout(); fig.savefig(P + "rejected_patients.png", dpi=110)

# Numbers: interval variability (CV of peak-to-peak intervals) and periodicity
def ibi_cv(s):
    d = np.diff(find_peaks(s, distance=MIN_DIST, prominence=MIN_PROM)[0])
    return d.std() / d.mean() if len(d) >= 3 else np.nan

heavy = g[(g.n >= 100) & (g.rate > 0.2)].index
pools = {"rejected, heavy patients": meta.index[meta.patient.isin(heavy) & meta.rej],
         "kept, random": meta.index[~meta.rej]}
for lab, pool in pools.items():
    ids = np.sort(rng.choice(pool, min(1000, len(pool)), replace=False))
    zz = np.asarray(z[ids])
    cv = np.array([ibi_cv(s) for s in zz])
    print(f"{lab:24s} n={len(ids):4d} | interval CV median {np.nanmedian(cv):.2f}"
          f" | periodicity median {np.median(periodicity(zz)):.2f}")