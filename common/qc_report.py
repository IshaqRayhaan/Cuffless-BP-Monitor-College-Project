# Runs preprocess() on ~20k evenly spaced segments and prints QC failure rates + example plot.
# Used to sanity-check the QC thresholds before they are frozen.
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.preprocess import preprocess, REASONS

x = np.load(sys.argv[1], mmap_mode="r")
step = max(1, len(x) // 20000)
x = np.array(x[::step], dtype=np.float64)
z, code = preprocess(x)
print(f"segments checked: {len(code)} (every {step}th)")
for c, name in REASONS.items():
    n = int((code == c).sum())
    print(f"{name:10s} {n:6d}  {100 * n / len(code):5.2f}%")

fig, ax = plt.subplots(len(REASONS), 3, figsize=(12, 7), squeeze=False)
for r, (c, name) in enumerate(REASONS.items()):
    idx = np.flatnonzero(code == c)[:3]
    for k in range(3):
        a = ax[r, k]
        if k < len(idx):
            a.plot(x[idx[k]], lw=0.8)
            a.set_title(f"{name} (raw, row {idx[k]})", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
fig.savefig("data/processed/qc_examples.png", dpi=110)