# Synthetic QC test: does preprocess() catch flat, clipped, noise-only and noisy PPG?
# Also prints the periodicity statistic so its threshold can be chosen from data.
import sys
import numpy as np
from common.preprocess import preprocess, n_beats, periodicity, FS

x = np.load(sys.argv[1], mmap_mode="r")
x = np.array(x[::max(1, len(x) // 500)], dtype=np.float64)        # ~500 real segments
rng = np.random.default_rng(0)
zx = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
lo, hi = np.percentile(x, [10, 90], axis=1, keepdims=True)
t = np.arange(x.shape[1]) / FS

cases = {"real": x,
         "flat": np.full_like(x, 0.5),
         "clipped": np.clip(x, lo, hi),
         "white_noise": rng.normal(size=x.shape),
         "slow_drift": np.sin(2 * np.pi * 0.2 * t) + 0.05 * rng.normal(size=x.shape)}
for s in (0.5, 1, 2, 4):
    cases[f"real+noise{s}"] = zx + rng.normal(0, s, x.shape)

for name, d in cases.items():
    z, code = preprocess(d)
    st, nb = periodicity(z), n_beats(z)
    print(f"{name:12s} flagged {100 * (code != 0).mean():5.1f}% | beats median {np.median(nb):5.1f}"
          f" | periodicity min {st.min():.2f} p5 {np.percentile(st, 5):.2f} median {np.median(st):.2f}")