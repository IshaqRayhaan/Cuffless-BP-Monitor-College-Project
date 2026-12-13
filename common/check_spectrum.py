# Prints the share of PPG power per frequency band to see if PulseDB is already low-passed.
# Tells us how much our own 0.5-8 Hz filter will change the data.
import sys
import numpy as np
from scipy.signal import welch

x = np.load(sys.argv[1], mmap_mode="r")
x = np.array(x[::max(1, len(x) // 3000)])                 # ~3000 evenly spaced segments
f, p = welch(x - x.mean(axis=1, keepdims=True), fs=125, nperseg=1250, axis=1)
p = p.mean(axis=0)
for lo, hi in [(0, 0.5), (0.5, 8), (8, 20), (20, 62.5)]:
    m = (f >= lo) & (f < hi)
    print(f"{lo}-{hi} Hz: {100 * p[m].sum() / p.sum():.2f}% of power")