# Applies preprocess() to every PulseDB PPG segment in blocks; saves z-scored float32 + QC codes.
# Output: data/processed/z_<name>.npy (N,1250) and qc_<name>.npy (N,), code 0 = ok.
import sys
from pathlib import Path
import numpy as np
from common.preprocess import preprocess, REASONS

P, BLOCK = Path("data/processed"), 5000

def build(name):
    x = np.load(P / f"ppg_{name}.npy", mmap_mode="r")
    n = len(x)
    z = np.lib.format.open_memmap(P / f"z_{name}.npy", mode="w+", dtype=np.float32, shape=(n, 1250))
    qc = np.zeros(n, dtype=np.int8)
    for a in range(0, n, BLOCK):
        b = min(a + BLOCK, n)
        z[a:b], qc[a:b] = preprocess(x[a:b])
        if (a // BLOCK) % 10 == 0:
            print(f"  {name}: {b}/{n}", flush=True)
    z.flush()
    np.save(P / f"qc_{name}.npy", qc)
    print(name, {r: int((qc == c).sum()) for c, r in REASONS.items()})

if __name__ == "__main__":
    for nm in sys.argv[1:]:
        build(nm)