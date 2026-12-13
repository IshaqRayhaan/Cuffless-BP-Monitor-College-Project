# Extracts the PPG channel (ch1) of a PulseDB subset to a float32 .npy file, block by block.
# Also counts segments that are NaN or not min-max scaled to 0-1 (data sanity check).
import sys
from pathlib import Path
import h5py, numpy as np

RAW, OUT, BLOCK = Path("data/pulsedb"), Path("data/processed"), 2000

def extract(name):
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(RAW / f"{name}.mat", "r") as f:
        sig = f["Subset"]["Signals"]                      # (1250, 3, N)
        n = sig.shape[2]
        out = np.lib.format.open_memmap(OUT / f"ppg_{name}.npy", mode="w+",
                                        dtype=np.float32, shape=(n, 1250))
        bad_nan = bad_scale = 0
        for a in range(0, n, BLOCK):
            b = min(a + BLOCK, n)
            x = sig[:, 1, a:b].T.astype(np.float32)       # (block, 1250)
            out[a:b] = x
            bad_nan += int(np.isnan(x).any(axis=1).sum())
            bad_scale += int(((x.min(axis=1) > 0.001) | (x.max(axis=1) < 0.999)).sum())
        out.flush()
    print(name, "n =", n, "| NaN segments:", bad_nan, "| not 0-1 scaled:", bad_scale)

if __name__ == "__main__":
    for name in sys.argv[1:]:
        extract(name)