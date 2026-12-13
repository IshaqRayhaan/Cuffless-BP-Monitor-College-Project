# Prints compact facts about one PulseDB subset: chunking, channel ranges, decoded subject/gender.
# Throwaway: confirms the layout before the loader is written.
import sys, h5py, numpy as np

def decode(f, ref):
    return "".join(chr(c) for c in f[ref][()].ravel())

with h5py.File(sys.argv[1], "r") as f:
    g = f["Subset"]
    sig = g["Signals"]
    n = sig.shape[2]
    print("N segments:", n, "| chunks:", sig.chunks, "| compression:", sig.compression)
    x = sig[:, :, :200]                      # contiguous read, first 200 segments
    for c in range(3):
        print(f"ch{c}: min {x[:, c].min():9.2f}  max {x[:, c].max():9.2f}  mean {x[:, c].mean():9.2f}")
    print("SBP[:5]", g["SBP"][0, :5], "DBP[:5]", g["DBP"][0, :5])
    for k in ("Age", "BMI", "Height", "Weight"):
        v = g[k][0, :]
        print(f"{k}: min {np.nanmin(v):.1f} max {np.nanmax(v):.1f} nan {int(np.isnan(v).sum())}")
    step = max(1, n // 300)                  # sample ~300 refs, decoding all is slow
    subj = [decode(f, g["Subject"][0, i]) for i in range(0, n, step)]
    gen = [decode(f, g["Gender"][0, i]) for i in range(0, n, step)]
    print("Subject examples:", subj[:5], "| unique in sample:", len(set(subj)))
    print("Gender values:", sorted(set(gen)))