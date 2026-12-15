# Diagnoses a capture: samples per batch, batch spacing, impossible values, duplicate rows, gaps.
# Used to find out why step3b delivered more than 100 samples/s.
import sys
import numpy as np

d = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1, dtype=np.int64)
idx, t, red, ir = d.T

bt, first = np.unique(t, return_index=True)             # rows sharing a timestamp = one batch
size = np.diff(np.append(first, len(t)))
dt = np.diff(bt) / 1000                                  # ms between batches
print("batches:", len(bt), "| size distribution:", dict(zip(*np.unique(size, return_counts=True))))
print("first 8 (size, ms before):", list(zip(size[1:9].tolist(), dt[:8].astype(int).tolist())))
print("last 8  (size, ms before):", list(zip(size[-8:].tolist(), dt[-8:].astype(int).tolist())))

bad = np.flatnonzero((ir >= 262143) | (red >= 262143) | (red == 32767) | (ir == 32767))
print("suspicious rows:", len(bad), "| idx of first 10:", idx[bad[:10]].tolist())
for i in bad[:3]:
    print("  idx, red, ir around it:", d[max(0, i - 2):i + 3][:, [0, 2, 3]].tolist())

g = np.flatnonzero(np.diff(idx) != 1)
print("gaps after rows:", g.tolist(), "| idx jumps:", np.diff(idx)[g].tolist())
print("consecutive duplicate (red, ir) pairs:", int(((np.diff(red) == 0) & (np.diff(ir) == 0)).sum()))