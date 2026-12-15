# Captures N seconds of the ESP32 serial CSV stream to a file, prints a short summary, saves a plot.
# Close the IDE Serial Monitor/Plotter first (one program per COM port); opening the port resets the board.
import os, sys, time
import numpy as np
import serial
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 10
name = sys.argv[3] if len(sys.argv) > 3 else "test"
os.makedirs("data/captures", exist_ok=True)
out = f"data/captures/{name}"

rows, notes = [], []
print(f"capturing {secs:.0f} s on {port} (Ctrl+C stops early and keeps what was captured)...")
try:
    with serial.Serial(port, 115200, timeout=1) as s:
        t0 = time.time()
        while time.time() - t0 < secs:
            line = s.readline().decode(errors="ignore").strip()
            if line.startswith("#"):
                notes.append(line)
            elif line.count(",") == 3:
                try:
                    rows.append([int(v) for v in line.split(",")])
                except ValueError:
                    pass                               # skips boot garbage
except KeyboardInterrupt:
    print("stopped early")

if not rows:
    sys.exit("no samples received: is the Serial Monitor closed? is the sketch running?")
d = np.array(rows)
np.savetxt(out + ".csv", d, fmt="%d", delimiter=",", header="sample_idx,timestamp_us,red,ir", comments="")
idx, red, ir = d[:, 0], d[:, 2], d[:, 3]
print("samples:", len(d), "| idx gaps:", int((np.diff(idx) != 1).sum()),
      "| rate from timestamps: %.1f Hz" % ((idx[-1] - idx[0]) / ((d[-1, 1] - d[0, 1]) / 1e6)))
print("IR  min/mean/max:", ir.min(), int(ir.mean()), ir.max(), "| Red min/mean/max:", red.min(), int(red.mean()), red.max())
print("first:", rows[0], "\nlast: ", rows[-1])
print("device notes (last 3):", notes[-3:])

k = 150                                                  # 1.5 s moving average = baseline
if len(d) > 3 * k:
    base = np.convolve(ir, np.ones(k) / k, mode="same")
    sl = slice(k // 2, -(k // 2))                        # drop edges where the average is invalid
    t = (idx - idx[0]) / 100
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(t, ir); ax[0].set_ylabel("IR (raw)")
    ax[1].plot(t[sl], (ir - base)[sl]); ax[1].set_ylabel("IR minus 1.5 s mean")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(out + ".png", dpi=110)
    print("plot saved:", out + ".png")