# Shared PPG preprocessing for PulseDB and MAX30102: resample, bandpass, z-score, quality check.
# Single source of truth: features and models must call these, never re-implement them.
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, find_peaks

FS, SEG_LEN, BAND = 125, 1250, (0.5, 8.0)
_SOS = butter(4, BAND, btype="band", fs=FS, output="sos")

# Quality-check thresholds (reasons in the log / NOTES.md)
SAT_FRAC = 0.05                  # >5% of samples sitting at the segment max or min = saturated
MIN_BEATS, MAX_BEATS = 5, 30     # 30-180 bpm in 10 s
MIN_DIST = int(0.33 * FS)        # peaks at least 0.33 s apart (max 180 bpm)
MIN_PROM = 0.5                   # peak prominence in z-score units

MIN_PERIOD = 0.5                 # min periodicity (autocorrelation peak); chosen between noise and real (see log)
OK, FLAT, SATURATED, BEATLESS, NOISY = 0, 1, 2, 3, 4
REASONS = {OK: "ok", FLAT: "flat", SATURATED: "saturated", BEATLESS: "beatless", NOISY: "noisy"}


def resample_100_to_125(x):
    """MAX30102 (100 Hz) -> PulseDB rate (125 Hz). 125/100 = 5/4, so it is exact."""
    return resample_poly(x, 5, 4, axis=-1)

def bandpass(x):
    """Zero-phase 4th-order Butterworth 0.5-8 Hz (zero-phase keeps pulse timing)."""
    return sosfiltfilt(_SOS, x, axis=-1)

def zscore(x):
    """Per-segment zero mean, unit SD."""
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-8)

def raw_check(x):
    """Flags non-finite/flat/saturated segments on the unfiltered signal."""
    code = np.zeros(len(x), dtype=np.int8)
    at_edge = (x == x.max(1, keepdims=True)) | (x == x.min(1, keepdims=True))
    code[at_edge.mean(1) > SAT_FRAC] = SATURATED
    code[(x.std(1) < 1e-6) | ~np.isfinite(x).all(1)] = FLAT   # stricter case overrides
    return code

def n_beats(z):
    """Number of pulse peaks in each (z-scored, filtered) segment."""
    return np.array([len(find_peaks(s, distance=MIN_DIST, prominence=MIN_PROM)[0]) for s in z])

def periodicity(z):
    """Max normalised autocorrelation at lags 0.33-2 s (one beat period). ~1 = regular pulse, ~0 = noise."""
    n = z.shape[-1]
    f = np.fft.rfft(z, n=2 * n, axis=-1)
    ac = np.fft.irfft(f * np.conj(f), axis=-1)[..., :n]
    ac = ac / (ac[..., :1] + 1e-12) * (n / (n - np.arange(n)))   # 1 at lag 0; undo shrink at long lags
    return ac[..., MIN_DIST:2 * FS].max(axis=-1)

def has_gaps(sample_idx):
    """MAX30102 only: True if sample_idx jumps (= dropped samples). PulseDB has no such field."""
    return bool(np.any(np.diff(sample_idx) != 1))

def preprocess(x):
    """x: (N, 1250) raw segments at 125 Hz. Returns (z float32, code int8 per segment)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    code = raw_check(x)
    z = zscore(bandpass(np.nan_to_num(x)))
    ok = np.flatnonzero(code == OK)                 # beat check only where still needed
    nb = n_beats(z[ok])
    code[ok[(nb < MIN_BEATS) | (nb > MAX_BEATS)]] = BEATLESS
    ok = np.flatnonzero(code == OK)                 # periodicity only where still OK
    code[ok[periodicity(z[ok]) < MIN_PERIOD]] = NOISY
    return z.astype(np.float32), code