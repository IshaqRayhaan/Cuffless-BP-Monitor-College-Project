import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mat73 import loadmat
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from mat73 import loadmat
from scipy.signal import find_peaks, butter, sosfiltfilt
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings('ignore')

import sys, winsound, urllib.request

NTFY_TOPIC = "pick-a-random-string-8f3k2"   # set None to disable phone push

def notify(msg):
    print(f"[NOTIFY] {msg}")
    try:
        winsound.Beep(1000, 500); winsound.Beep(1400, 500)   # PC beep
    except Exception:
        pass
    if NTFY_TOPIC:                                            # phone push via ntfy.sh
        try:
            urllib.request.urlopen(urllib.request.Request(
                f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode(), method="POST"), timeout=5)
        except Exception:
            pass

def _crash_hook(t, v, tb):                                    # fires on any uncaught error
    notify(f"FAILED: {t.__name__}: {v}"[:200])
    sys.__excepthook__(t, v, tb)
sys.excepthook = _crash_hook

# Optional: PyTorch for deep learning baseline
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not installed. Deep learning section will be skipped.")


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
DATA_DIR = r"C:\p2bl"        # Folder containing your .mat file
SAMPLE_RATE = 125            # PulseDB signals are sampled at 125 Hz
SEGMENT_LENGTH = 1250        # 10 seconds * 125 Hz = 1250 samples


# =============================================================================
# 2. DATA LOADING
# =============================================================================
def load_subset(filepath, max_samples=None):
    """
    Load a PulseDB Kaggle subset .mat file (v7.3 format).

    Returns:
        signals: np.ndarray of shape (N, 2, L) or (N, L, 2)
                 Channel 0: ECG, Channel 1: PPG
        sbp: np.ndarray of shape (N,)
        dbp: np.ndarray of shape (N,)
        features: dict with Age, Gender, etc.
    """
    print(f"Loading {filepath} ...")
    data = loadmat(filepath)
    subset = data['Subset']

    signals = np.array(subset['Signals'], dtype=np.float32)  # <-- FIX 2: float32
    sbp = np.array(subset['SBP']).squeeze()
    dbp = np.array(subset['DBP']).squeeze()

    # FIX 1: Subsample if too large
    if max_samples is not None and len(sbp) > max_samples:
        print(f"  Subsampling to {max_samples:,} samples...")
        idx = np.random.choice(len(sbp), max_samples, replace=False)
        signals = signals[idx]
        sbp = sbp[idx]
        dbp = dbp[idx]
    else:
        idx = slice(None)

    # Extract demographic features if available
    features = {}
    for key in ['Age', 'Gender', 'Height', 'Weight', 'BMI', 'HR']:
        if key in subset:
            arr = np.array(subset[key]).squeeze()
            features[key] = arr[idx] if isinstance(idx, np.ndarray) else arr

    print(f"  Signals shape: {signals.shape}")
    print(f"  SBP range: [{sbp.min():.1f}, {sbp.max():.1f}] mmHg")
    print(f"  DBP range: [{dbp.min():.1f}, {dbp.max():.1f}] mmHg")
    print(f"  Number of samples: {len(sbp)}")

    return signals, sbp, dbp, features

def load_all_data(data_dir):
    """Load train and test subsets. Requires a pre-split test file to exist."""
    train_path = os.path.join(data_dir, 'VitalDB_Train_Subset.mat')
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")

    possible_test_names = [
        'VitalDB_CalFree_Test_Subset.mat',
        'VitalDB_CalBased_Test_Subset.mat',
        'VitalDB_Test_Subset.mat',
        'Test_Subset.mat'
    ]
    test_path = next((os.path.join(data_dir, n) for n in possible_test_names
                       if os.path.exists(os.path.join(data_dir, n))), None)

    if test_path is None:
        raise FileNotFoundError(
            f"No test subset file found in {data_dir}. Expected one of: "
            f"{possible_test_names}. Place the PulseDB pre-split test file there."
        )

    print(f"[LOAD] Train file: {train_path}")
    train_signals, train_sbp, train_dbp, train_feat = load_subset(train_path)
    print(f"[LOAD] Test file:  {test_path}")
    test_signals, test_sbp, test_dbp, test_feat = load_subset(test_path)

    return (train_signals, train_sbp, train_dbp, train_feat,
            test_signals, test_sbp, test_dbp, test_feat)


# =============================================================================
# 3. DATA INSPECTION & VISUALIZATION
# =============================================================================
def inspect_data(signals, sbp, dbp, features, title="Dataset"):
    """Print statistics and plot sample signals."""
    print(f"\n=== {title} Inspection ===")
    print(f"Total segments: {len(sbp)}")
    print(f"SBP: {sbp.mean():.2f} ± {sbp.std():.2f} mmHg")
    print(f"DBP: {dbp.mean():.2f} ± {dbp.std():.2f} mmHg")

    if 'Age' in features:
        print(f"Age: {features['Age'].mean():.1f} ± {features['Age'].std():.1f} years")
    if 'Gender' in features:
        gv = encode_gender(features['Gender'])
        print(f"Gender (M/F): {int(np.sum(gv == 1))}/{int(np.sum(gv == 0))}")

    # Plot random samples
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f'{title}: Sample ECG & PPG Signals', fontsize=14)

    for i in range(3):
        idx = np.random.randint(0, len(sbp))
        sig = signals[idx]

        # Handle different signal shapes
        if sig.ndim == 1:
            # Single channel fallback
            ecg = sig
            ppg = sig
        elif sig.shape[0] == 2:
            ecg = sig[0, :]
            ppg = sig[1, :]
        else:
            ecg = sig[:, 0]
            ppg = sig[:, 1]

        t = np.arange(len(ecg)) / SAMPLE_RATE

        axes[0, i].plot(t, ecg, 'b-', linewidth=0.8)
        axes[0, i].set_title(f'Sample {idx} | SBP:{sbp[idx]:.0f} DBP:{dbp[idx]:.0f}')
        axes[0, i].set_ylabel('ECG')
        axes[0, i].set_xlabel('Time (s)')
        axes[0, i].grid(True, alpha=0.3)

        axes[1, i].plot(t, ppg, 'r-', linewidth=0.8)
        axes[1, i].set_ylabel('PPG')
        axes[1, i].set_xlabel('Time (s)')
        axes[1, i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{title.lower().replace(" ", "_")}_samples.png', dpi=150)
    plt.show()
    print(f"Saved plot: {title.lower().replace(' ', '_')}_samples.png")


def plot_bp_distribution(sbp, dbp, title="BP Distribution"):
    """Plot histograms of SBP and DBP."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(sbp, bins=50, color='salmon', edgecolor='black', alpha=0.7)
    axes[0].axvline(sbp.mean(), color='darkred', linestyle='--', label=f'Mean={sbp.mean():.1f}')
    axes[0].set_xlabel('Systolic BP (mmHg)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('SBP Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(dbp, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[1].axvline(dbp.mean(), color='darkblue', linestyle='--', label=f'Mean={dbp.mean():.1f}')
    axes[1].set_xlabel('Diastolic BP (mmHg)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('DBP Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig('bp_distribution.png', dpi=150)
    plt.show()
    print("Saved plot: bp_distribution.png")


# =============================================================================
# 4. FEATURE EXTRACTION (Hand-crafted for ML baseline)
# =============================================================================
def extract_ppg_features(ppg_signal):
    """
    Extract simple statistical and morphological features from PPG signal.
    This is a lightweight baseline — real research uses more sophisticated features.
    """
    ppg = np.array(ppg_signal).squeeze()

    # Basic statistics
    features = {
        'ppg_mean': np.mean(ppg),
        'ppg_std': np.std(ppg),
        'ppg_max': np.max(ppg),
        'ppg_min': np.min(ppg),
        'ppg_range': np.max(ppg) - np.min(ppg),
        'ppg_skewness': pd.Series(ppg).skew(),
        'ppg_kurtosis': pd.Series(ppg).kurtosis(),
    }

    # Frequency domain (simple spectral energy)
    fft_vals = np.abs(np.fft.rfft(ppg))
    features['ppg_spectral_energy'] = np.sum(fft_vals**2)
    features['ppg_peak_freq'] = np.argmax(fft_vals)

    return features


_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy>=2 safe
BEAT_KEYS = ["ptt_peak", "ptt_foot", "ppg_amp", "rise_time", "pw50", "sys_area", "refl_ratio"]
BEAT_COLS = BEAT_KEYS + ["beat_hr", "rr_std", "apg_max", "apg_min", "apg_ratio"]


def split_channels(sig):
    sig = np.asarray(sig)
    # channel axis = the short one; assumes channel order ECG, PPG, (ABP)
    return (sig[0], sig[1]) if sig.shape[0] < sig.shape[1] else (sig[:, 0], sig[:, 1])

def _bp(x, lo, hi, fs):
    return sosfiltfilt(butter(2, [lo, hi], btype="band", fs=fs, output="sos"), x)


def _detect(ecg, ppg, fs=125):
    """Returns R-peak, PPG-peak, PPG-foot indices and filtered PPG."""
    e = _bp(np.asarray(ecg, float), 5, 20, fs)
    p = _bp(np.asarray(ppg, float), 0.5, 10, fs)
    empty = np.array([], int)
    if not (np.isfinite(e).all() and np.isfinite(p).all()) or np.ptp(e) == 0 or np.ptp(p) == 0:
        return empty, empty, empty, p
    if abs(e.min()) > abs(e.max()):          # handle inverted ECG polarity
        e = -e
    dist = int(0.3 * fs)
    r, _ = find_peaks(e, distance=dist,
                      prominence=0.5 * (np.percentile(e, 99.5) - np.median(e)))
    prom = 0.3 * (np.percentile(p, 95) - np.percentile(p, 5))
    pk, _ = find_peaks(p, distance=dist, prominence=prom)
    ft, _ = find_peaks(-p, distance=dist, prominence=prom)
    return r, pk, ft, p


def beat_features(ecg, ppg, fs=125):
    r, pk, ft, p = _detect(ecg, ppg, fs)
    if len(r) < 3:
        return None
    rows = []
    for a, b in zip(r, list(r[1:]) + [len(p)]):
        i = pk.searchsorted(a + int(0.05 * fs))              # first PPG peak after R
        if i == len(pk) or pk[i] >= a + int(1.0 * fs):       # allow PTT up to 1 s, ignore next R
            continue
        s = pk[i]
        fi = ft[(ft < s) & (ft > (pk[i - 1] if i else 0))]   # foot between previous peak and this one
        nf = ft[ft > s]
        if len(fi) == 0 or len(nf) == 0:
            continue
        f0, f1 = fi[-1], nf[0]                                # foot before peak, foot after
        amp = p[s] - p[f0]
        if amp <= 0 or not 0.3 * fs <= f1 - f0 <= 1.5 * fs:
            continue
        pulse = p[f0:f1 + 1] - p[f0]
        w = np.flatnonzero(pulse >= 0.5 * amp)
        post = pulse[s - f0:]
        n, _ = find_peaks(-post)                              # dicrotic notch = 1st min after peak
        if len(n):
            sys_area = _trapz(pulse[:s - f0 + n[0] + 1]) / fs      # foot -> notch
            refl = post[n[0]:].max() / amp   # diastolic peak height; = notch height if no distinct peak
        else:
            sys_area = refl = np.nan
        rows.append([(s - a) / fs, (f0 - a) / fs, amp, (s - f0) / fs,
                     (w[-1] - w[0]) / fs, sys_area, refl])
    if len(rows) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = dict(zip(BEAT_KEYS, np.nanmean(rows, axis=0)))
    rr = np.diff(r) / fs
    d2 = (np.gradient(np.gradient(p)) * fs**2)[int(.5 * fs):-int(.5 * fs)]   # trim filter edges
    out.update(beat_hr=60 / rr.mean(), rr_std=rr.std(),
               apg_max=d2.max(), apg_min=d2.min(),
               apg_ratio=d2.max() / abs(d2.min()) if d2.min() != 0 else np.nan)
    return out

P_COLS = ["p_rise", "p_pw50", "p_sys_area", "p_refl",
          "p_hr", "p_ppi_std", "p_apg_max", "p_apg_min", "p_apg_ratio"]


def ppg_beat_features(ppg, fs=125):
    """ECG-free and scale-invariant (deployable on MAX30102)."""
    p = _bp(np.asarray(ppg, float), 0.5, 10, fs)
    sc = np.percentile(p, 95) - np.percentile(p, 5)
    if not np.isfinite(sc) or sc <= 0:
        return None
    p = p / sc
    dist = int(0.3 * fs)
    pk, _ = find_peaks(p, distance=dist, prominence=0.3)
    ft, _ = find_peaks(-p, distance=dist, prominence=0.3)
    rows = []
    for f0, f1 in zip(ft[:-1], ft[1:]):
        c = pk[(pk > f0) & (pk < f1)]
        if len(c) == 0 or not 0.3 * fs <= f1 - f0 <= 1.5 * fs:
            continue
        s = c[np.argmax(p[c])]
        amp = p[s] - p[f0]
        if amp <= 0:
            continue
        pulse = p[f0:f1 + 1] - p[f0]
        w = np.flatnonzero(pulse >= 0.5 * amp)
        post = pulse[s - f0:]
        n, _ = find_peaks(-post)
        if len(n):
            sa = _trapz(pulse[:s - f0 + n[0] + 1]) / fs / amp
            refl = post[n[0]:].max() / amp
        else:
            sa = refl = np.nan
        rows.append([(s - f0) / fs, (w[-1] - w[0]) / fs, sa, refl])
    if len(rows) < 2 or len(pk) < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = dict(zip(P_COLS[:4], np.nanmean(rows, axis=0)))
    ppi = np.diff(pk) / fs
    d2 = (np.gradient(np.gradient(p)) * fs**2)[int(.5 * fs):-int(.5 * fs)]
    out.update(p_hr=60 / ppi.mean(), p_ppi_std=ppi.std(),
               p_apg_max=d2.max(), p_apg_min=d2.min(),
               p_apg_ratio=d2.max() / abs(d2.min()) if d2.min() != 0 else np.nan)
    return out

def _row(sig, fs):
    ecg, ppg = split_channels(sig)
    return extract_ppg_features(ppg), beat_features(ecg, ppg, fs), ppg_beat_features(ppg, fs)


def _report(df, mask):
    print(f"[QC] Failed segments: {(~mask).mean()*100:.2f}% ({(~mask).sum()}/{len(mask)})")
    for c in ("ptt_peak", "ptt_foot"):
        v = df.loc[mask, c] * 1000
        print(f"[QC] {c} (ms): min={v.min():.0f}  mean={v.mean():.0f}  max={v.max():.0f}")

def encode_gender(g):
    """M -> 1.0, F -> 0.0; handles strings, bytes, wrapped lists, ASCII codes, 1/2 coding."""
    def one(x):
        while isinstance(x, (list, tuple, np.ndarray)) and len(x):
            x = x[0]                                   # unwrap ['M'] / array(['M'])
        if isinstance(x, bytes):
            x = x.decode(errors="ignore")
        if isinstance(x, str):
            x = x.strip().upper()[:1]
            return 1.0 if x == 'M' else 0.0 if x == 'F' else np.nan
        return {77: 1.0, 70: 0.0, 109: 1.0, 102: 0.0, 1: 1.0, 2: 0.0}.get(int(x), np.nan) \
            if np.isfinite(x) else np.nan
    out = np.array([one(x) for x in np.asarray(g, dtype=object).ravel()])
    print(f"[GENDER] M={np.sum(out == 1)}  F={np.sum(out == 0)}  unknown={np.isnan(out).sum()}")
    if len(np.unique(out[~np.isnan(out)])) < 2:
        raise ValueError(f"Gender still unusable. Raw sample: {np.asarray(g, dtype=object).ravel()[:5]}")
    return out

def prepare_ml_features(signals, features_dict, cache_path=None, fs=SAMPLE_RATE):
    """Returns (DataFrame of all rows, boolean valid_mask). Caller drops ~valid_mask rows."""
    if cache_path and os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        if len(df) == len(signals):
            print(f"[FEATURES] Loaded cache: {cache_path}")
            mask = df.pop("valid_mask").to_numpy(bool)
            _report(df, mask)
            return df, mask
        print("[FEATURES] Cache size mismatch, recomputing.")

    print(f"[FEATURES] Extracting {len(signals)} segments in parallel...")
    res = Parallel(n_jobs=-1, batch_size=128, verbose=5)(
        delayed(_row)(s, fs) for s in signals)
    stats, beats, pbeats = zip(*res)

    df = pd.DataFrame(list(stats))
    if 'Age' in features_dict: df['age'] = np.asarray(features_dict['Age'])
    if 'Gender' in features_dict: df['gender'] = encode_gender(features_dict['Gender'])
    if 'BMI' in features_dict: df['bmi'] = np.asarray(features_dict['BMI'])
    if 'HR' in features_dict: df['hr'] = np.asarray(features_dict['HR'])
    df = pd.concat([df, pd.DataFrame([b or {} for b in beats], columns=BEAT_COLS),
        pd.DataFrame([q or {} for q in pbeats], columns=P_COLS)], axis=1)
    mask = np.array([b is not None and q is not None for b, q in zip(beats, pbeats)])

    if cache_path:
        df.assign(valid_mask=mask).to_parquet(cache_path)   # needs pyarrow
    _report(df, mask)
    return df, mask


def debug_plot(signals, idx_list, fs=SAMPLE_RATE):
    fig, ax = plt.subplots(len(idx_list), 2, figsize=(14, 3 * len(idx_list)), squeeze=False)
    for (a0, a1), i in zip(ax, idx_list):
        ecg, ppg = split_channels(signals[i])
        r, pk, ft, _ = _detect(ecg, ppg, fs)
        t = np.arange(len(ecg)) / fs
        a0.plot(t, ecg, lw=.8); a0.plot(t[r], ecg[r], 'rv', label='R-peak')
        a1.plot(t, ppg, lw=.8)
        a1.plot(t[pk], ppg[pk], 'r^', label='peak'); a1.plot(t[ft], ppg[ft], 'gs', label='foot')
        a0.set_title(f"#{i} ECG"); a1.set_title(f"#{i} PPG")
        a0.legend(loc="upper right"); a1.legend(loc="upper right")
    plt.tight_layout(); plt.show()

from collections import Counter
def diagnose(signals, n=500, fs=SAMPLE_RATE):
    c, nr, npk = Counter(), [], []
    for sig in signals[:n]:
        ecg, ppg = split_channels(sig)
        r, pk, ft, p = _detect(ecg, ppg, fs)
        nr.append(len(r)); npk.append(len(pk))
        for a, b in zip(r, list(r[1:]) + [len(p)]):
            i = pk.searchsorted(a + int(0.05 * fs))
            if i == len(pk): c['no_peak_after_R'] += 1; continue
            if pk[i] >= min(b, a + int(0.6 * fs)): c['peak_outside_window'] += 1; continue
            s = pk[i]
            if not ((ft > a) & (ft < s)).any(): c['no_foot_before_peak'] += 1; continue
            if not (ft > s).any(): c['no_next_foot'] += 1; continue
            c['ok'] += 1
    print("median R-peaks/segment:", np.median(nr), "| median PPG peaks/segment:", np.median(npk))
    print(dict(c))

# =============================================================================
# 5. EVALUATION METRICS
# =============================================================================
def evaluate_bp_predictions(y_true_sbp, y_pred_sbp, y_true_dbp, y_pred_dbp, title="Model"):
    """
    Standard BP estimation metrics.
    Reference: IEEE 1708-2014 and AAMI SP-10 standards.
    """
    def _metrics(y_true, y_pred, name):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        std = np.std(y_pred - y_true)
        corr = np.corrcoef(y_true, y_pred)[0, 1]

        # AAMI standard: <= 5 mmHg mean error, <= 8 mmHg std deviation
        aami_pass = (mae <= 5) and (std <= 8)

        # BHS grades: % of predictions within 5, 10, 15 mmHg
        diff = np.abs(y_pred - y_true)
        within_5 = np.mean(diff <= 5) * 100
        within_10 = np.mean(diff <= 10) * 100
        within_15 = np.mean(diff <= 15) * 100

        # BHS grading
        if within_5 >= 60 and within_10 >= 85 and within_15 >= 95:
            bhs_grade = 'A'
        elif within_5 >= 50 and within_10 >= 75 and within_15 >= 90:
            bhs_grade = 'B'
        elif within_5 >= 40 and within_10 >= 65 and within_15 >= 85:
            bhs_grade = 'C'
        else:
            bhs_grade = 'D'

        print(f"\n{name} Results:")
        print(f"  MAE:  {mae:.2f} mmHg")
        print(f"  RMSE: {rmse:.2f} mmHg")
        print(f"  STD:  {std:.2f} mmHg")
        print(f"  Corr: {corr:.3f}")
        print(f"  AAMI: {'PASS' if aami_pass else 'FAIL'} (ME<=5, SD<=8)")
        print(f"  BHS Grade: {bhs_grade} (≤5:{within_5:.1f}%, ≤10:{within_10:.1f}%, ≤15:{within_15:.1f}%)")

        return {'mae': mae, 'rmse': rmse, 'std': std, 'corr': corr,
                'bhs_grade': bhs_grade, 'within_5': within_5}

    sbp_res = _metrics(y_true_sbp, y_pred_sbp, f"{title} SBP")
    dbp_res = _metrics(y_true_dbp, y_pred_dbp, f"{title} DBP")

    # Bland-Altman style scatter
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # SBP
    axes[0].scatter(y_true_sbp, y_pred_sbp, alpha=0.3, s=10, color='salmon')
    axes[0].plot([50, 200], [50, 200], 'k--', label='Perfect prediction')
    axes[0].set_xlabel('True SBP (mmHg)')
    axes[0].set_ylabel('Predicted SBP (mmHg)')
    axes[0].set_title(f'SBP: MAE={sbp_res["mae"]:.2f} mmHg, Grade={sbp_res["bhs_grade"]}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # DBP
    axes[1].scatter(y_true_dbp, y_pred_dbp, alpha=0.3, s=10, color='skyblue')
    axes[1].plot([30, 140], [30, 140], 'k--', label='Perfect prediction')
    axes[1].set_xlabel('True DBP (mmHg)')
    axes[1].set_ylabel('Predicted DBP (mmHg)')
    axes[1].set_title(f'DBP: MAE={dbp_res["mae"]:.2f} mmHg, Grade={dbp_res["bhs_grade"]}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'{title} Predictions vs Ground Truth', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{title.lower().replace(" ", "_")}_results.png', dpi=150)
    plt.show()
    print(f"\nSaved plot: {title.lower().replace(' ', '_')}_results.png")

    return sbp_res, dbp_res


# =============================================================================
# 6. MACHINE LEARNING BASELINE (Random Forest)
# =============================================================================
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


def run_ml_baseline(x_train, y_train_sbp, y_train_dbp,
                    x_test, y_test_sbp, y_test_dbp,
                    export_path_prefix="model"):
    """
    Train a simple Random Forest baseline and export artifacts
    for the firmware demo pipeline.
    """
    print("\n" + "=" * 60)
    print("Training Random Forest Baseline...")
    print("=" * 60)

    # 1. Fit scaler
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # 2. Train SBP model
    print("Training SBP model...")
    rf_sbp = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        n_jobs=-1,
        random_state=42
    )
    rf_sbp.fit(x_train_scaled, y_train_sbp)
    pred_sbp = rf_sbp.predict(x_test_scaled)

    # 3. Train DBP model
    print("Training DBP model...")
    rf_dbp = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        n_jobs=-1,
        random_state=42
    )
    rf_dbp.fit(x_train_scaled, y_train_dbp)
    pred_dbp = rf_dbp.predict(x_test_scaled)

    # 4. Export artifacts for hardware team integration
    joblib.dump(rf_sbp, f"{export_path_prefix}_sbp.pkl")
    joblib.dump(rf_dbp, f"{export_path_prefix}_dbp.pkl")
    joblib.dump(scaler, f"{export_path_prefix}_scaler.pkl")
    print(f"\nExported: {export_path_prefix}_sbp.pkl, {export_path_prefix}_dbp.pkl, {export_path_prefix}_scaler.pkl")

    # 5. Evaluate
    return evaluate_bp_predictions(
        y_test_sbp, pred_sbp,
        y_test_dbp, pred_dbp,
        title="Random Forest"
    )


# =============================================================================
# 7. MAIN EXECUTION — Invoke everything here
# =============================================================================
if __name__ == "__main__":

    DATA_DIR = r"D:\P2BL\ML\data"

    train_signals, train_sbp, train_dbp, train_feat, \
    test_signals, test_sbp, test_dbp, test_feat = load_all_data(DATA_DIR)

    inspect_data(train_signals, train_sbp, train_dbp, train_feat, title="Train")
    plot_bp_distribution(train_sbp, train_dbp, title="Train BP Distribution")

    print("\n>>> [STAGE] Extracting features...")
    X_train, m_tr = prepare_ml_features(train_signals, train_feat, cache_path="feats_train.parquet")
    X_test,  m_te = prepare_ml_features(test_signals,  test_feat,  cache_path="feats_test.parquet")

    X_train['gender'] = encode_gender(train_feat['Gender'])   # patch the stale cache
    X_test['gender']  = encode_gender(test_feat['Gender'])

    X_train, train_sbp, train_dbp = X_train[m_tr].reset_index(drop=True), train_sbp[m_tr], train_dbp[m_tr]
    X_test,  test_sbp,  test_dbp  = X_test[m_te].reset_index(drop=True),  test_sbp[m_te],  test_dbp[m_te]
    print(f">>> [STAGE] Done. Train {X_train.shape}, Test {X_test.shape}")

    notify("Features ready. Training student.")

    # ppg_peak_freq dropped: argmax of the FFT is dominated by DC offset, which differs per sensor
    STUDENT = ["ppg_skewness", "ppg_kurtosis"] + P_COLS + ["age", "gender", "bmi"]
    cols = [c for c in STUDENT if c in X_train.columns]
    print("Student features:", cols)

    pred = {}
    for t, y in (("sbp", train_sbp), ("dbp", train_dbp)):
        m = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=20,
                                  n_jobs=-1, random_state=42)
        m.fit(X_train[cols], y)
        joblib.dump(m, f"student_{t}.pkl")
        pred[t] = m.predict(X_test[cols])
    joblib.dump(cols, "student_cols.pkl")      # server must use this exact column order

    r_s, r_d = evaluate_bp_predictions(test_sbp, pred["sbp"], test_dbp, pred["dbp"], title="Student PPG-only")
    notify(f"Student done. SBP MAE={r_s['mae']:.2f}, DBP MAE={r_d['mae']:.2f}")