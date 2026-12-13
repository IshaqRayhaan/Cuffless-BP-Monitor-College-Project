# common/ quick start
Get `data/processed/` (z_*.npy, qc_*.npy, meta_*.csv; ~2.6 GB) from Ishaq. No .mat files needed.

from common.dataset import load
d = load("train")            # also "val", "calfree", "aami"
x = d["z"][d["idx"]]         # (N, 1250) z-scored PPG, 125 Hz, already QC-filtered
m = d["meta"]                # columns: sbp, dbp, age, bmi, height, weight, male, patient

Rules
- Never re-filter or re-normalise PPG. Preprocessing lives only in common/preprocess.py.
- Train on "train", tune on "val". Test sets ("calfree", "aami") are touched only for final numbers.
- Evaluate with common.metrics.evaluate_bp(meta, pred (n,2), train_means) and show().
  Every result is compared with the mean predictor of the same set (python -m common.baseline_report).
- Do not use PulseDB's CalBased_Test or AAMI_Cal sets: they share patients with Train / AAMI_Test.
- Model interface: predict(segment_1250, demographics_dict) -> (sbp, dbp).
- Targets to beat (SBP/DBP MAE): CalFree 14.94 / 9.43. A far better result probably means leakage.