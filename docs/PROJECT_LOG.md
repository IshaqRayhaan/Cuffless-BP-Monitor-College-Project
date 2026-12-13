# PROJECT_LOG.md: Action log with reasoning

Purpose: record every action, why it was done, what came out, and how to defend it to examiners.
Also serves as a handoff for starting a new chat and as source material for the paper.
Convention: **append** new entries at the bottom, never rewrite old ones. If a decision changes, add a new entry that references the old one.

Entry format: **Action / Why / Result / Defend it**

---

## 0. Project framing and earlier decisions (from the previous chat)

- **Topic:** cuffless SBP/DBP estimation from PPG (MAX30102 + ESP32 + ML). Paper framing: a benchmark and domain-shift study (PulseDB -> MAX30102). We do **not** claim AAMI/ISO 81060-2 compliance.
- **Old work:** RF on 14 features (11 PPG + age, gender, BMI) trained on a VitalDB-derived set. SBP MAE ~13.5 mmHg vs ~15 for predicting the mean; r ~0.4. Old files had no subject IDs or labels, so leakage could not be checked.
- **Decision: drop teacher-student (ECG features).** Gain was marginal (13.42 vs 13.52), features were noisy and redundant. Keep as one negative-result line in the paper.
- **Decision: start from scratch on raw PulseDB** (has subject IDs, labels, official splits). Old numbers are only a sanity check: a much better result probably means leakage.
- **Decision: preprocessing = bandpass 0.5-8 Hz + z-score per segment**, identical for PulseDB and MAX30102, implemented once in `common/`. Rejected alternative (0.5-10 Hz + P95-P5 normalization) may return as an ablation.
- **Team split:** Ishaq = hardware, firmware, data collection, `common/`, Ridge, RF. Sooryaa = `features/`, boosting, SVR, dashboard. Shreeman = deep learning.
- **Defend it:** a model that barely beats the mean predictor shows the pipeline (not the model class) was the problem. Starting from data with subject IDs is the only way to prove there is no patient leakage.

## 1. Repository restructure

- **Action:** moved old code into `old_project/` with `git mv` (history preserved): `ML/`, `ppg_5.6Hz/`, `ESP32_Handoff/`, result PNGs -> `old_project/results/`. Created `common/ features/ models/ dashboard/ data/`. `sooryaa.zip` (a handoff bundle of 3 `.pkl` files) was moved out of the repo. Added `data/`, `*.mat`, `*.parquet`, `*.pkl`, `*.pt`, `*.zip` to `.gitignore`. Old root-level `.pkl`/`.parquet` files moved to `old_project/data/`.
- **Why:** a clean layout matching the shared contract; large/binary data must never enter git history (it cannot be removed cleanly later). `git mv` keeps file history for the old-work archive.
- **Result:** commit "restructure: archive old work, add new layout". Git's LF/CRLF warnings are harmless (Windows line-ending conversion); fix with `git config core.autocrlf true`.
- **Gotcha found:** `git mv ML old_project/ML` also carried the ignored `ML/data/` folder with it, which is why the `.mat` files were at `old_project/ML/data/`. Moved them to `data/pulsedb/`.
- **Defend it:** data and code are separated; the archive documents the failed first attempt instead of hiding it.

## 2. Environment

- Python 3.14.x in a venv. `h5py`, `scipy`, `pandas`, `matplotlib` all installed and work on it.
- **Open risk:** the deep-learning stack (PyTorch/TensorFlow) may not support 3.14. Shreeman should confirm; the team needs one shared Python version (3.11/3.12 is the safe choice). Record the final choice here.

## 3. Dataset inventory (data/pulsedb/)

| File | Size (GB) | Role |
|---|---|---|
| VitalDB_Train_Subset.mat | 12.85 | training pool |
| VitalDB_CalFree_Test_Subset.mat | 1.59 | main test set |
| VitalDB_CalBased_Test_Subset.mat | 1.43 | not used as test (patient overlap with Train) |
| VitalDB_AAMI_Test_Subset.mat | 0.02 | AAMI-style test set |
| VitalDB_AAMI_Cal_Subset.mat | 1.94 | not used (same patients as AAMI_Test) |
| Preprocessed_Database.mat, Bed_System_Database.mat | 1.48 / 0.62 | unknown origin; unreadable by scipy; ignored |

- Licence: CC BY-NC-SA 4.0 (fine for academic use; cite PulseDB; derived shared data inherits the licence).
- Only the VitalDB side was downloaded (no MIMIC). State this in the paper as a limitation.

## 4. Inspecting the .mat files

- **Action:** wrote `common/inspect_mat.py` then `common/inspect_pulsedb.py` (metadata only, no full loads).
- **Mistake and fix:** the first inspector printed "Not HDF5" when the real problem was a wrong file path (`FileNotFoundError` is a subclass of `OSError`). Fixed by checking `os.path.isfile` first and using `h5py.is_hdf5`.
- **Findings (verified from output, not assumed):**
  - `Subset` group with `Signals (1250, 3, N)`, `SBP`, `DBP`, `Age`, `BMI`, `Height`, `Weight`, `Gender`, `Subject`. h5py shows MATLAB axes reversed, so segment `i` = `Signals[:, :, i]` of shape (1250, 3).
  - Channel identification by value range: ch0 in [0, 1] = ECG, **ch1 in [0, 1] = PPG**, ch2 in 28-204 = ABP (mmHg). We use ch1 only; ABP is never a model input (it would leak the label).
  - Sizes: Train 465,480 | CalFree 57,600 | CalBased 51,720 | AAMI_Test 666 | AAMI_Cal 70,212 segments.
  - `Subject` and `Gender` are HDF5 object references and need decoding. Subject IDs look like `p000053_1`.
  - Train includes children (age 0.4, height 54 cm, weight 4.8 kg); test sets start at age 13-16. Our MAX30102 subjects are adults.
  - No NaNs in demographics.
- **Why this matters:** Train as float64 is 14 GB and cannot fit in 16 GB RAM; PPG only as float32 is ~2.3 GB and fits.
- **Defend it:** channel identity was established from the data, not from documentation alone.

## 5. Metadata extraction and leakage check

- **Action:** `common/pulsedb_io.py` -> `data/processed/meta_<subset>.csv` (labels, demographics, subject, patient, male). `common/check_overlap.py` counts shared patients between every pair of subsets. Patient key = `Subject.split("_")[0]`.
- **Why:** a "subject-wise split" claim must be verified, not assumed.
- **Result:**

| Subset | Segments | Patients |
|---|---|---|
| Train | 465,480 | 1293 |
| CalFree_Test | 57,600 | 144 |
| CalBased_Test | 51,720 | 1293 |
| AAMI_Test | 666 | 116 |
| AAMI_Cal | 70,212 | 116 |

Shared patients: Train-CalFree 0, Train-AAMI_Test 0, Train-AAMI_Cal 0, **Train-CalBased 1293**, **AAMI_Test-AAMI_Cal 116**, all other pairs 0.

- **Decision (split policy):**
  1. Main test = CalFree_Test (144 unseen patients). AAMI-style test = AAMI_Test (116 unseen patients).
  2. CalBased_Test is **not** a test set (same patients as Train). Optional: report once as a deliberately non-subject-wise contrast, to show how optimistic segment-level splits look.
  3. AAMI_Cal is **not** used for training or fine-tuning when evaluating on AAMI_Test (same 116 patients: leakage).
  4. Validation = patient-wise split inside Train, fixed seed, saved to a split file.
  5. Report metrics per segment and also averaged per patient (segments of one patient are strongly correlated).
- **Defend it:** the dataset's calibration-based subsets are designed for a different task (calibration with same-person data); using them as tests would inflate results.

## 6. PPG extraction and sanity checks

- **Action:** `common/extract_ppg.py` writes `data/processed/ppg_<subset>.npy` (float32, (N, 1250)) in blocks of 2000 segments, counting NaN segments and segments not scaled to 0-1. `common/check_spectrum.py` prints power per band.
- **Why:** streaming blocks avoids loading 14 GB; the spectrum check tells us whether PulseDB is already band-limited, i.e. how much our own filter changes the data.
- **Result (verified):** Train 465,480 | CalFree 57,600 | AAMI_Test 666: 0 NaN segments and 0 segments off the 0-1 scale in all three. Mean PSD of CalFree PPG (~3000 evenly spaced segments): 0-0.5 Hz 0.03% | 0.5-8 Hz 99.97% | 8-20 Hz 0.00% | 20-62.5 Hz 0.00%.
- **Interpretation:** PulseDB PPG is already limited to about 0.5-8 Hz, so our contract filter (0.5-8 Hz) matches the native band; the filter mainly matters for MAX30102. (Verify against the PulseDB paper before citing why.)
- **Decision:** order for MAX30102 = resample 100->125 Hz, zero-phase bandpass 0.5-8 Hz, then per-segment z-score.
- **Defend it:** z-score is invariant to affine rescaling, so PulseDB's min-max scaling has no effect after z-scoring; PulseDB and MAX30102 get identical amplitude handling. This also settles the old P95-P5 question.
- **Caveat:** spectrum checked on CalFree only.

## 7. Patient-wise validation split and baseline

- **Action:** `common/make_splits.py`: 15% of Train patients (seed 42) held out for validation (194 val / 1099 train patients), saved to `common/splits/train_val_split.json` (committed: small, single source of truth for the team). Prints the mean-predictor MAE.
- **Why:** model selection must use patients the model never trained on; a fixed seed and a saved file make the split reproducible across the team.
- **Result (verified, before QC):** train mean SBP 115.6, DBP 62.9. Mean-predictor MAE (SBP / DBP): train 15.16 / 9.57 | val 14.14 / 9.46 | CalFree 14.94 / 9.43 | AAMI_Test 29.29 / 17.55. Label SD (SBP): 19.07 / 18.10 / 18.72 / 30.90.
- **Interpretation:** val and CalFree are as hard as train, so the split is not accidentally easy. CalFree baseline (14.94) matches the old project's ~15 mmHg, so the old numbers are a valid sanity check; old RF (13.5) was only ~10% better than the mean. AAMI_Test has a much wider BP range (SD 30.9), so its baseline is ~2x higher: MAE is comparable only within the same set.
- **Decision:** every result table reports MAE next to the mean-predictor MAE of the same set.

## 8. Preprocessing module (common/preprocess.py)

- **Action:** `resample_100_to_125` (MAX30102 only), zero-phase Butterworth bandpass 0.5-8 Hz (order 4, SOS), per-segment z-score, quality check (flat / saturated / beatless / noisy), `has_gaps` for dropped MAX30102 samples.
- **Why:** a single implementation guarantees PulseDB and MAX30102 are treated identically; zero-phase filtering avoids time shifts that would bias rise-time/width features; SOS form is numerically stable for a 0.5 Hz cutoff.
- **QC rules:** saturated = >5% of samples at segment max/min; flat = SD < 1e-6 or non-finite; beatless = fewer than 5 or more than 30 peaks (30-180 bpm; peak distance >= 0.33 s, prominence >= 0.5 SD); noisy = periodicity < 0.5. Order: raw checks -> bandpass -> z-score -> beat check -> periodicity.
- **Test 1, real PulseDB (CalFree, 28,800 segments):** all passed the first three checks, 0 flagged. Interpretation: PulseDB is already quality-filtered by its authors (verify in the paper), so the thresholds were untested on bad data.
- **Test 2, synthetic bad signals** (`common/test_qc.py`, built from real segments): before the periodicity rule, flat and clipped were 100% flagged but **white noise and slow drift were 0% flagged** (median 20 "beats", inside the 5-30 range), so beat count alone cannot detect noise. Periodicity (max autocorrelation at lags 0.33-2 s): real median 0.97 / p5 0.89; white noise 0.17; real+noise SD 1/2/4: 0.87 / 0.65 / 0.35.
- **After adding the NOISY rule (threshold 0.5):** real flagged 0.2%; flat, clipped, white noise, slow drift 100%; real+noise SD 0.5/1/2/4 flagged 0.2/0.4/4.2/98.2%. On real CalFree: 99.69% ok, 0.31% noisy.
- **Decision (frozen for PulseDB):** NOISY = periodicity < 0.5.
- **Caveats:** synthetic noise is white and mostly removed by the bandpass; real MAX30102 corruption (motion, contact loss) is in-band, so revalidate the threshold on real MAX30102 segments with a manual look at accepted/rejected samples. First/last ~1 s may carry filter edge transients. Z-scoring discards absolute amplitude.
- **Mistake and fix:** a PowerShell command (`New-Item common\__init__.py`) was pasted into `common/__init__.py` instead of being run in the terminal, which broke `python -m common...` with a SyntaxError. `__init__.py` must be an empty file.

## 9. Dataset build, loader, and QC bias check

- **Action:** `common/build_dataset.py` runs preprocess() over every PulseDB PPG segment (blocks of 5000) and saves `z_<name>.npy` (float32, z-scored) and `qc_<name>.npy`. `common/dataset.py::load(split)` returns segments, kept indices and metadata for train/val/calfree/aami, dropping QC failures; train/val use the saved patient lists. `common/qc_bias.py` checks whether rejection is biased.
- **Why:** preprocessing once on disk makes all model code (features, ML, DL) use identical inputs and avoids repeating a 10-minute step.
- **Result (verified):** QC counts, all "noisy", none flat/saturated/beatless: AAMI_Test 655 ok / 11 rejected (1.65%) | CalFree 57,440 ok / 160 rejected (0.28%) | Train 457,588 ok / 7,892 rejected (1.70%). After QC and the split: train 388,451 segments / 1099 patients | val 69,137 / 194 | calfree 57,440 / 144 | aami 655 / 114 (lost 2 of 116 patients; still above the 85-subject AAMI minimum).
- **Bias check (verified), rejected vs kept:** Train age 71.5 vs 58.8, SBP 109.2 vs 115.6; CalFree age 71.1 vs 58.1; AAMI_Test age 69.1 vs 57.1. SBP SD kept vs all: 18.9/18.9 (Train), 18.7/18.7 (CalFree), 30.6/30.9 (AAMI_Test). Rejection is concentrated in whole patients: Train has 29 patients with >20% rejected (top rates 0.82-0.94); CalFree none above 18%; AAMI_Test 3 patients (two 100%, one 75%).
- **Interpretation:** my age criterion (within 2 years) was NOT met, but label variance is unchanged and few segments are affected. Hypothesis (unverified): rejected patients have irregular rhythm or weak pulse, which lowers periodicity. Limitation for the paper: models are trained and tested on regular-rhythm patients.
- **Decision:** keep periodicity threshold 0.5. QC effect is reported as an ablation (`load(split, qc_ok=False)`).

## 10. Metrics module (common/metrics.py)

- **Action:** one `evaluate_bp` for every model: MAE, RMSE, mean error (ME), SD of error, Pearson r, simplified AAMI pass/fail (|ME| <= 5 and SD <= 8), mean-predictor MAE of the same set and % gain over it, per-patient averages (pat_MAE, pat_ME, pat_SD), plus a Bland-Altman plot function. `common/baseline_report.py` prints the mean predictor on QC-filtered val/CalFree/AAMI_Test.
- **Why:** MAE alone is meaningless without the baseline of the same set; per-patient numbers prevent patients with many segments from dominating; AAMI is simplified because ISO 81060-2 adds a per-subject criterion (verify against the standard; pat_SD is the quantity for it).
- **Result (verified):** mean predictor on QC-filtered sets (SBP / DBP MAE): val 14.11 / 9.47 | CalFree 14.94 / 9.43 | AAMI_Test 29.26 / 17.47. Gain +0.0% and r ~ 0 everywhere, so metrics.py passes its self-test. Train mean SBP 115.7, DBP 62.9.
- **Interpretation:** QC barely changed the baselines. AAMI_Test mean-predictor ME is -19.1 SBP / -12.7 DBP: the set is shifted toward high BP relative to Train, so models will regress toward ~116 mmHg there (expected; report it).
- **Bug found by the self-test:** r printed 0.00 instead of nan for constant predictors (float noise in SD). Fix: in `error_stats`, test `p.std() > 1e-9` instead of `> 0`.

## 11. Team handoff

- **Action:** `common/README.md` documents loading, rules and targets; teammates only need `data/processed/` (`z_*.npy`, `qc_*.npy`, `meta_*.csv`, ~2.6 GB), not the 13 GB .mat files.
- **Rules given:** never re-preprocess; train on train, tune on val, touch test sets only for final numbers; CalBased_Test and AAMI_Cal are excluded; targets to beat on CalFree: SBP 14.94 / DBP 9.43.

## 12. QC rejection check: irregular rhythm vs noise
- **Action:** `common/qc_rejected_look.py` plots segments from the four most-rejected Train patients (2 rejected + 1 kept each) and compares peak-interval variability (CV) and periodicity of rejected (heavy patients) vs kept segments (1000 random each).
- **Result (verified):** top patients: p005903 (age 92, 94% rejected), p002399 (76, 94%), p003229 (69, 91%), p000263 (74, 84%), 360 segments each. Rejected: interval CV median 0.22, periodicity median 0.36. Kept: interval CV 0.01, periodicity 0.97. In the 12 plotted segments the pulses are sharp and clearly visible but differ from each other (observed by Ishaq).
- **Interpretation:** hypothesis supported, not proven: the rejected segments look like clean pulses with irregular timing/shape (consistent with irregular rhythm), not noise. Alternatives not excluded: strong reflected waves in older arteries, respiratory amplitude variation. Conclusive test (not done): ECG channel R-R irregularity for these patients.
- **Decision:** no code change; threshold stays 0.5. In the paper call the rule "low periodicity / irregular rhythm", not "noise", and state as a limitation that results apply to regular-rhythm pulses and mostly exclude elderly arrhythmic patients.
- **Implication for MAX30102:** the rule cannot distinguish irregular rhythm from corruption; manually inspect rejected MAX30102 segments.

## 13. Demographics-only Ridge baseline (models/ridge_demographics.py)
- **Action:** Ridge on age, BMI, sex (standardised), alpha from {0.01, 1, 100, 10000} chosen on val MAE; run twice (train on all ages, train on age >= 18). No PPG used.
- **Why:** gives the second baseline every PPG model must beat; first full run of load -> model -> metrics.
- **Result (verified), CalFree, all-ages training:** SBP MAE 14.86 vs mean-pred 14.94 (+0.6%, r 0.10); DBP 9.30 vs 9.43 (+1.3%, r 0.15). Adults-only training/eval: SBP 14.89 vs 14.94 (+0.3%), DBP 9.21 vs 9.39 (+2.0%). AAMI_Test: no gain (-0.0% to -0.6%), ME stays about -19 SBP / -12 DBP.
- **Coefficients per +1 SD [age, bmi, male], all ages:** SBP [1.55, 0.63, 0.52]; DBP [-1.62, 1.11, 0.22]. Signs match physiology (SBP rises, DBP falls with age).
- **Interpretation:** demographics explain about 1% (SBP) and 2% (DBP) of variance across patients. If the old RF's ~10% gain was real it came from PPG features, not demographics. AAMI_Test error is a distribution shift, not a model flaw. Bar for PPG models on CalFree: SBP 14.86 / DBP 9.30.
- **Caveats:** (1) the age filter was applied to the test sets too, so the all-ages vs adults-only blocks use different test populations and the ablation is not clean; no conclusion about the age filter. (2) best alpha = largest grid value, immaterial (3 features, ~390k rows, Ridge ~ OLS). (3) no significance test; with 144 test patients a ~1% gain may be noise (patient-level bootstrap not yet done).

## Open questions

- Cuff device (borrow vs buy) and ethics approval for recording human subjects.
- Handling of failed notch detection (p_sys_area, p_refl failed on ~14% of old segments): choose one rule (drop vs impute), implement in `common/`.
- Age filter for Train (children present): ablation with and without.
- Shared Python version for the team (DL stack compatibility).
- Verify against the PulseDB paper: segments pre-cleaned, PPG band-limited and min-max scaled.
- Revalidate QC thresholds on real MAX30102 recordings.

## Next steps

1. Firmware (FIFO + INT + two-task USB streaming) in parallel with teammates' work.
2. Demographics-only Ridge baseline (age, BMI, gender), then Ridge/RF on Sooryaa's features.
3. Sooryaa: `features/`. Shreeman: DL loader and models.
4. Cuff device and ethics decide whether conditions (b) own data only and (c) pretrain + fine-tune are possible.
