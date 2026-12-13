# PROJECT_LOG.md: Action log with reasoning

Purpose: record every action, why it was done, what came out, and how to defend it to examiners.
Also serves as a handoff for starting a new chat and as source material for the paper.
Convention: append new entries at the bottom, never rewrite old ones. If a decision changes, add a new entry that references the old one.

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

- **Action:** moved old code into `old_project/` with `git mv` (history preserved): `ML/`, `ppg_5.6Hz/`, `ESP32_Handoff/`, result PNGs -> `old_project/results/`. Created `common/ features/ models/ dashboard/ data/`. `sooryaa.zip` (a handoff bundle of 3 `.pkl` files) was moved out of the repo. Added `data/`, `*.mat`, `*.parquet`, `*.pkl`, `*.pt`, `*.zip` to `.gitignore`.
- **Why:** a clean layout matching the shared contract; large/binary data must never enter git history (it cannot be removed cleanly later). `git mv` keeps file history for the old-work archive.
- **Result:** commit "restructure: archive old work, add new layout". Git's LF/CRLF warnings are harmless (Windows line-ending conversion); fix with `git config core.autocrlf true`.
- **Gotcha found:** `git mv ML old_project/ML` also carried the ignored `ML/data/` folder with it, which is why the `.mat` files were at `old_project/ML/data/`. Moved them to `data/pulsedb/`.
- **Defend it:** data and code are separated; the archive documents the failed first attempt instead of hiding it.

## 2. Environment

- Python 3.14.x in a venv. `h5py`, `scipy`, `pandas` installed fine.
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
  - PPG appears already min-max scaled to [0, 1] per segment (to be verified for every segment in step 6).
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

## 6. PPG extraction (in progress)

- **Action:** `common/extract_ppg.py` writes `data/processed/ppg_<subset>.npy` (float32, shape (N, 1250)) in blocks of 2000 segments, counting NaN segments and segments not scaled to 0-1. `common/check_spectrum.py` prints power per band (0-0.5, 0.5-8, 8-20, 20-62.5 Hz).
- **Why:** streaming blocks avoids loading 14 GB; the spectrum check tells us whether PulseDB is already low-pass filtered, i.e. how much our own filter will change the data.
- **Result:** (fill in after running)

## Open questions

- Cuff device (borrow vs buy) and ethics approval for recording human subjects.
- Handling of failed notch detection (p_sys_area, p_refl failed on ~14% of old segments): choose one rule (drop vs impute), implement in `common/`.
- Age filter for Train (children present): ablation with and without.
- Shared Python version for the team (DL stack compatibility).

## Next steps

1. Run step 6, record results.
2. Write the split file (patient-wise train/val inside Train; test = CalFree and AAMI_Test).
3. Preprocessing in `common/`: bandpass 0.5-8 Hz + z-score, quality check (flat, clipped, beatless).
4. Metrics module with mean-predictor baseline.
5. Push `common/`, then Sooryaa (features) and Shreeman (DL loader) start.
