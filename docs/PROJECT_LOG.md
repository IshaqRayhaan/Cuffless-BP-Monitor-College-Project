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

## 14. Firmware: toolchain and hardware facts
- **Action:** installed arduino-cli 1.6.0 and the esp32:esp32 core 3.3.11 (board target: ESP32 Dev Module, FQBN esp32:esp32:esp32); the board shows as COM3. Firmware development in Arduino IDE 2 (learning choice); the CLI remains available for scripted builds.
- **Hardware (verified with esptool 5.3.1):** ESP32-D0WD-V3 rev v3.1, dual core at 240 MHz, 4 MB flash (3.3 V), MAC 04:b2:47:82:4a:d0. Dual core confirms the two-core FreeRTOS design (reader task on one core, sender on the other) is possible.
- **Planned wiring:** MAX30102 VIN->3V3, GND->GND, SDA->GPIO21, SCL->GPIO22, INT->GPIO19 (input, internal pull-up; GPIO19 is not a strapping pin).
- **Plan:** (1) I2C check, part ID 0x15 at 0x57; (2) poll FIFO at 100 Hz; (3) INT pin + two tasks; (4) serial protocol + Python logger writing the CSV format; (5) SD backup when the module arrives.
- **Result of step 1:** (append when run)
- **Hardware facts (verified by Ishaq):** MAX30102 header order (labels on the underside): VIN, SCL, SDA, INT, IRD, RO, GND. INT pin exists, so the interrupt design stands. ESP32 DevKit has 38 pins; P19, GND, P21, RX, TX, P22 are consecutive on one column (RX/TX sit between SDA and SCL: wire by label, never by position).
- **Wiring decision:** female jumper wires with labelled tape flags (no breadboard, because the labels are on the underside). VIN->3V3, GND->GND, SDA->P21, SCL->P22, INT->P19; IRD and RO unconnected. Power-up order: GND first, VIN last.
- **Result of step 1 (verified):** I2C scan finds one device at 0x57 and part ID reads 0x15 (matches the MAX30102 datasheet). Wiring, power and the I2C bus work.
- **Step 2 (firmware/step2_fifo_poll):** sensor config: soft reset, SpO2 mode (Red + IR), 100 sps, 18-bit (411 us pulse), ADC range 4096 nA, LED current 0x24 (~7 mA, to be tuned), FIFO rollover OFF. Reads the FIFO in chunks of 18 samples (Wire buffer limit), Red first then IR. Poll every 100 ms.
- **Why:** rollover off makes the sensor's overflow counter a hardware dropped-sample detector; lost count is added to sample_idx (gap after the batch, since lost samples are the newest). Part of the design reasoning: separate statements for byte reads because C++ leaves operand evaluation order undefined.
- **Result of step 2 (verified):** captures via tools/capture_serial.py (12 s, 100 Hz). Device-reported rate 99.5-100.6 Hz, "lost so far 0" in both runs; 1177 samples in about 11.8 s = about 99.7 Hz from timestamps. No finger: Red 961, IR 724 at start (dark baseline). Finger: last sample Red 94,040, IR 123,503 (about 47% of the 18-bit ceiling 262,143, so LED current 0x24 is adequate). Detrended IR plot shows a pulse ripple (observed by Ishaq).
- **Open check:** confirm IR max < 262143 and 0 ceiling samples in finger.csv (one-liner above).
- **Tooling note:** the capture script failed with "no samples received" when the sketch was left in PLOT_MODE (prints IR:value, no commas) and, on some setups, because pyserial toggles DTR/RTS (ESP32 reset/boot pins); the script keeps DTR/RTS low when opening the port.
- **Result of step 2 (closing check, verified):** finger.csv: IR min 58,191, max 126,229, 0 samples at the 18-bit ceiling (262,143) for IR and Red. Not saturated; the large swing is baseline drift from contact/pressure, handled by detrending.

## 15. Firmware step 3: interrupt + two tasks (firmware/step3_two_tasks)
- **Action:** almost-full interrupt enabled (INT_EN1 = 0x80, FIFO_A_FULL = 0x0F, believed 17 samples = about 170 ms). ISR only notifies the reader task. Reader (core 1, priority 3) is the only I2C user: waits for the notification (250 ms fallback timeout), reads status (releases INT), drains the FIFO, timestamps the batch with micros(), pushes samples to a 400-sample queue, tracks sensor overflow (rollover off) and queue drops, adds both to the sample index so gaps are visible. Sender (core 0, priority 1) is the only Serial user: drains the queue into a buffer and writes CSV; prints a "# stats" line every 2 s.
- **Why:** the sensor FIFO overflows in about 320 ms; USB (and later SD) writes can stall longer, so reading must never wait on output. A queue between two single-owner tasks needs no locks; the timeout fallback keeps data safe even if the interrupt fails, and the int/timeouts counters show which path is working.
- **Prediction to verify:** int about 5.9 per second, timeouts 0, sensor_lost 0, q_drops 0.
- **Result:** (append after running tests 1 and 2)
- **Result of step 3, test 1 (verified, 12 s, finger):** 1182 samples, idx gaps 0, device rate 99.7 Hz, sensor_lost 0, q_drops 0, timeouts 0 (timestamp-based rate 101.1 Hz is inflated because 17 samples share a batch timestamp). IR 58,243-138,918, Red 58,172-107,365: first sample is low (about 58k) and rises, so the first seconds are a settling transient (discard them in analysis).
- **Failed prediction:** int count rose about 68,500 per 2 s = about 34,000 interrupts/s (predicted about 12 per 2 s). The reader never waited, so it behaved as a 1 kHz poller. Data stayed correct, but the interrupt design was not working.
- **Hypothesis (unconfirmed):** noise/crosstalk on the INT wire (weak internal pull-up, next to SDA/SCL) creates a feedback loop with the I2C reads. **Fix:** detach the interrupt while the reader uses I2C, 60 ms blackout after each service, discard edges counted meanwhile, re-attach and check whether the pin is already low; wait timeout 200 ms (60 + 200 < 320 ms overflow). New counters: wakes, edges, false wakes. Expected: wakes about 12 per 2 s, edges about wakes, false about 0. If edges >> wakes: hardware (pull-up resistor / wiring).
- **Result of test 2 (stall):** capture printed "no samples received" (cause unknown); the capture script now prints the first raw lines it saw.
- **Result of step 3b (blackout fix), verified, 12 s with finger: FAILED on data quality.** Interrupt side improved: edges == wakes, false wakes 0, timeouts 0-1 (storm gone, which fits the noise hypothesis). But: output rate 170/222/132 Hz (sensor makes 100 sps), idx span 1,937 vs 1,903 rows received (sensor_lost = 1), 3 idx gaps, IR/Red max 262,143 (all 18 bits set) and Red min 32,767 (2^15-1), values absent in step 2 (IR max 126,229, 0 ceiling samples). wakes ran 1.3-2x above the predicted 12 per 2 s.
- **Lesson:** test 1 of step 3 passed on data only because the interrupt storm made every batch tiny; the 17+ sample (100+ byte) bursts were first exercised in 3b. A passing test must exercise the path it claims to verify.
- **Next:** tools/analyze_capture.py on step3b.csv (batch sizes and spacing, impossible values, duplicates, gaps) to find the cause before changing firmware. Step 2 stays the known-good reference.
- **Result of step 3b (blackout fix), verified, 12 s with finger: FAILED on data quality.** Interrupt side improved: edges == wakes, false wakes 0, timeouts 0-1 (storm gone, which fits the noise hypothesis). But: output rate 170/222/132 Hz (sensor makes 100 sps), idx span 1,937 vs 1,903 rows received (sensor_lost = 1), 3 idx gaps, IR/Red max 262,143 (all 18 bits set) and Red min 32,767 (2^15-1), values absent in step 2 (IR max 126,229, 0 ceiling samples). wakes ran 1.3-2x above the predicted 12 per 2 s.
- **Lesson:** test 1 of step 3 passed on data only because the interrupt storm made every batch tiny; the 17+ sample (100+ byte) bursts were first exercised in 3b. A passing test must exercise the path it claims to verify.
- **Next:** tools/analyze_capture.py on step3b.csv (batch sizes and spacing, impossible values, duplicates, gaps) to find the cause before changing firmware. Step 2 stays the known-good reference.
- **Correction (step 3 log):** the "lesson" that test 1 passed only because the interrupt storm made batches tiny was a HYPOTHESIS, not a result. Not yet tested.
- **Step 3b analysis (partial output, verified):** corrupted samples come in runs of all-ones values: idx 64 = (Red 65,535, IR 262,143), idx 65-67 = (262,143, 262,143), idx 68 normal and continuous with idx 63 (so the sensor signal was fine; the bytes read were junk, 0xFF-like). Another run at idx 90-95. idx jumps 2, 3, 32 = 34 missing rows (= 1,937 span - 1,903 received), but cumulative sensor_lost = 1 and q_drops = 0, so at least 33 missing rows are not explained by any counter. 658 consecutive duplicate (Red, IR) pairs of 1,903 rows (about a third): stale or repeated data.
- **Next experiment (step 3c):** same two-task firmware with USE_INT = false (reader polls every 100 ms) to separate the interrupt path from the rest. If corrupted anyway: test Wire clock 100 kHz.
- **Step 3b analysis (complete, verified):** 98 batches; 51 have exactly 17 samples at 170 ms spacing (confirms FIFO_A_FULL = 0x0F means 17 samples, about 170 ms). The rest have impossible sizes for their spacing (19 samples after 63 ms, 24 after 64 ms, 29 after 65 ms; only about 6 new samples exist in 64 ms at 100 Hz). 785 of 1,903 rows (41%) are suspicious (all-ones values 262,143 / 65,535). Last batches: a 32-sample batch after 428 ms = real FIFO overflow (reader away longer than 320 ms), matching the idx jump of 32.
- **Corrections:** (1) the 658 consecutive duplicate pairs are mostly the all-ones runs themselves, not a separate stale-read effect. (2) The earlier claim "at least 33 rows unexplained by counters" was wrong: only the last three stats lines (printed every 2 s) were seen and they predate the final gap.
- **Hypothesis (unconfirmed):** some burst reads return junk (all-ones, the idle bus level) and do not drain the FIFO; the FIFO stays above threshold, INT stays low, and the reader wakes again when the 60 ms blackout ends (about 64 ms spacing). Test: step 3c, USE_INT = false (polling inside the two-task design); if still corrupted, Wire clock 100 kHz.
- **Result of experiment A (step 2b = step 2 + INT_EN1 0x80 + status reads, no tasks, no attached interrupt), verified, finger: CORRUPTED.** 51 samples only (stream stopped after 0.49 s, cause unknown), 33 suspicious rows (all-ones from idx 1), batch sizes 20/3/18/10 after about 100 ms (impossible at 100 Hz; batch sizes come from FIFO pointer registers, so register reads were junk too, not only the data). Conclusion: enabling the sensor interrupt/status reads triggers the failure; task structure and serial buffering are not the cause.
- **Hypothesis (unconfirmed):** the INT wire or its pin interferes with the I2C bus (mis-seated or bridged jumper next to SDA, wrong pad, or loading); invisible in step 2 because INT never asserted. Consistent with the earlier measurement of about 34,000 pin interrupts/s on GPIO19 in step 3, which is about the scale of I2C edge traffic.
- **Next experiment:** step 2b unchanged with the INT jumper removed from the sensor. Clean = wiring fault on INT. Corrupted = sensor behaviour with interrupt enabled; plan B: two-task design with timer polling and no INT pin.
- **Result of experiment A with the INT jumper removed (step 2b, interrupt enabled in sensor, verified, finger): MUCH BETTER, NOT CLEAN.** 1,243 samples over the full 12 s (the 0.5 s stop is gone), idx gaps 0, 102 of 119 batches are 10 samples at 100 ms, but 60 of 1,243 rows (4.8%) are all-ones junk in short bursts (idx 294-298, 619-622, 877...). At idx 294 Red is normal (97,760) while IR is already 262,143: a burst read that starts fine and then returns an undriven bus (interpretation, unconfirmed). Odd batch sizes (19, 20, 22, 25) and one 128.8 Hz stats line come from the bursts.
- **Summary of runs:** step 2 (INT disabled, wire attached): clean. Step 2b (INT enabled, wire attached): about 65% junk, stream stopped. Step 2b (INT enabled, wire removed): 4.8% junk. So the INT wire is a major contributor; a smaller residual effect remains. Candidates: sensor interrupt enable, the extra status read added in 2b, disturbed wiring.
- **Next experiment C:** step 2b with INT_EN1 = 0x00 (extra status read kept), wire still off. Clean = interrupt enable disturbs reads, adopt plan B (two tasks, polling every 100 ms, interrupt disabled; 3x margin on the 320 ms FIFO overflow). Still junk = status read or wiring; check wires, try Wire.setClock(100000).
- **Result of experiment C (step 2b with INT_EN1 = 0x00, INT jumper assumed still off, extra status reads kept), verified, finger: CORRUPTED.** 1,625 samples, 509 suspicious rows (31%), 6 idx gaps (jumps 129, 6, 3, 11, 2, 129), sensor_lost 274, erratic batch sizes (1 to 32). First junk at idx 39 (Red 122,367, IR 262,143) in a normal-sized batch. Enabling the sensor interrupt is NOT the cause.
- **Retractions:** (1) "the sensor interrupt enable disturbs the reads": refuted. (2) "the INT wire is a major contributor": not supported: 2b (interrupt on, wire off) 4.8% junk vs 2c (interrupt off, wire off) 31%, the opposite of what an interrupt effect predicts; run-to-run variation is large, so single runs cannot decide.
- **Pattern that fits all runs (correlation only):** the three clean runs (step 2) never read the INT status register; every corrupted run (2b, 2c, 3, 3b, 3c) reads it each poll. Alternatives: any extra I2C transaction disturbs the bus; or the bus is marginal at 400 kHz and runs vary.
- **Next experiment:** firmware/diag_variants: variants A plain (step 2 reads), B +INT status read per poll, C +part-ID read per poll, D plain at 100 kHz; 20 s each, twice, finger on sensor, INT jumper off; reports samples, junk (red or ir == 0x3FFFF) and sensor_lost per block. Decision rules: A clean + B junky = status read is the trigger; B clean + C junky = any extra transaction; A and D both junky = marginal bus (wiring, pull-ups, power); D clean + A junky = 400 kHz.
- **Note:** the interrupt-driven design was an optimisation; a reader task polling every 100 ms (3x margin on the 320 ms FIFO overflow) meets the actual requirement (never overflow, never wait on output).
- **Result of diag_variants (verified, INT jumper off, finger, 8 blocks of 20 s): ALL CLEAN.** Every block: 1,984 samples (about 99.2 Hz), junk 0, sensor_lost 0, for A plain, B +INT status read, C +part-ID read, D plain at 100 kHz, each repeated twice. Refuted: (1) the INT status read triggers the junk; (2) any extra I2C transaction triggers it; (3) the bus is marginal at 400 kHz. The pattern "every junky run reads INT status" was correlation and is retracted.
- **Unexplained discrepancy:** the clean diag sketch and the junky sketches (2b, 2c, 3, 3b, 3c) issue the same sensor reads. Remaining differences: per-sample serial printing during sampling, immediate init at boot vs 10 s later, task structure, and uncontrolled factors (finger contact, ambient light, whether the INT jumper was off in each run; never confirmed for 2c). Single runs have large run-to-run variation (4.8% to 65% junk), so repeat runs are needed before concluding anything.
- **Next:** step 3e = two tasks, reader polls every 100 ms with vTaskDelayUntil, no INT pin, no status reads (reads identical to diag A), junk counted in firmware (red or ir == 0x3FFFF) and shown in "# stats". Two 60 s captures with finger. Both clean: design verified, proceed to stall test (STALL_TEST_MS = 300) and the serial protocol. Junk in either: bisect by adding tasks / per-sample printing / boot-time init to diag. One clean, one junky: intermittent; design around it with a sanity filter in the reader.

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
