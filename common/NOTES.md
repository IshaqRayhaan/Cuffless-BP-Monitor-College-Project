## PulseDB layout (verified 2026)
- Signals[:, :, i] = (1250, 3): ch0 ECG, ch1 PPG (already 0-1 scaled), ch2 ABP. We use ch1 only.
- Subset sizes: Train 465,480 | CalFree 57,600 | AAMI_Test 666. Source: VitalDB only (no MIMIC).
- Group key for splits: patient = Subject.split("_")[0].
- Train contains children (age 0.4); loader does not filter; age filter is a split-time option (ablation).
- PPG stored as float32 only (2.3 GB for Train); ECG/ABP never loaded as model input.
- Preprocessing (contract): bandpass 0.5-8 Hz, then per-segment z-score, same code for PulseDB and MAX30102.