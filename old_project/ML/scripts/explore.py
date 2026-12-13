from mat73 import loadmat
import numpy as np

vital_data = loadmat(r'D:\P2BL\ML\data\VitalDB_Train_Subset.mat')

print("VitalDB structure:")
for key in vital_data['Subset'].keys():
    val = vital_data['Subset'][key]
    if isinstance(val, np.ndarray):
        print(f"  {key}: {val.shape} {val.dtype}")
    elif isinstance(val, list):
        print(f"  {key}: list, len={len(val)}")
    else:
        print(f"  {key}: {type(val)}")

# Check signals specifically
signals = vital_data['Subset']['Signals']
sbp = vital_data['Subset']['SBP']
dbp = vital_data['Subset']['DBP']

print(f"\nSignals type: {type(signals)}, shape: {np.array(signals).shape if isinstance(signals, list) else signals.shape}")
print(f"SBP type: {type(sbp)}, shape: {np.array(sbp).shape if isinstance(sbp, list) else sbp.shape}")
print(f"DBP type: {type(dbp)}, shape: {np.array(dbp).shape if isinstance(dbp, list) else dbp.shape}")