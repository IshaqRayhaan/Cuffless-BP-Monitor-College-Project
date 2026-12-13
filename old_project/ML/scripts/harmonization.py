import numpy as np
from mat73 import loadmat
import os

print("="*70)
print("HARMONIZATION PIPELINE")
print("="*70)

# Load
print("\n[1/4] Loading VitalDB...")
train_data = loadmat(r'D:\P2BL\ML\data\VitalDB_Train_Subset.mat')
train_sig = train_data['Subset']['Signals'][:, [0, 1], :]
train_sbp = train_data['Subset']['SBP']
train_dbp = train_data['Subset']['DBP']

test_data = loadmat(r'D:\P2BL\ML\data\VitalDB_CalFree_Test_Subset.mat')
test_sig = test_data['Subset']['Signals'][:, [0, 1], :]
test_sbp = test_data['Subset']['SBP']
test_dbp = test_data['Subset']['DBP']

print(f"  Before filter - Train: {train_sig.shape}, Test: {test_sig.shape}")

# Filter outliers
print("\n[2/4] Filtering (SBP 80–180, DBP 50–120)...")

def filter_valid(signals, sbp, dbp):
    valid = (sbp >= 80) & (sbp <= 180) & (dbp >= 50) & (dbp <= 120) & \
            ~np.isnan(signals).any(axis=(1, 2)) & ~np.isnan(sbp) & ~np.isnan(dbp)
    return signals[valid], sbp[valid], dbp[valid]

train_sig, train_sbp, train_dbp = filter_valid(train_sig, train_sbp, train_dbp)
test_sig, test_sbp, test_dbp = filter_valid(test_sig, test_sbp, test_dbp)

print(f"  After filter - Train: {train_sig.shape}, Test: {test_sig.shape}")
print(f"    Train SBP: {train_sbp.min():.0f}-{train_sbp.max():.0f} (mean={train_sbp.mean():.1f})")
print(f"    Train DBP: {train_dbp.min():.0f}-{train_dbp.max():.0f} (mean={train_dbp.mean():.1f})")
print(f"    Test SBP:  {test_sbp.min():.0f}-{test_sbp.max():.0f} (mean={test_sbp.mean():.1f})")
print(f"    Test DBP:  {test_dbp.min():.0f}-{test_dbp.max():.0f} (mean={test_dbp.mean():.1f})")

# Save
print("\n[3/4] Saving .npz...")
out_dir = r'D:\P2BL\ML\data\processed'
os.makedirs(out_dir, exist_ok=True)

np.savez(os.path.join(out_dir, 'train_data.npz'), 
         signals=train_sig, sbp=train_sbp, dbp=train_dbp)
np.savez(os.path.join(out_dir, 'test_data.npz'), 
         signals=test_sig, sbp=test_sbp, dbp=test_dbp)

print(f"  ✓ Saved")

print("\n" + "="*70)
print("READY FOR SHREEMAN")
print("="*70)
print(f"Train: {train_sig.shape}")
print(f"Test:  {test_sig.shape}")