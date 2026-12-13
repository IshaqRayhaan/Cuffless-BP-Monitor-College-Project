import numpy as np
import os

print("="*70)
print("DATA VALIDATION REPORT")
print("="*70)

out_dir = r'D:\P2BL\ML\data\processed'

# Load .npz files
print("\n[1] Loading .npz files...")
train = np.load(os.path.join(out_dir, 'train_data.npz'))
test = np.load(os.path.join(out_dir, 'test_data.npz'))

train_sig = train['signals']
train_sbp = train['sbp']
train_dbp = train['dbp']

test_sig = test['signals']
test_sbp = test['sbp']
test_dbp = test['dbp']

print(f"  ✓ Loaded successfully")

# Check shapes
print("\n[2] Verifying shapes...")
assert train_sig.shape == (400608, 2, 1250), f"Train signals shape wrong: {train_sig.shape}"
assert test_sig.shape == (48993, 2, 1250), f"Test signals shape wrong: {test_sig.shape}"
assert len(train_sbp) == 400608 and len(train_dbp) == 400608
assert len(test_sbp) == 48993 and len(test_dbp) == 48993
print(f"  ✓ All shapes correct")

# Check for NaNs
print("\n[3] Checking for NaNs...")
nan_train_sig = np.isnan(train_sig).sum()
nan_train_sbp = np.isnan(train_sbp).sum()
nan_train_dbp = np.isnan(train_dbp).sum()

nan_test_sig = np.isnan(test_sig).sum()
nan_test_sbp = np.isnan(test_sbp).sum()
nan_test_dbp = np.isnan(test_dbp).sum()

if nan_train_sig + nan_train_sbp + nan_train_dbp + nan_test_sig + nan_test_sbp + nan_test_dbp > 0:
    print(f"  ✗ Found NaNs!")
else:
    print(f"  ✓ No NaNs")

# Check BP ranges
print("\n[4] Checking BP ranges (SBP 80–180, DBP 50–120)...")

sbp_train_out = ((train_sbp < 80) | (train_sbp > 180)).sum()
dbp_train_out = ((train_dbp < 50) | (train_dbp > 120)).sum()

sbp_test_out = ((test_sbp < 80) | (test_sbp > 180)).sum()
dbp_test_out = ((test_dbp < 50) | (test_dbp > 120)).sum()

if sbp_train_out + dbp_train_out + sbp_test_out + dbp_test_out > 0:
    print(f"  ✗ Outliers found!")
else:
    print(f"  ✓ All BP in valid ranges")

# Statistics
print("\n[5] Data statistics...")
print(f"\n  TRAIN:")
print(f"    Segments: {len(train_sbp)}")
print(f"    SBP: {train_sbp.min():.1f}–{train_sbp.max():.1f}, mean={train_sbp.mean():.1f}, std={train_sbp.std():.1f}")
print(f"    DBP: {train_dbp.min():.1f}–{train_dbp.max():.1f}, mean={train_dbp.mean():.1f}, std={train_dbp.std():.1f}")
print(f"    Signal range: [{train_sig.min():.3f}, {train_sig.max():.3f}]")

print(f"\n  TEST:")
print(f"    Segments: {len(test_sbp)}")
print(f"    SBP: {test_sbp.min():.1f}–{test_sbp.max():.1f}, mean={test_sbp.mean():.1f}, std={test_sbp.std():.1f}")
print(f"    DBP: {test_dbp.min():.1f}–{test_dbp.max():.1f}, mean={test_dbp.mean():.1f}, std={test_dbp.std():.1f}")
print(f"    Signal range: [{test_sig.min():.3f}, {test_sig.max():.3f}]")

# Summary for Shreeman
print("\n" + "="*70)
print("READY FOR ENCODER TRAINING")
print("="*70)
print(f"\nLoad in Python:")
print(f"  import numpy as np")
print(f"  train = np.load('train_data.npz')")
print(f"  test = np.load('test_data.npz')")
print(f"  ")
print(f"  train_signals = train['signals']  # shape: {train_sig.shape}")
print(f"  train_sbp = train['sbp']          # shape: {train_sbp.shape}")
print(f"  train_dbp = train['dbp']          # shape: {train_dbp.shape}")
print(f"  ")
print(f"  test_signals = test['signals']    # shape: {test_sig.shape}")
print(f"  test_sbp = test['sbp']            # shape: {test_sbp.shape}")
print(f"  test_dbp = test['dbp']            # shape: {test_dbp.shape}")

print("\n" + "="*70)