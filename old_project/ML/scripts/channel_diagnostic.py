import h5py
import numpy as np
import matplotlib.pyplot as plt

# Load VitalDB
vital_path = r'D:\P2BL\ML\data\VitalDB_Train_Subset.mat'

with h5py.File(vital_path, 'r') as f:
    signals = f['Subset/Signals'][:]  # Shape: (1250, 3, 465480)
    sbp = f['Subset/SBP'][:]
    dbp = f['Subset/DBP'][:]

# Extract 5 random segments
np.random.seed(42)
sample_indices = np.random.choice(signals.shape[2], 5, replace=False)

fig, axes = plt.subplots(5, 3, figsize=(15, 12))
fig.suptitle('VitalDB Channels (1250 samples = 10 sec @ 125 Hz)', fontsize=14, fontweight='bold')

for row, idx in enumerate(sample_indices):
    sbp_val = sbp[0, idx]
    dbp_val = dbp[0, idx]
    title_str = f'Seg {idx} | SBP={sbp_val:.0f}, DBP={dbp_val:.0f}'
    
    for ch in range(3):
        signal = signals[:, ch, idx]
        axes[row, ch].plot(signal, linewidth=0.8)
        axes[row, ch].set_ylabel(f'Ch {ch}', fontweight='bold')
        if row == 0:
            axes[row, ch].set_title(f'Channel {ch}')
        if row == 4:
            axes[row, ch].set_xlabel('Sample')
        axes[row, ch].grid(True, alpha=0.3)
        if ch == 0:
            axes[row, ch].text(-0.35, 0.5, title_str, transform=axes[row, ch].transAxes, 
                             fontsize=9, verticalalignment='center')

plt.tight_layout()
plt.savefig(r'D:\P2BL\ML\scripts\channel_diagnostic.png', dpi=100, bbox_inches='tight')
print("Saved: channel_diagnostic.png")
print("\nVisually inspect the plot:")
print("  - ECG: spiky, rhythmic QRS complexes")
print("  - PPG: smooth pulse wave, lower frequency")
print("  - Unknown: likely respiration or artifact")
plt.show()