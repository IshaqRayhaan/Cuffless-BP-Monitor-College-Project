# Prints the structure (keys, shapes, dtypes) of a .mat file (HDF5 or legacy).
# Throwaway: used once to confirm real field names before writing the loader.
import os, sys
import h5py

def show(name, obj, depth=0):
    pad = "  " * depth
    if isinstance(obj, h5py.Dataset):
        print(f"{pad}{name}: shape={obj.shape} dtype={obj.dtype}")
    else:
        print(f"{pad}{name}/ (group)")
        if depth < 2:
            for k in obj:
                show(k, obj[k], depth + 1)

path = sys.argv[1]
if not os.path.isfile(path):
    sys.exit(f"File not found: {os.path.abspath(path)}")
print("Size (GB):", round(os.path.getsize(path) / 1e9, 2))

if h5py.is_hdf5(path):
    with h5py.File(path, "r") as f:
        for k in f:
            show(k, f[k])
else:
    from scipy.io import whosmat
    for item in whosmat(path):
        print(item)