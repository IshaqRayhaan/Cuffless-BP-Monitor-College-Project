# Prints how many patients are shared between every pair of PulseDB subsets.
# Train vs test must be 0, otherwise "subject-wise" claims in the paper would be false.
import itertools
import pandas as pd

names = ["VitalDB_Train_Subset", "VitalDB_CalFree_Test_Subset",
         "VitalDB_CalBased_Test_Subset", "VitalDB_AAMI_Test_Subset", "VitalDB_AAMI_Cal_Subset"]
short = lambda n: n.replace("VitalDB_", "").replace("_Subset", "")
pats = {n: set(pd.read_csv(f"data/processed/meta_{n}.csv", usecols=["patient"])["patient"])
        for n in names}
for a, b in itertools.combinations(names, 2):
    print(f"{short(a):>10} vs {short(b):<10} shared patients: {len(pats[a] & pats[b])}")