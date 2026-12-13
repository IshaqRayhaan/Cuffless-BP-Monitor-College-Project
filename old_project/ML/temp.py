import pandas as pd, joblib

tr = pd.read_parquet("feats_train.parquet")
te = pd.read_parquet("feats_test.parquet")
print(tr.shape, te.shape)
print(tr.columns.tolist())
print(tr.isna().sum()[lambda s: s > 0])

# subject ID? (needed to confirm the split ratio)
idc = [c for c in tr.columns if "subj" in c.lower() or "patient" in c.lower() or c.lower().endswith("id")]
print("id cols:", idc)
if idc:
    n_tr, n_te = tr[idc[0]].nunique(), te[idc[0]].nunique()
    print(n_tr, n_te, "test share =", n_te / (n_tr + n_te))
    print("overlap:", len(set(tr[idc[0]]) & set(te[idc[0]])))   # must be 0

cols = joblib.load("student_cols.pkl"); print(cols, len(cols))
m = joblib.load("student_sbp.pkl"); print(type(m))