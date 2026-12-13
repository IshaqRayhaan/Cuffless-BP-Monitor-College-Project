# Demographics-only Ridge baseline (age, BMI, sex): no PPG used at all.
# Any PPG model must beat this, not just the mean predictor. Alpha is tuned on val patients.
import numpy as np, joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common.dataset import load
from common.metrics import evaluate_bp, show

COLS, ALPHAS = ["age", "bmi", "male"], [0.01, 1, 100, 10000]

def get(split, age_min):
    m = load(split)["meta"]
    m = m[m["age"] >= age_min]
    return m, m[COLS].to_numpy(float), m[["sbp", "dbp"]].to_numpy(float)

for age_min in (0, 18):                      # all ages vs adults only (ablation)
    print(f"\n=== training ages >= {age_min} ===")
    tr, Xtr, ytr = get("train", age_min)
    va, Xva, yva = get("val", age_min)
    means = {"sbp": ytr[:, 0].mean(), "dbp": ytr[:, 1].mean()}

    best = None                              # pick alpha by val MAE (SBP + DBP)
    for a in ALPHAS:
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr)
        mae = np.abs(mdl.predict(Xva) - yva).mean(axis=0).sum()
        if best is None or mae < best[0]:
            best = (mae, a, mdl)
    _, alpha, mdl = best
    print("best alpha:", alpha)
    print("coef per +1 SD [age, bmi, male] (SBP):", mdl[-1].coef_[0].round(2))
    print("coef per +1 SD [age, bmi, male] (DBP):", mdl[-1].coef_[1].round(2))

    for s in ("val", "calfree", "aami"):
        m, X, _ = get(s, age_min)
        show(f"ridge-demo {s}", evaluate_bp(m, mdl.predict(X), means))
    joblib.dump({"model": mdl, "cols": COLS, "train_means": means}, f"models/ridge_demo_age{age_min}.joblib")