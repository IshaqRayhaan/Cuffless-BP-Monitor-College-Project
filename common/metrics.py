# Metrics for BP estimation: one function for every model, with the mean-predictor baseline.
# Per segment and per patient (segments of one patient are correlated, so both are reported).
import numpy as np, pandas as pd

def error_stats(y, p):
    e = p - y
    r = np.corrcoef(y, p)[0, 1] if p.std() > 1e-9 else np.nan     # undefined for constant predictors
    return {"n": len(e), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "ME": e.mean(), "SD": e.std(ddof=1), "r": r}

def aami_pass(me, sd):
    """Simplified AAMI: |mean error| <= 5 and SD <= 8 mmHg (full ISO 81060-2 has extra per-subject rules)."""
    return abs(me) <= 5 and sd <= 8

def evaluate(y, p, patients, train_mean):
    s = error_stats(y, p)
    s["AAMI"] = aami_pass(s["ME"], s["SD"])
    base = error_stats(y, np.full(len(y), train_mean, dtype=float))
    s["base_MAE"], s["MAE_gain_%"] = base["MAE"], 100 * (1 - s["MAE"] / base["MAE"])
    g = pd.DataFrame({"pat": patients, "e": p - y, "ae": np.abs(p - y)}).groupby("pat").mean()
    s.update(n_patients=len(g), pat_MAE=g["ae"].mean(), pat_ME=g["e"].mean(), pat_SD=g["e"].std(ddof=1))
    return s

def evaluate_bp(meta, pred, train_means):
    """meta: DataFrame (sbp, dbp, patient) aligned with pred (n, 2). Returns {'sbp': {...}, 'dbp': {...}}."""
    return {t: evaluate(meta[t].to_numpy(float), pred[:, k], meta["patient"].to_numpy(), train_means[t])
            for k, t in enumerate(("sbp", "dbp"))}

def show(name, res):
    for t, s in res.items():
        print(f"{name} {t.upper()}: MAE {s['MAE']:.2f} (mean-pred {s['base_MAE']:.2f}, gain {s['MAE_gain_%']:+.1f}%)"
              f" RMSE {s['RMSE']:.2f} ME {s['ME']:+.2f} SD {s['SD']:.2f} r {s['r']:.2f}"
              f" | per-patient MAE {s['pat_MAE']:.2f} | AAMI {'PASS' if s['AAMI'] else 'FAIL'}")

def bland_altman(y, p, path, title="", max_points=5000):
    """Saves a Bland-Altman plot: (true+pred)/2 vs error, with bias and +-1.96 SD lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, m = p - y, (p + y) / 2
    sel = np.random.default_rng(0).choice(len(e), min(max_points, len(e)), replace=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(m[sel], e[sel], s=2, alpha=0.3)
    for v in (e.mean(), e.mean() + 1.96 * e.std(), e.mean() - 1.96 * e.std()):
        ax.axhline(v, color="r", lw=0.8)
    ax.set_xlabel("mean of true and predicted (mmHg)"); ax.set_ylabel("predicted - true (mmHg)")
    ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=110)