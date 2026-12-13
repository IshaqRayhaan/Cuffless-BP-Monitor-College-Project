# Mean-predictor baseline on QC-filtered val/CalFree/AAMI_Test (every model must beat this).
# Also serves as a self-test of common/metrics.py: gain must be 0% and r undefined.
import numpy as np
from common.dataset import load
from common.metrics import evaluate_bp, show

tr = load("train")["meta"]
means = {"sbp": tr["sbp"].mean(), "dbp": tr["dbp"].mean()}
print("train means:", {k: round(v, 1) for k, v in means.items()})
for s in ("val", "calfree", "aami"):
    m = load(s)["meta"]
    pred = np.tile([means["sbp"], means["dbp"]], (len(m), 1))
    show(f"mean-pred {s}", evaluate_bp(m, pred, means))