"""Time-ordered validation. Writes outputs/cv_results.csv."""
import numpy as np, pandas as pd
from freight import Context, make_features, FreightModel
tr = pd.read_csv("data/train_test.csv", parse_dates=["date"]); va = pd.read_csv("data/validation.csv", parse_dates=["date"])
ctx = Context(tr, va); F = make_features(tr, ctx); F["y"] = np.log(F.posted_rate)
# each test trains on earlier months and predicts the next two months, like the real task
folds = [("Jan-Apr to May-Jun", "2025-04-30", "2025-05-01", "2025-06-30"),
         ("Jan-Jun to Jul-Aug", "2025-06-30", "2025-07-01", "2025-08-31"),
         ("Jan-Aug to Sep-Oct", "2025-08-31", "2025-09-01", "2025-10-31")]
def m(y, p):
    a, f = np.exp(y), np.exp(p); e = np.abs(a - f)
    return dict(MAE=e.mean(), MAPE=100 * (e / a).mean(), RMSE=np.sqrt((e ** 2).mean()), R2=1 - ((a - f) ** 2).sum() / ((a - a.mean()) ** 2).sum())
rows = []
for name, tend, vs, ve in folds:
    T = F[F.date <= tend]; V = F[(F.date >= vs) & (F.date <= ve)]
    mod = FreightModel().fit(T, T.y.values); p = mod.predict_log(V)
    ok = np.abs(V.y - p) < 0.5                      # rows with a good rate
    for lab, mask in [("all rows", np.ones(len(V), bool)), ("good rows", ok.values)]:
        rows.append(dict(fold=name, subset=lab, n_train=int(mod.keep_.sum()), n_valid=int(mask.sum()), **m(V.y[mask], p[mask])))
out = pd.DataFrame(rows); out.to_csv("outputs/cv_results.csv", index=False)
print(out.round(2).to_string(index=False))
print(out.groupby("subset")[["MAE", "MAPE", "RMSE", "R2"]].mean().round(2))
