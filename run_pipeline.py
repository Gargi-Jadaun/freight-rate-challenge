"""Train on all labeled data, then predict the validation file and the December chart file."""
import numpy as np, pandas as pd
from freight import Context, make_features, FreightModel
tr = pd.read_csv("data/train_test.csv", parse_dates=["date"]); va = pd.read_csv("data/validation.csv", parse_dates=["date"])
ctx = Context(tr, va)
F = make_features(tr, ctx); model = FreightModel().fit(F, np.log(F.posted_rate.values))
print(f"trained on {model.keep_.sum():,} of {len(F):,} rows ({(~model.keep_).sum()} wrong rates left out)")

# validation predictions
V = make_features(va, ctx)
tmpl = pd.read_csv("data/validation_predictions_template.csv")
pred = pd.Series(model.predict(V), index=va.load_id)
tmpl["predicted_rate"] = tmpl.load_id.map(pred).round(2)
assert tmpl.predicted_rate.notna().all() and (tmpl.predicted_rate > 0).all()
tmpl.to_csv("validation_predictions.csv", index=False)

# December chart
dec = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
D = make_features(dec.drop(columns="predicted_rate"), ctx)   # market index and quote signal come from the daily averages
dec["predicted_rate"] = model.predict(D).round(2)
dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
dec.to_csv("data/december_chart_inputs.csv", index=False)
print(dec.predicted_rate.describe().round(1).to_dict())
