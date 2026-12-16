"""Shared feature code and model for the freight rate challenge."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

T0 = pd.Timestamp("2025-01-01")
LINEAR = ["ld", "ld2", "eq_Reefer", "eq_Flatbed", "w", "w_na", "mi", "mi_day", "t", "quote_signal", "qs_day"]
TREE = ["p", "q", "ld", "w", "eq_Reefer", "eq_Flatbed", "short"]


class Context:
    """Lookups built from the features of the train and validation files. They never use the rate.
    They hold the usual distance of each route, the daily average market index and quote signal,
    and a number for each city."""

    def __init__(self, *frames: pd.DataFrame):
        allf = pd.concat([f.drop(columns=["posted_rate"], errors="ignore") for f in frames])
        self.route_dist = allf.groupby(["pickup", "delivery"]).distance.median().rename("route_dist")
        self.daily = allf.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "median"))
        cities = sorted(set(allf.pickup) | set(allf.delivery))
        self.city_id = {c: i for i, c in enumerate(cities)}
        self.weight_median = allf.weight.abs().median()


def make_features(df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["weight"] = d["weight"].abs()  # a negative weight is a sign mistake
    d = d.merge(ctx.route_dist, on=["pickup", "delivery"], how="left")
    d = d.merge(ctx.daily, left_on="date", right_index=True, how="left")
    if "market_index" not in d: d["market_index"] = np.nan
    if "quote_signal" not in d: d["quote_signal"] = np.nan
    d["mi"] = d["market_index"].fillna(d["mi_day"])          # missing market index: use that day's average
    d["quote_signal"] = d["quote_signal"].fillna(d["qs_day"])
    d["route_dist"] = d["route_dist"].fillna(d["distance"])
    d["ld"] = np.log(d.route_dist); d["ld2"] = d.ld ** 2
    d["w_na"] = d.weight.isna().astype(float)
    d["w"] = d.weight.fillna(ctx.weight_median) / 1e4
    d["eq_Reefer"] = (d.equipment == "Reefer").astype(float)
    d["eq_Flatbed"] = (d.equipment == "Flatbed").astype(float)
    d["short"] = (d.distance <= 70.5).astype(float)         # the smallest distance in the data is 70 miles
    d["t"] = (d.date - T0).dt.days.astype(float)             # straight line trend over time
    d["p"] = d.pickup.map(ctx.city_id); d["q"] = d.delivery.map(ctx.city_id)
    return d


class FreightModel:
    """Predicts log rate in two steps: a ridge model, then boosted trees on what is left over."""

    def __init__(self, outlier_k: float = 6.0, seed: int = 0):
        self.k, self.seed = outlier_k, seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y = np.asarray(y, float)
        # Step 1: find wrong rates (about 1.4 percent of rows) and leave them out of training
        first = Ridge(1e-3).fit(X[LINEAR], y)
        res = y - first.predict(X[LINEAR])
        mad = 1.4826 * np.median(np.abs(res - np.median(res)))
        self.keep_ = np.abs(res - np.median(res)) < self.k * mad
        Xc, yc = X[self.keep_], y[self.keep_]
        # Step 2: fit the ridge model, then the trees on its errors
        self.lin_ = Ridge(1e-3).fit(Xc[LINEAR], yc)
        r = yc - self.lin_.predict(Xc[LINEAR])
        cat = [TREE.index("p"), TREE.index("q")]
        self.gb_ = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features=cat,
                                                 random_state=self.seed).fit(Xc[TREE], r)
        return self

    def predict_log(self, X): return self.lin_.predict(X[LINEAR]) + self.gb_.predict(X[TREE])
    def predict(self, X): return np.exp(self.predict_log(X))
