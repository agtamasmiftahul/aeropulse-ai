import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PREFLIGHT_COLS = [
    "Ease of Online booking",
    "Departure/Arrival time convenient",
    "Gate location",
    "Online boarding",
    "Checkin service",
]

INFLIGHT_COLS = [
    "Inflight wifi service",
    "Food and drink",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Inflight service",
    "Cleanliness",
    "Seat comfort",
]

POSTFLIGHT_COLS = ["Baggage handling"]
ALL_SURVEY_COLS = PREFLIGHT_COLS + INFLIGHT_COLS + POSTFLIGHT_COLS


class AirlineFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_out = X.copy()

        survey_vals = df_out[ALL_SURVEY_COLS].replace(0, np.nan)
        df_out["num_services_rated"] = survey_vals.notna().sum(axis=1)
        df_out["mean_rated_score"] = survey_vals.mean(axis=1).fillna(0)
        df_out["std_rated_score"] = survey_vals.std(axis=1).fillna(0)
        df_out["min_rated_score"] = survey_vals.min(axis=1).fillna(0)
        df_out["max_rated_score"] = survey_vals.max(axis=1).fillna(0)
        df_out["score_spread"] = df_out["max_rated_score"] - df_out["min_rated_score"]
        df_out["low_score_count"] = (survey_vals <= 2).sum(axis=1)

        for col in ["Inflight wifi service", "Food and drink", "Online boarding"]:
            if col in df_out.columns:
                df_out[f"is_rated_{col}"] = (df_out[col] > 0).astype(int)

        df_out["preflight_mean"] = df_out[PREFLIGHT_COLS].replace(0, np.nan).mean(axis=1).fillna(0)
        df_out["inflight_mean"] = df_out[INFLIGHT_COLS].replace(0, np.nan).mean(axis=1).fillna(0)
        df_out["postflight_mean"] = df_out[POSTFLIGHT_COLS].replace(0, np.nan).mean(axis=1).fillna(0)

        dep_delay = df_out["Departure Delay in Minutes"].fillna(0)
        arr_delay = df_out["Arrival Delay in Minutes"].fillna(dep_delay)

        df_out["air_delay_diff"] = arr_delay - dep_delay
        df_out["is_delayed_15m"] = (arr_delay > 15).astype(int)
        df_out["is_severe_delay_60m"] = (arr_delay > 60).astype(int)
        df_out["delay_per_distance"] = arr_delay / (df_out["Flight Distance"] + 1.0)

        return df_out


class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None, lower_q: float = 0.005, upper_q: float = 0.99):
        self.columns = columns
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.bounds_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns if self.columns is not None else [
            "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes",
            "air_delay_diff", "delay_per_distance"
        ]
        self.bounds_ = {}
        for col in cols:
            if col in X.columns:
                s = pd.to_numeric(X[col], errors="coerce").dropna()
                if len(s) > 0:
                    self.bounds_[col] = (float(s.quantile(self.lower_q)), float(s.quantile(self.upper_q)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df_out = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            if col in df_out.columns:
                df_out[col] = pd.to_numeric(df_out[col], errors="coerce").clip(lower=lo, upper=hi)
        return df_out
