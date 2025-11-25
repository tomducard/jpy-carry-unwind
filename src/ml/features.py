
from __future__ import annotations
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)

    # 0) Dummies events
    dums = df.filter(regex=r"^D_")
    if not dums.empty:
        keep = [c for c in dums.columns if c.endswith("_t1")] or list(dums.columns)
        X = pd.concat([X, dums[keep].astype(float)], axis=1)

    # Rates already present (Δ1)
    for col in [
        "jp_ois_1m","jp_ois_3m","jp10y",
        "us_ois_1m","us_ois_3m","ust2y","ust10y",
        "boj_policy_rate"
    ]:
        if col in df: X[f"{col}_d1"] = df[col].diff()

    # Carry spread US–JP (level/Δ1/z) 
    if {"us_ois_3m","jp_ois_3m"}.issubset(df.columns):
        cs = df["us_ois_3m"] - df["jp_ois_3m"]
        X["carry_spread"]      = cs.shift(1)
        X["carry_spread_d1"]   = cs.diff().shift(1)
        X["carry_spread_z20"]  = ((cs - cs.rolling(20).mean())/cs.rolling(20).std()).shift(1)


    # US slope (10y-2y) — level/Δ1
    if {"ust10y","ust2y"}.issubset(df.columns):
        slope = df["ust10y"] - df["ust2y"]
        X["us_slope"]     = slope.shift(1)
        X["us_slope_d1"]  = slope.diff().shift(1)

    # FX realized vol & downside vol
    if "usdjpy_spot" in df:
        r = df["usdjpy_spot"].pct_change()
        X["usdjpy_vol10"]   = r.rolling(10, min_periods=5).std().shift(1)
        X["usdjpy_vol20"]   = r.rolling(20, min_periods=10).std().shift(1)
        dn = r.mask(r>0, 0.0)  # negativ returns
        X["usdjpy_dnvol10"]  = dn.rolling(10, min_periods=5).std().shift(1)

    # Market controls (levels & Δ1)
    for col in ["vix","dxy","spx","topix"]:
        if col in df:
            X[f"{col}_lvl"] = df[col].shift(1)
            X[f"{col}_d1"]  = df[col].diff().shift(1)

    # IV FX 
    iv1 = df.get("usdjpy_iv_1m"); iv3 = df.get("usdjpy_iv_3m")
    def _as_percent_like(s): 
        med = pd.to_numeric(s, errors="coerce").median()
        return s * 100.0 if (pd.notna(med) and abs(med) < 0.5) else s
    if iv1 is not None:
        iv1 = _as_percent_like(iv1)
        X["iv1m_atm"]  = iv1.shift(1)
        X["iv1m_d1"]   = iv1.diff().shift(1)
        X["iv1m_z20"]  = ((iv1 - iv1.rolling(20).mean())/iv1.rolling(20).std()).shift(1)
    if iv3 is not None:
        iv3 = _as_percent_like(iv3)
        X["iv3m_atm"]  = iv3.shift(1)
        X["iv3m_d1"]   = iv3.diff().shift(1)
        X["iv3m_z20"]  = ((iv3 - iv3.rolling(20).mean())/iv3.rolling(20).std()).shift(1)
    if (iv1 is not None) and (iv3 is not None):
        ts = _as_percent_like(df["usdjpy_iv_3m"]) - _as_percent_like(df["usdjpy_iv_1m"])
        X["iv_ts_3m_1m"] = ts.shift(1)
        X["iv_ts_d1"]    = ts.diff().shift(1)

    # Δ1 memory
    lag_cols = [c for c in X.columns if c.endswith("_d1")]
    for c in lag_cols:
        X[f"{c}_lag1"] = X[c].shift(1)

    # 8) Clean
    X = X.replace([np.inf,-np.inf], np.nan).ffill(limit=3).fillna(0.0)
    return X
