import numpy as np
import pandas as pd

# Create ML folders if they don't exist
import os

os.makedirs("src/ml", exist_ok=True)

def diagnose_unwind(
    df: pd.DataFrame,
    lab: dict,
    *,
    H: int,
    q_fx: float,
    q_vix: float,
    q_spread_low: float,
    q_jp_up: float,
) -> None:

    idx = df.index

    # 1) Components (same construction as in the label)
    ret_fx   = -(np.log(df["usdjpy_spot"]).shift(-H) - np.log(df["usdjpy_spot"])) if "usdjpy_spot" in df else pd.Series(index=idx)
    spread   = (df["us_ois_3m"] - df["jp_ois_3m"]) if {"us_ois_3m","jp_ois_3m"}.issubset(df.columns) else pd.Series(index=idx)
    d_spread = spread.shift(-H) - spread
    d_jp     = (df["jp_ois_3m"].shift(-H) - df["jp_ois_3m"]) if "jp_ois_3m" in df else pd.Series(index=idx)
    d_vix    = (df["vix"].shift(-H) - df["vix"]) if "vix" in df else pd.Series(index=idx)

    # Thresholds
    thr_fx   = ret_fx.quantile(q_fx)
    thr_vix  = d_vix.quantile(q_vix)
    thr_sp_l = d_spread.quantile(q_spread_low)
    thr_jp_u = d_jp.quantile(q_jp_up)

    # Votes
    v_fx     = (ret_fx   >= thr_fx).astype(int)
    v_spread = (d_spread <= thr_sp_l).astype(int)
    v_jp     = (d_jp     >= thr_jp_u).astype(int)
    v_vix    = (d_vix    >= thr_vix).astype(int)

    # Labels from make_unwind_label
    y_ep  = lab["y_episode"].astype(int).reindex(idx).fillna(0)
    y_on  = lab["y_onset"].astype(int).reindex(idx).fillna(0)
    y_pre = lab["y_prewarn"].astype(int).reindex(idx).fillna(0)

    # Episodes: count and length distribution
    runs = (y_ep != y_ep.shift()).cumsum()
    episodes = []
    for _, seg in y_ep.groupby(runs):
        if seg.iloc[0] == 1:
            episodes.append((seg.index[0], seg.index[-1], len(seg)))
    ep_df = pd.DataFrame(episodes, columns=["start", "end", "length"])
    print(f"Nb d'épisodes: {len(ep_df)}")
    if len(ep_df):
        print(
            "Durées (jours): median=",
            int(ep_df["length"].median()),
            "p5=",
            int(np.percentile(ep_df["length"], 5)),
            "p95=",
            int(np.percentile(ep_df["length"], 95)),
        )
        ep_df["start"] = pd.to_datetime(ep_df["start"])
        ep_df["year"] = ep_df["start"].dt.year
        print("\nEpisodes par année:")
        print(ep_df.groupby("year").size().to_string())

    # Presence of each signal on onsets / prewarn days
    diag = pd.DataFrame(
        {
            "onset": y_on,
            "prewarn": y_pre,
            "v_fx": v_fx,
            "v_spread": v_spread,
            "v_jp": v_jp,
            "v_vix": v_vix,
        },
        index=idx,
    )

    def _show_presence(label_name: str) -> None:
        sel = diag[label_name] == 1
        print(f"\n% de {label_name.upper()} où chaque signal est présent:")
        print((diag.loc[sel, ["v_fx", "v_spread", "v_jp", "v_vix"]].mean() * 100).round(1).to_string())

    _show_presence("onset")
    _show_presence("prewarn")

    # Most common combinations at onsets
    print("\nTop combinaisons (sur onsets):")
    comb = diag.loc[diag["onset"] == 1, ["v_fx", "v_spread", "v_jp", "v_vix"]].astype(str).agg("".join, axis=1)
    print(comb.value_counts().head(5).to_string())

def make_unwind_label(
    df: pd.DataFrame,
    H: int = 12,
    q_fx: float = 0.93,
    q_vix: float = 0.88,
    q_spread_low: float = 0.20,
    q_jp_up: float = 0.88,
    pnl_q: float = 0.12,
    min_run: int = 6,
    merge_gap: int = 1,
    prewarn: int = 2,
    min_separation: int = 18,
    fx_must: bool = True,
) -> dict:

    idx = df.index

    # H-step ahead 
    ret_fx = (
        -(np.log(df["usdjpy_spot"]).shift(-H) - np.log(df["usdjpy_spot"]))
        if "usdjpy_spot" in df
        else pd.Series(index=idx)
    )

    if {"us_ois_3m", "jp_ois_3m"}.issubset(df.columns):
        spread = df["us_ois_3m"] - df["jp_ois_3m"]
    else:
        spread = pd.Series(index=idx)
    d_spread = spread.shift(-H) - spread

    d_jp = (
        df["jp_ois_3m"].shift(-H) - df["jp_ois_3m"]
        if "jp_ois_3m" in df
        else pd.Series(index=idx)
    )

    d_vix = (
        df["vix"].shift(-H) - df["vix"]
        if "vix" in df
        else pd.Series(index=idx)
    )

    if {"usdjpy_spot", "us_ois_3m", "jp_ois_3m"}.issubset(df.columns):
        carry = df["us_ois_3m"] - df["jp_ois_3m"]
        pnl = (np.log(df["usdjpy_spot"].shift(-H)) - np.log(df["usdjpy_spot"])) + (H / 252.0) * carry
    else:
        pnl = pd.Series(index=idx)

    #thresholds
    thr_fx   = ret_fx.quantile(q_fx)
    thr_vix  = d_vix.quantile(q_vix)
    thr_sp_l = d_spread.quantile(q_spread_low)
    thr_jp_u = d_jp.quantile(q_jp_up)
    thr_pnl  = pnl.quantile(pnl_q)

    # Votes
    v_fx     = (ret_fx   >= thr_fx).astype(int)
    v_spread = (d_spread <= thr_sp_l).astype(int)
    v_jp     = (d_jp     >= thr_jp_u).astype(int)
    v_vix    = (d_vix    >= thr_vix).astype(int)
    v_pnl    = (pnl      <= thr_pnl).astype(int)

    # onset candidates
    if fx_must:
        co_signal = (v_spread + v_pnl + v_vix + v_jp) >= 1
        cand = ((v_fx == 1) & co_signal).astype(int)
    else:
        score = v_fx + v_spread + v_jp + v_vix + v_pnl
        cand = (score >= 2).astype(int)

    cand = cand.reindex(idx).fillna(0).astype(int)

    # consoliedation
    runs = (cand != cand.shift()).cumsum()
    y_onset = pd.Series(0, index=idx, dtype=int)
    y_episode = pd.Series(0, index=idx, dtype=int)

    starts, ends = [], []
    for _, seg in cand.groupby(runs):
        if seg.iloc[0] == 1:
            s, e = seg.index[0], seg.index[-1]
            if len(seg) >= min_run:
                starts.append(s)
                ends.append(e)

    # gaps merged
    merged: list[list[pd.Timestamp]] = []
    for s, e in zip(starts, ends):
        if not merged:
            merged.append([s, e])
        else:
            ps, pe = merged[-1]
            gap = (s - pe).days
            if gap <= merge_gap:
                merged[-1][1] = e
            else:
                merged.append([s, e])

    # min_separation between épisodes
    final: list[list[pd.Timestamp]] = []
    last_end = None
    for s, e in merged:
        if last_end is not None and (s - last_end).days <= min_separation:
            final[-1][1] = e
            last_end = e
        else:
            final.append([s, e])
            last_end = e

    for s, e in final:
        y_onset.loc[s] = 1
        y_episode.loc[s:e] = 1

    # pré-alerte
    y_prewarn = y_onset.copy()
    for s, e in final:
        pw_start = s - pd.Timedelta(days=prewarn)
        rng = y_prewarn.index[(y_prewarn.index >= pw_start) & (y_prewarn.index < s)]
        y_prewarn.loc[rng] = 1

    return {
        "y_prewarn": y_prewarn.astype(int),
        "y_onset":   y_onset.astype(int),
        "y_episode": y_episode.astype(int),
    }
