# src/data/build_master.py
from __future__ import annotations
from pathlib import Path
from functools import reduce
import pandas as pd
import numpy as np

DATA = Path("data/processed")
OUT = Path("data/processed")


def _read(name: str) -> pd.DataFrame:
    f = DATA / f"{name}.csv"
    return pd.read_csv(f, parse_dates=["date"]).set_index("date")


def _read_series_csv(path: str, date_col: str = "date") -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns or len(df.columns) != 2:
        raise ValueError(f"{path} doit avoir '{date_col}' + 1 colonne de série.")
    val_col = [c for c in df.columns if c != date_col][0]
    s = df[[date_col, val_col]].copy()
    s[date_col] = (
        pd.to_datetime(s[date_col], errors="coerce")
          .dt.tz_localize(None)
          .dt.floor("D")
    )
    s = (
        s.dropna(subset=[date_col])
         .drop_duplicates(subset=[date_col])
         .sort_values(date_col)
    )
    return s


# ------------------------- Policy rate rebuild -------------------------

def _infer_scale(x: pd.Series) -> float:
    med = x.dropna().median()
    return 100.0 if (pd.notna(med) and med < 0.02) else 1.0


def _add_boj_dummies_t1_aligned(
    master_df: pd.DataFrame,
    meetings_csv: Path,
    window: int = 2,
) -> pd.DataFrame:
    out = master_df.copy()

    # --- S'assurer d'un DatetimeIndex trié ---
    if "date" in out.columns and not isinstance(out.index, pd.DatetimeIndex):
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"]).sort_values("date").set_index("date")

    if not isinstance(out.index, pd.DatetimeIndex):
        raise TypeError("master_df doit être indexé par DatetimeIndex")

    out = out.sort_index()
    idx = out.index

    # If no meetings
    if meetings_csv is None or not Path(meetings_csv).exists():
        return out

    # csv reading(YYYY-MM-DD)
    dfm = pd.read_csv(meetings_csv)
    if "date" not in dfm.columns:
        print("⚠️ 'date' manquante dans boj_meetings.csv — dummies BoJ ignorées.")
        return out

    dfm["date"] = pd.to_datetime(dfm["date"], format="%Y-%m-%d", errors="coerce")

    # label choice
    if "label" in dfm.columns:
        labcol = "label"
    elif "boj_event" in dfm.columns:
        labcol = "boj_event"
    else:
        print("⚠️ Aucun champ 'label' ou 'boj_event' trouvé — dummies BoJ ignorées.")
        out["D_BOJ_any_t1"] = 0
        return out

    # label normalisation
    dfm = dfm.dropna(subset=["date", labcol]).copy()
    dfm[labcol] = (
        dfm[labcol]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "_", regex=True)
    )
    dfm = dfm.drop_duplicates(subset=["date"]).sort_values("date")

    base = pd.Series(0, index=idx, dtype="int8")
    in_idx = dfm["date"][dfm["date"].isin(idx)]
    if not in_idx.empty:
        base.loc[in_idx] = 1

    # J-1 = décalage d'un pas d'index vers le haut
    out["D_BOJ_any_t1"] = base.shift(-1).fillna(0).astype("int8")

    # --- dummies per label
    for lab in sorted(dfm[labcol].unique()):
        s = pd.Series(0, index=idx, dtype="int8")
        d_lab = dfm.loc[dfm[labcol] == lab, "date"]
        d_lab = d_lab[d_lab.isin(idx)]
        if not d_lab.empty:
            s.loc[d_lab] = 1
        out[f"D_BOJ_{lab}_t1"] = s.shift(-1).fillna(0).astype("int8")

    # window of the dummy:  -window + window
    for col in [c for c in out.columns if c.startswith("D_BOJ_") and c.endswith("_t1")]:
        s = out[col].astype(int)
        # rolling max centré : propage le 1 quelques jours avant/après
        s_win = s.rolling(2 * window + 1, center=True, min_periods=1).max()
        new_col = col.replace("_t1", f"_win{2*window+1}_t1")
        out[new_col] = s_win.astype("int8")

    return out


def _compute_core_overlap_window(
    master: pd.DataFrame,
    core_cols: list[str],
    date_col: str = "date",
):
    starts, ends = [], []
    for c in core_cols:
        if c not in master.columns:  # sécurité
            continue
        sub = master[[date_col, c]].dropna()
        if not sub.empty:
            starts.append(sub[date_col].min())
            ends.append(sub[date_col].max())
    if not starts or not ends:
        return None, None
    start_date = max(starts)
    end_date = min(ends)
    if start_date > end_date:
        return None, None
    return start_date, end_date


# ------------------------- Builder paramétrable -------------------------

def build_master_param(
    files: list[str],
    date_col: str = "date",
    core_cols: list[str] | None = None,
    ensure_core_complete: bool = True,
) -> pd.DataFrame:
    if not files:
        raise ValueError("Liste de fichiers vide.")

    series_dfs = [_read_series_csv(p, date_col=date_col) for p in files]
    master = reduce(lambda l, r: pd.merge(l, r, on=date_col, how="outer"), series_dfs)
    master = master.sort_values(date_col).reset_index(drop=True)

    # 3) if no intersection
    if core_cols:
        missing = [c for c in core_cols if c not in master.columns]
        if missing:
            raise ValueError(f"Colonnes core manquantes dans master: {missing}")
        start_date, end_date = _compute_core_overlap_window(
            master, core_cols, date_col=date_col
        )
        if start_date is None or end_date is None:
            print("no window for core_cols")
            return master

        master = master[
            (master[date_col] >= start_date) & (master[date_col] <= end_date)
        ]

        if ensure_core_complete:
            # intersection stricte à l'intérieur de cette fenêtre
            mask = master[core_cols].notna().all(axis=1)
            master = master[mask].copy()

    return master


def build_master(ensure_core_complete: bool = True) -> pd.DataFrame:
    """
    Version sans arguments utilisée par le pipeline:
      - construit la liste des fichiers et le noyau `core`
      - appelle build_master_param(...)
      - ajoute les dummies BoJ (si présentes en processed)
      - calcule des variables de carry FX
      - retourne un DataFrame indexé par 'date' (DatetimeIndex)
    """

    # merged files
    base = str(DATA) + "/"
    files = [
        base + "usdjpy_spot.csv",
        base + "usdjpy_fwd_3m.csv",
        base + "jp_ois_3m.csv",
        base + "jp_ois_1m.csv",
        base + "boj_policy_rate.csv",
        base + "us_ois_1m.csv",
        base + "us_ois_3m.csv",
        base + "sp500.csv",
        base + "vix.csv",
        base + "topix.csv",
        base + "usdjpy_iv_3m.csv",
        base + "usdjpy_iv_1m.csv",
        base + "us2y.csv",
        base + "us10y.csv",
        base + "dxy.csv",
        base + "jp10y.csv",
        # boj_meetings are not here
    ]
    # the core are windows where it have to be values in it
    core = ["usdjpy_spot", "boj_policy_rate", "jp_ois_3m", "usdjpy_fwd_3m"]

    master_df = build_master_param(
        files=files,
        core_cols=core,
        ensure_core_complete=ensure_core_complete,
    )

    meetings_csv = DATA / "boj_meetings.csv"
    master_df = _add_boj_dummies_t1_aligned(master_df, meetings_csv, window=2)

    # insure datetime index 'date'
    if isinstance(master_df.index, pd.DatetimeIndex):
        master_df = master_df.sort_index()
        master_df.index = master_df.index.rename("date")
    elif "date" in master_df.columns:
        master_df["date"] = pd.to_datetime(master_df["date"], errors="coerce")
        master_df = (
            master_df.dropna(subset=["date"])
                     .sort_values("date")
                     .set_index("date")
        )
    else:
        raise TypeError(
            "Master DataFrame has neither a DatetimeIndex nor a 'date' column."
        )


    needed_cols = {"usdjpy_spot", "us_ois_3m", "jp_ois_3m"}
    if needed_cols.issubset(master_df.columns):

        master_df["usdjpy_ret_1d"] = master_df["usdjpy_spot"].pct_change()

        rate_diff = master_df["us_ois_3m"] - master_df["jp_ois_3m"]

        master_df["carry_proxy_1d"] = (rate_diff / 100.0) / 252.0

        # Retour total "long USDJPY carry"
        master_df["carry_ret_1d"] = (
            master_df["usdjpy_ret_1d"] + master_df["carry_proxy_1d"]
        )

    return master_df


def main():
    df = build_master()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "master.parquet")
    print(f"✅ Master loaded | rows={len(df):,} ")


if __name__ == "__main__":
    main()
