from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings(
    "ignore",
    message="Could not infer format",
    category=UserWarning
)

START_DATE = pd.Timestamp("1998-01-01")

# ------------------- Dates -------------------

_FR2EN_MONTH = {
    "janv": "jan", "jan": "jan",
    "févr": "feb", "fevr": "feb", "fév": "feb",
    "mars": "mar", "mar": "mar",
    "avr": "apr", "avril": "apr",
    "mai": "may",
    "juin": "jun",
    "juil": "jul",
    "août": "aug", "aout": "aug",
    "sept": "sep",
    "oct": "oct",
    "nov": "nov",
    "déc": "dec", "dec": "dec",
}

def normalize_date_series(s: pd.Series) -> pd.Series:

    s = s.astype(str).str.strip().str.lower()

    # replace FR nales in EN
    for fr, en in _FR2EN_MONTH.items():
        s = s.str.replace(fr, en, regex=False)

    # standardizes the separators
    s = s.str.replace(".", "-", regex=False)
    s = s.str.replace("/", "-", regex=False)

    out = pd.to_datetime(s, errors="coerce", dayfirst=True, utc=False)
    return out

def normalize_date_column(df: pd.DataFrame, date_col: str, new_col: str = "date") -> pd.DataFrame:
    """
    Renomme `date_col` -> `new_col`, normalise, drop NaT, trie.
    """
    if date_col not in df.columns:
        raise ValueError(f"Colonne date '{date_col}' absente.")
    df = df.rename(columns={date_col: new_col}).copy()
    df[new_col] = normalize_date_series(df[new_col])
    df = df.dropna(subset=[new_col]).sort_values(new_col)
    return df

# ------------------- Refinitiv Reading -------------------

def read_refinitiv_csv(path: Path, date_col: str, sep: str = ";", decimal: str = ",") -> pd.DataFrame:
    """
    Lit un CSV Refinitiv typique :
    - séparateur ';'
    - décimale ','
    - milliers ' '
    Convertit tout sauf 'date' en numérique.
    """
    df = pd.read_csv(path, sep=sep, decimal=decimal, thousands=" ")
    df = normalize_date_column(df, date_col, new_col="date")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# ------------------- Numerical Cleaning -------------------

def _clean_numeric(s: pd.Series) -> pd.Series:
    """
    Nettoie une colonne numérique potentiellement en string:
    - gère virgules comme séparateur décimal,
    - supprime '%' et caractères non numériques,
    - retourne une Series float.
    """
    if s is None:
        return pd.Series(dtype=float)
    s = s.astype(str).str.replace(",", ".", regex=False)
    s = s.str.replace("%", "", regex=False)
    s = s.str.replace(r"[^\d\.\-\+eE]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

# ------------------- Rates & mid helper -------------------

def compute_mid(
    df: pd.DataFrame,
    bid: str = "Bid",
    ask: str = "Ask",
    out: str = "Mid",
    overwrite: bool = True,
) -> pd.DataFrame:

    if bid not in df.columns and ask not in df.columns:
        raise ValueError(f"Neither '{bid}' nor '{ask}' found in columns.")

    bid_series = _clean_numeric(df[bid]) if bid in df.columns else pd.Series(np.nan, index=df.index)
    ask_series = _clean_numeric(df[ask]) if ask in df.columns else pd.Series(np.nan, index=df.index)

    both = bid_series.notna() & ask_series.notna()
    mid = pd.Series(np.nan, index=df.index, dtype=float)
    mid[both] = (bid_series[both] + ask_series[both]) / 2.0
    mid[~both] = bid_series.where(bid_series.notna(), ask_series)[~both]

    if out in df.columns and not overwrite:
        existing = pd.to_numeric(df[out], errors="coerce")
        df[out] = existing.where(existing.notna(), mid)
    else:
        df[out] = mid

    return df

def _to_decimal_if_percent(s: pd.Series) -> pd.Series:
    med = pd.to_numeric(s, errors="coerce").median()
    if pd.notna(med) and med > 1:
        return s / 100.0
    return s

def filter_start_date(df: pd.DataFrame, start: str | pd.Timestamp = START_DATE) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    return df[df["date"] >= start_ts]

def finalize_output(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if c != "date" and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].round(4)
    df = df.sort_values("date")
    return df.reset_index(drop=True)

def _read_any_date(path: Path) -> pd.DataFrame:
    try:
        return read_refinitiv_csv(path, date_col="Date")
    except ValueError:
        return read_refinitiv_csv(path, date_col="Exchange Date")

