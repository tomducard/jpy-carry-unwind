from __future__ import annotations
from pathlib import Path
import pandas as pd
import yfinance as yf

OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

SYMS = {
    "vix": "^VIX",
    "sp500": "^GSPC",
    "topix": "1306.T",   # ETF TOPIX coté Tokyo
    "dxy": "DX-Y.NYB",   # US Dollar Index (DXY)
}

def _close_series(df: pd.DataFrame) -> pd.Series:
    cols = [str(c) for c in df.columns]
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = cols
    cands = [c for c in cols if "close" in c.lower()]
    if cands:
        s = df[cands[0]].squeeze()
    else:
        s = df.iloc[:, 0].squeeze()
    return pd.to_numeric(s, errors="coerce")

def main():
    for name, ticker in SYMS.items():
        raw = yf.download(
            ticker,
            period="max",
            interval="1d",
            progress=False,
            auto_adjust=False,
            group_by="column",
            threads=False,
        )
        if raw is None or raw.empty:
            continue

        s = _close_series(raw)
        out = pd.DataFrame({
            "date": pd.to_datetime(raw.index).tz_localize(None),
            name: s,
        })
        out[name] = out[name].round(4)
        out = (
            out.dropna(subset=[name])
               .drop_duplicates("date")
               .sort_values("date")
               .reset_index(drop=True)
        )

        p = OUT / f"{name}.csv"
        out.to_csv(p, index=False)

    print("✅ Index saved")

if __name__ == "__main__":
    main()
