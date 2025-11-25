from __future__ import annotations
from pathlib import Path
import pandas as pd
from .generiques import (
    read_refinitiv_csv,
    compute_mid,
    filter_start_date,
    finalize_output,
)

DATA_RAW = Path("data/raw")
DATA_OUT = Path("data/processed")
DATA_OUT.mkdir(parents=True, exist_ok=True)


def clean_usdjpy_spot():

    f = DATA_RAW / "USDJPY.csv"
    df = read_refinitiv_csv(f, date_col="Exchange Date")
    df = compute_mid(df, bid="Bid", ask="Ask", out="Mid")
    df = df.rename(columns={"Mid": "usdjpy_spot"})
    df = filter_start_date(df)
    out = df[["date", "usdjpy_spot"]]
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "usdjpy_spot.csv", index=False)


def clean_usdjpy_fwd_3m():

    f = DATA_RAW / "USDJPY_Fwd.csv"
    df = read_refinitiv_csv(f, date_col="Exchange Date")
    df = df.rename(columns={"Mid_3M": "usdjpy_fwd_3m"})
    df = filter_start_date(df)
    out = df[["date", "usdjpy_fwd_3m"]]
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "usdjpy_fwd_3m.csv", index=False)


def clean_usdjpy_vol_1m():

    f = DATA_RAW / "USDJPY_vol1M.csv"
    df = read_refinitiv_csv(f, date_col="Date")
    df = df.rename(columns={"PX_LAST": "usdjpy_iv_1m"})
    df = filter_start_date(df)
    out = df[["date", "usdjpy_iv_1m"]]
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "usdjpy_iv_1m.csv", index=False)


def clean_usdjpy_vol_3m():

    f = DATA_RAW / "USDJPY_vol3M.csv"
    df = read_refinitiv_csv(f, date_col="Date")
    df = df.rename(columns={"PX_LAST": "usdjpy_iv_3m"})
    df = filter_start_date(df)
    out = df[["date", "usdjpy_iv_3m"]]
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "usdjpy_iv_3m.csv", index=False)


def main():
    clean_usdjpy_spot()
    clean_usdjpy_fwd_3m()
    clean_usdjpy_vol_1m()
    clean_usdjpy_vol_3m()
    print("✅ FX Rates saved")

if __name__ == "__main__":
    main()

