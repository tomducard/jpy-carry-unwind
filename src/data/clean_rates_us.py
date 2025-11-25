from pathlib import Path
import pandas as pd
from .generiques import read_refinitiv_csv, filter_start_date, finalize_output, compute_mid,_to_decimal_if_percent
import numpy as np


DATA_RAW = Path("data/raw")
DATA_OUT = Path("data/processed")


def clean_ois_us_1m():
    f = DATA_RAW / "OIS_US1M.csv"
    df = read_refinitiv_csv(f, date_col="Date")  # Bid/Ask
    df = compute_mid(df, "Bid", "Ask", "us_ois_1m")
    df["us_ois_1m"] = _to_decimal_if_percent(df["us_ois_1m"])
    out = df[["date", "us_ois_1m"]]
    out = filter_start_date(out)
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_ois_1m.csv", index=False)


def clean_ois_us_3m():
    f = DATA_RAW / "OIS_US_3M.csv"
    df = read_refinitiv_csv(f, date_col="Date")  # Bid/Ask
    df = compute_mid(df, "Bid", "Ask", "us_ois_3m")
    df["us_ois_3m"] = _to_decimal_if_percent(df["us_ois_3m"])
    out = df[["date", "us_ois_3m"]]
    out = filter_start_date(out)
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_ois_3m.csv", index=False)


def clean_tbill_1m():
    f = DATA_RAW / "TBill_1M.csv"
    df = read_refinitiv_csv(f, date_col="Date")  # BidYld / AskYld
    df = compute_mid(df, "BidYld", "AskYld", "us_tbill_1m")
    df["us_tbill_1m"] = _to_decimal_if_percent(df["us_tbill_1m"])
    out = df[["date", "us_tbill_1m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_tbill_1m.csv", index=False)


def clean_tbill_3m():
    f = DATA_RAW / "TBILL_3M.csv"
    df = read_refinitiv_csv(f, date_col="Date")
    df = compute_mid(df, "BidYld", "AskYld", "us_tbill_3m")
    df["us_tbill_3m"] = _to_decimal_if_percent(df["us_tbill_3m"])
    out = df[["date", "us_tbill_3m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_tbill_3m.csv", index=False)


def clean_ust_2y():
    f = DATA_RAW / "TBILL_2Y.csv"
    df = read_refinitiv_csv(f, date_col="Date")  
    df = compute_mid(df, "BidYld", "AskYld", "us2y")
    df["us2y"] = _to_decimal_if_percent(df["us2y"])
    out = df[["date", "us2y"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "us2y.csv", index=False)


def clean_ust_10y():
    f = DATA_RAW / "TBILL_10Y.csv"
    df = read_refinitiv_csv(f, date_col="Date")
    df = compute_mid(df, "BidYld", "AskYld", "us10y")
    df["us10y"] = _to_decimal_if_percent(df["us10y"])
    out = df[["date", "us10y"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "us10y.csv", index=False)


# ---------- 3) LIBOR 3M & SOFR ON ----------
def clean_libor_3m():
    f = DATA_RAW / "US_3M_LIBOR.csv"
    df = read_refinitiv_csv(f, date_col="Date")
    df = df.rename(columns={"PX_LAST": "us_libor_3m"})
    df["us_libor_3m"] = _to_decimal_if_percent(df["us_libor_3m"])
    out = df[["date", "us_libor_3m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_libor_3m.csv", index=False)


def clean_sofr_on():
    f = DATA_RAW / "US_SOFR_ON.csv"
    df = read_refinitiv_csv(f, date_col="Exchange Date") 
    df = df.rename(columns={"Fixing Value": "us_sofr_on"})
    df["us_sofr_on"] = _to_decimal_if_percent(df["us_sofr_on"])
    out = df[["date", "us_sofr_on"]]
    out = filter_start_date(out)
    out = finalize_output(out)
    out.to_csv(DATA_OUT / "us_sofr_on.csv", index=False)



def main():

    clean_ois_us_1m()
    clean_ois_us_3m()
    clean_tbill_1m()
    clean_tbill_3m()
    clean_ust_2y()
    clean_ust_10y()
    clean_libor_3m()
    clean_sofr_on()
    print("✅ US Rates saved")



if __name__ == "__main__":
    main()
