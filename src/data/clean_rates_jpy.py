from pathlib import Path
import pandas as pd
from .generiques import read_refinitiv_csv, filter_start_date, finalize_output, compute_mid,_to_decimal_if_percent,_read_any_date

DATA_RAW = Path("data/raw")
DATA_OUT = Path("data/processed")

def clean_tona_ois_1m():
    f = DATA_RAW / "TONA_OIS_1M.csv"
    df = _read_any_date(f)
    df = compute_mid(df, "Bid", "Ask", "jp_ois_1m")
    df["jp_ois_1m"] = _to_decimal_if_percent(df["jp_ois_1m"])
    out = df[["date", "jp_ois_1m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp_ois_1m.csv", index=False)


def clean_tona_ois_3m():
    f = DATA_RAW / "TONA_OIS_3M.csv"
    df = _read_any_date(f)
    df = compute_mid(df, "Bid", "Ask", "jp_ois_3m")
    df["jp_ois_3m"] = _to_decimal_if_percent(df["jp_ois_3m"])
    out = df[["date", "jp_ois_3m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp_ois_3m.csv", index=False)


def clean_tibor_1m():
    f = DATA_RAW / "TIBOR_1M.csv"
    df = _read_any_date(f)
    df = df.rename(columns={"PX_LAST": "jp_tibor_1m"})
    df["jp_tibor_1m"] = _to_decimal_if_percent(df["jp_tibor_1m"])
    out = df[["date", "jp_tibor_1m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp_tibor_1m.csv", index=False)


def clean_tibor_3m():
    f = DATA_RAW / "TIBOR_3M.csv"
    df = _read_any_date(f)
    df = df.rename(columns={"PX_LAST": "jp_tibor_3m"})
    df["jp_tibor_3m"] = _to_decimal_if_percent(df["jp_tibor_3m"])
    out = df[["date", "jp_tibor_3m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp_tibor_3m.csv", index=False)


def clean_jpy_libor_3m():
    f = DATA_RAW / "IR_JPYLIBOR3M.csv"
    df = _read_any_date(f)
    df = df.rename(columns={"PX_LAST": "jp_libor_3m"})
    df["jp_libor_3m"] = _to_decimal_if_percent(df["jp_libor_3m"])
    out = df[["date", "jp_libor_3m"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp_libor_3m.csv", index=False)


def clean_jgb_2y():
    f = DATA_RAW / "IR_JPY2YT.csv"
    df = _read_any_date(f)
    if "BidYld" in df.columns and "AskYld" in df.columns:
        df["jp2y"] = (df["BidYld"] + df["AskYld"]) / 2.0
    else:
        # fallback (rare) : PX_LAST if no yields
        val_col = "PX_LAST" if "PX_LAST" in df.columns else [c for c in df.columns if c != "date"][0]
        df = df.rename(columns={val_col: "jp2y"})
    df["jp2y"] = _to_decimal_if_percent(df["jp2y"])
    out = df[["date", "jp2y"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp2y.csv", index=False)


def clean_jgb_10y():
    f = DATA_RAW / "IR_JPY10T.csv"
    df = _read_any_date(f)
    df = compute_mid(df, "Bid", "Ask", "jp10y")
    df["jp10y"] = _to_decimal_if_percent(df["jp10y"])
    out = df[["date", "jp10y"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "jp10y.csv", index=False)



# -------- BoJ ON Rate --------
def clean_boj_onrate():
    f = DATA_RAW / "IR_JPY_ONRate_MUTKCALM.csv"
    df = _read_any_date(f)
    df = df.rename(columns={"PX_LAST": "boj_onrate"})
    df["boj_onrate"] = _to_decimal_if_percent(df["boj_onrate"])
    out = df[["date", "boj_onrate"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "boj_onrate.csv", index=False)


def clean_boj_policy_rate():
    f = DATA_RAW / "boj_policy_rate.csv"
    df = pd.read_csv(f, parse_dates=["date"], dayfirst=True)
    df = df.sort_values("date").drop_duplicates("date")

    # daily + ffill
    daily_index = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(daily_index).ffill().rename_axis("date").reset_index()

    out = df[["date", "boj_policy_rate"]]
    out = filter_start_date(out); out = finalize_output(out)
    out.to_csv(DATA_OUT / "boj_policy_rate.csv", index=False)


def clean_boj_meetings():
    f = DATA_RAW / "boj_meetings.csv"
    df = pd.read_csv(f, dtype=str)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")
    # labels homogenization
    df["label"] = df["label"].str.strip().str.upper()

    RATE     = {"HIKE","CUT","NIRP_INTRO","NIRP_END"}
    YCC      = {"YCC_TARGET","YCC_WIDEN","YCC_END"}
    QEQT     = {"QE_EXPAND","QT_TAPER"}
    GUIDANCE = {"GUIDANCE_CHANGE"}
    UNCH     = {"UNCHANGED"}

    def simplify(x: str) -> str:
        if x in RATE: return "RATE"
        if x in YCC: return "YCC"
        if x in QEQT: return "QEQT"
        if x in GUIDANCE: return "GUIDANCE"
        if x in UNCH: return "UNCHANGED"
        return "OTHER"

    df["boj_event"] = df["label"].map(simplify)
    out = df[["date","boj_event"]]

    out.to_csv(DATA_OUT / "boj_meetings.csv", index=False)



def main():
    clean_tona_ois_1m()
    clean_tona_ois_3m()
    clean_tibor_1m()
    clean_tibor_3m()
    clean_jpy_libor_3m()
    clean_jgb_2y()
    clean_jgb_10y()
    clean_boj_meetings()
    clean_boj_policy_rate()

    print("✅ JPY rates saved")

if __name__ == "__main__":
    main()

