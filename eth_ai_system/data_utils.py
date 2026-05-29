from pathlib import Path

import pandas as pd


def load_5m_file(fp: str | Path) -> pd.DataFrame:
    """Read a 5 minute OHLCV feather file and normalize its datetime index."""
    df = pd.read_feather(fp)

    if "datetime" in df.columns:
        datetime = pd.to_datetime(df["datetime"])
    elif "timestamp" in df.columns:
        datetime = pd.to_datetime(df["timestamp"], unit="ms")
    elif "time" in df.columns:
        datetime = pd.to_datetime(df["time"])
    else:
        raise ValueError("Input file must contain datetime, timestamp, or time column.")

    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Input file missing required OHLCV columns: {missing}")

    df = df.assign(datetime=datetime)
    return df.set_index("datetime").sort_index()[required].dropna()
