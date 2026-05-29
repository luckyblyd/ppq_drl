import numpy as np
import pandas as pd


def _hlc3(df: pd.DataFrame) -> pd.Series:
    return (df["high"] + df["low"] + df["close"]) / 3


def _wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)
    return series.rolling(window).apply(
        lambda values: float(np.dot(values, weights) / weights.sum()),
        raw=True,
    )


def _hma(series: pd.Series, window: int) -> pd.Series:
    half_window = max(window // 2, 1)
    sqrt_window = max(int(np.sqrt(window)), 1)
    return _wma(2 * _wma(series, half_window) - _wma(series, window), sqrt_window)


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def _bollinger_wband(series: pd.Series, window: int = 20, ndev: float = 2.0) -> pd.Series:
    middle = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=0)
    return (2 * ndev * std / middle) * 100


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    diff = series.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(100)


def build_feature_frame(df5: pd.DataFrame) -> pd.DataFrame:
    """Build 5 minute, 15 minute, and 1 hour features aligned to 5 minute bars."""
    f = df5[["open", "high", "low", "close", "volume"]].copy()

    f["ret_5"] = df5["close"].pct_change()
    f["atr_5"] = _atr(df5, window=14)

    df15 = df5.resample("15min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    f15 = pd.DataFrame(index=df15.index)
    f15["hma"] = _hma(_hlc3(df15), window=55)
    f15["sqz"] = _bollinger_wband(_hlc3(df15), window=20)
    f = f.join(f15.reindex(df5.index).ffill(), how="left")

    df1h = df5.resample("1h").agg({"close": "last"})
    rsi_1h = _rsi(df1h["close"], window=14)
    f["rsi_1h"] = rsi_1h.reindex(df5.index).ffill()

    f["hour_sin"] = np.sin(2 * np.pi * f.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * f.index.hour / 24)

    return f.ffill().dropna()
