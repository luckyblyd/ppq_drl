import numpy as np
import pandas as pd


def rule_signals(df15: pd.DataFrame) -> pd.Series:
    """
    15 minute baseline rule:
    HMA rising + squeeze expansion -> long, opposite -> short.
    """
    sig = pd.Series(index=df15.index, dtype="int8")
    up = (df15["hma"].diff() > 0) & (df15["sqz"] > 0)
    down = (df15["hma"].diff() < 0) & (df15["sqz"] < 0)
    sig[up] = 1
    sig[down] = -1
    return sig.fillna(0).astype("int8")


def _latest_value(value) -> float:
    if isinstance(value, pd.Series):
        if value.empty:
            return np.nan
        return value.iloc[-1]
    return value


def rsi_force_exit(rsi, side: int, thresh: float = 50) -> bool:
    """Force exit when 1 hour RSI crosses back through 50."""
    latest = _latest_value(rsi)
    if pd.isna(latest):
        return False
    if side == 1 and latest < thresh:
        return True
    if side == -1 and latest > thresh:
        return True
    return False
