import pandas as pd

from .strategy import rsi_force_exit


def event_backtest(
    feats: pd.DataFrame,
    events: pd.DataFrame,
    model,
    cfg,
) -> pd.DataFrame:
    """
    events: 15 minute event index with columns=['side'] where side is +/-1.
    feats: 5 minute feature frame aligned to OHLCV bars.
    """
    trades = []
    pos, entry_price, entry_atr, entry_time, side = 0, None, None, None, 0
    event_sides = events["side"].to_dict()

    for t, row in feats.iterrows():
        opened_this_bar = False
        if t in event_sides and pos == 0:
            X = feats.loc[[t]]
            p, r_pred = model.predict(X)
            if p[0] >= cfg.prob_threshold and r_pred[0] >= cfg.pred_r_threshold:
                side = int(event_sides[t])
                pos = side
                entry_price = row["close"]
                entry_atr = row["atr_5"]
                entry_time = t
                trades.append(
                    {
                        "time": t,
                        "action": "OPEN",
                        "side": side,
                        "price": entry_price,
                        "note": f"p={p[0]:.3f},r={r_pred[0]:.3f}",
                    }
                )
                opened_this_bar = True

        if pos != 0 and not opened_this_bar:
            hold_bars = int((t - entry_time).total_seconds() // 300)
            stop = entry_price - side * cfg.stop_atr * entry_atr
            take = entry_price + side * cfg.take_atr * entry_atr
            hit_stop = row["low"] <= stop if side == 1 else row["high"] >= stop
            hit_take = row["high"] >= take if side == 1 else row["low"] <= take

            exit_reason = None
            if hit_stop:
                exit_reason = "stop_atr"
            elif hit_take:
                exit_reason = "take_atr"
            elif hold_bars >= cfg.max_hold_bars:
                exit_reason = "max_hold_bars"
            elif rsi_force_exit(row["rsi_1h"], side):
                exit_reason = "rsi_force_exit"

            if exit_reason:
                exit_price = row["close"]
                r_mult = side * (exit_price - entry_price) / entry_atr
                trades.append(
                    {
                        "time": t,
                        "action": "CLOSE",
                        "side": side,
                        "price": exit_price,
                        "r_mult": r_mult,
                        "note": exit_reason,
                    }
                )
                pos = 0

    return pd.DataFrame(trades)


walk_forward_backtest = event_backtest
