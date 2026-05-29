import pandas as pd

from eth_ai_system import Config, MetaModel, build_feature_frame, rsi_force_exit, rule_signals


class LiveSignalEngine:
    def __init__(self, model_path: str, cfg: Config):
        self.cfg = cfg
        self.model = MetaModel.load(model_path)

    def decide(self, df5: pd.DataFrame, current_position: int = 0) -> dict:
        feats = build_feature_frame(df5)
        if feats.empty:
            return {"action": "HOLD", "reason": "no_features"}

        sig15 = rule_signals(feats[["hma", "sqz"]].resample("15min").last())
        latest_event = sig15.iloc[-1]

        if current_position != 0:
            if rsi_force_exit(feats["rsi_1h"], current_position):
                return {"action": "CLOSE", "reason": "rsi_force_exit"}
            return {"action": "HOLD", "reason": "in_position"}

        if latest_event == 0:
            return {"action": "HOLD", "reason": "no_signal"}

        X = feats.iloc[[-1]]
        p, r = self.model.predict(X)
        if p[0] >= self.cfg.prob_threshold and r[0] >= self.cfg.pred_r_threshold:
            return {
                "action": "OPEN_LONG" if latest_event > 0 else "OPEN_SHORT",
                "reason": f"p={p[0]:.3f}, r={r[0]:.3f}",
            }
        return {"action": "HOLD", "reason": "filtered"}
