import json
import warnings

import pandas as pd

from eth_ai_system import (
    Config,
    MetaModel,
    build_feature_frame,
    event_backtest,
    generate_html_report,
    generate_report,
    load_5m_file,
    pair_trades,
    rule_signals,
)

warnings.filterwarnings("ignore")

TRAIN_DAYS = 365
MODEL_VERSION = "earliest_365d_v1"
MODEL_FILE = "meta_model.joblib"
MODEL_META_FILE = "meta_model_training_meta.json"


def _build_events(feats: pd.DataFrame) -> pd.DataFrame:
    sig15 = rule_signals(feats[["hma", "sqz"]].resample("15min").last())
    events = sig15[sig15 != 0].to_frame("side")
    if events.empty:
        raise ValueError("No 15 minute rule events were generated for this data range.")
    return events


def _build_training_dataset(raw: pd.DataFrame, cfg: Config):
    feats = build_feature_frame(raw)
    events = _build_events(feats)

    atr = feats["atr_5"].resample("15min").last().reindex(events.index)
    fut_close = raw["close"].shift(-12).resample("15min").last().reindex(events.index)
    entry_price = raw["close"].resample("15min").last().reindex(events.index)
    r_multiple = (fut_close - entry_price) * events["side"] / atr

    X = feats.reindex(events.index).dropna()
    labels = pd.DataFrame(
        {
            "y_cls": (r_multiple > cfg.min_label_r).astype(int),
            "y_reg": r_multiple.clip(-3, 5),
        }
    )
    dataset = X.join(labels, how="inner").dropna(subset=["y_cls", "y_reg"])
    if len(dataset) < 30:
        raise ValueError(f"Not enough labeled events to train: {len(dataset)}")

    return dataset[X.columns], dataset["y_cls"].astype(int), dataset["y_reg"]


def _training_window(raw: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    train_start = raw.index.min()
    train_end = train_start + pd.Timedelta(days=TRAIN_DAYS)
    return train_start, train_end


def _load_or_train_model(raw: pd.DataFrame, cfg: Config) -> tuple[MetaModel, dict]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = cfg.out_dir / MODEL_FILE
    meta_path = cfg.out_dir / MODEL_META_FILE
    train_start, train_end = _training_window(raw)
    expected_meta = {
        "model_version": MODEL_VERSION,
        "train_start": str(train_start),
        "train_end": str(train_end),
        "train_days": TRAIN_DAYS,
        "data_path": str(cfg.data_path),
    }

    if model_path.exists() and meta_path.exists():
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        matched = all(saved_meta.get(key) == value for key, value in expected_meta.items())
        if matched:
            print(f"load model: {model_path}")
            print(f"train window: {train_start} -> {train_end}")
            return MetaModel.load(model_path), saved_meta

    train_raw = raw.loc[train_start:train_end]
    X, y_cls, y_reg = _build_training_dataset(train_raw, cfg)
    model = MetaModel().fit(X, y_cls, y_reg)
    model.save(model_path)

    train_meta = {
        **expected_meta,
        "train_rows": int(len(train_raw)),
        "train_events": int(len(X)),
        "model_file": MODEL_FILE,
    }
    meta_path.write_text(
        json.dumps(train_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"trained model: {model_path}")
    print(f"train window: {train_start} -> {train_end}, events={len(X)}")
    return model, train_meta


def main(cfg: Config) -> pd.DataFrame:
    raw_all = load_5m_file(cfg.data_path)
    model, train_meta = _load_or_train_model(raw_all, cfg)

    raw = raw_all
    if cfg.start:
        raw = raw.loc[cfg.start:]
    if cfg.end:
        raw = raw.loc[: cfg.end]
    if raw.empty:
        raise ValueError("No data found for the configured backtest range.")

    feats = build_feature_frame(raw)
    events = _build_events(feats)
    trades = event_backtest(feats, events, model, cfg)

    trades.to_csv(cfg.out_dir / "trades.csv", index=False)
    pair_trades(trades, notional=200.0).to_csv(cfg.out_dir / "paired_trades.csv", index=False)
    pd.Series(generate_report(trades, notional=200.0), name="value").rename_axis(
        "metric"
    ).to_csv(cfg.out_dir / "report.csv", index_label="metric")
    pd.Series(train_meta, name="value").to_csv(
        cfg.out_dir / "model_training_meta.csv",
        index_label="metric",
    )
    html_path = generate_html_report(
        raw,
        trades,
        cfg.out_dir / "backtest_report.html",
        notional=200.0,
    )
    print(f"html report: {html_path}")
    print(trades.tail())
    return trades


if __name__ == "__main__":
    main(
        Config(
            data_path="ETH_USDT_5m.feather",
            start="2026-01-01",
            end="2026-04-10",
            out_dir="outputs_smoke",
        )
    )
