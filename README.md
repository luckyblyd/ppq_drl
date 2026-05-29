# ppq_drl

ETH 5m AI strategy research scaffold.

## What It Does

- Loads 5 minute OHLCV feather data.
- Builds 5m, 15m, and 1h features.
- Trains a fixed meta model on the earliest 365 days of data.
- Runs the configured later backtest period without retraining.
- Exports CSV metrics and an HTML report with entry/exit markers.

## Local Run

Install dependencies:

```powershell
pip install -r requirements.txt
```

Put your local data file at:

```text
ETH_USDT_5m.feather
```

Run:

```powershell
python train_and_backtest.py
```

Generated files are written to `outputs_smoke/` and are intentionally ignored by git.

## Notes

- The current backtest ignores fees, slippage, and funding rates.
- The model is trained once on the earliest 365 days and then reused.
- Data files, trained models, reports, and caches are excluded from the repository.
