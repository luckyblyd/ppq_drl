from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def pair_trades(trades: pd.DataFrame, notional: float = 200.0) -> pd.DataFrame:
    """Pair OPEN/CLOSE rows and calculate simple USDT PnL by fixed notional."""
    pairs = []
    current_open = None

    for _, row in trades.iterrows():
        if row["action"] == "OPEN":
            current_open = row
            continue

        if row["action"] != "CLOSE" or current_open is None:
            continue

        side = int(current_open["side"])
        entry_price = float(current_open["price"])
        exit_price = float(row["price"])
        ret = side * (exit_price - entry_price) / entry_price
        pairs.append(
            {
                "entry_time": current_open["time"],
                "exit_time": row["time"],
                "side": side,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "return_pct": ret,
                "pnl_usdt": notional * ret,
                "r_mult": float(row.get("r_mult", 0.0)),
                "open_note": row_text(current_open.get("note", "")),
                "close_note": row_text(row.get("note", "")),
            }
        )
        current_open = None

    return pd.DataFrame(pairs)


def row_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def _sharpe(returns: pd.Series) -> float:
    std = returns.std(ddof=1)
    if len(returns) < 2 or std == 0:
        return 0.0
    return float(returns.mean() / std * (len(returns) ** 0.5))


def generate_report(trades: pd.DataFrame, notional: float = 200.0) -> dict:
    paired = pair_trades(trades, notional=notional)
    if paired.empty:
        return {
            "notional_usdt": notional,
            "total_trades": 0,
            "total_pnl_usdt": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_win_loss_ratio": 0.0,
            "max_drawdown_usdt": 0.0,
            "max_drawdown_pct_on_notional": 0.0,
            "trade_sharpe": 0.0,
            "total_r": 0.0,
            "avg_r": 0.0,
        }

    wins = paired[paired["pnl_usdt"] > 0]
    losses = paired[paired["pnl_usdt"] < 0]
    gross_profit = float(wins["pnl_usdt"].sum())
    gross_loss = float(-losses["pnl_usdt"].sum())
    equity = paired["pnl_usdt"].cumsum()
    drawdown = equity - equity.cummax()

    profit_factor = gross_profit / gross_loss if gross_loss else 0.0
    avg_loss = float(losses["pnl_usdt"].mean()) if not losses.empty else 0.0
    avg_win_loss_ratio = (
        float(wins["pnl_usdt"].mean()) / abs(avg_loss)
        if not wins.empty and avg_loss < 0
        else 0.0
    )

    return {
        "notional_usdt": notional,
        "total_trades": int(len(paired)),
        "total_pnl_usdt": float(paired["pnl_usdt"].sum()),
        "avg_pnl_usdt": float(paired["pnl_usdt"].mean()),
        "median_pnl_usdt": float(paired["pnl_usdt"].median()),
        "win_rate": float((paired["pnl_usdt"] > 0).mean()),
        "profit_factor": profit_factor,
        "avg_win_loss_ratio": avg_win_loss_ratio,
        "gross_profit_usdt": gross_profit,
        "gross_loss_usdt": gross_loss,
        "max_single_profit_usdt": float(paired["pnl_usdt"].max()),
        "max_single_loss_usdt": float(paired["pnl_usdt"].min()),
        "max_drawdown_usdt": float(drawdown.min()),
        "max_drawdown_pct_on_notional": float(drawdown.min() / notional),
        "trade_sharpe": _sharpe(paired["return_pct"]),
        "total_r": float(paired["r_mult"].sum()),
        "avg_r": float(paired["r_mult"].mean()),
    }


def _format_metric(metric: str, value: float) -> str:
    if metric in {"win_rate", "max_drawdown_pct_on_notional"}:
        return f"{float(value) * 100:.2f}%"
    if metric == "total_trades":
        return f"{int(value)}"
    if metric == "notional_usdt":
        return f"{float(value):.2f} U"
    return f"{float(value):.4f}"


def _summary_table_html(report: dict) -> str:
    labels = {
        "notional_usdt": "每单名义本金",
        "total_trades": "交易笔数",
        "total_pnl_usdt": "总盈亏(U)",
        "avg_pnl_usdt": "平均每单(U)",
        "median_pnl_usdt": "中位每单(U)",
        "win_rate": "胜率",
        "profit_factor": "盈亏比",
        "avg_win_loss_ratio": "平均盈亏比",
        "gross_profit_usdt": "毛盈利(U)",
        "gross_loss_usdt": "毛亏损(U)",
        "max_single_profit_usdt": "最大单笔盈利(U)",
        "max_single_loss_usdt": "最大单笔亏损(U)",
        "max_drawdown_usdt": "最大回撤(U)",
        "max_drawdown_pct_on_notional": "最大回撤/单笔本金",
        "trade_sharpe": "交易级夏普",
        "total_r": "总R倍数",
        "avg_r": "平均R倍数",
    }
    rows = []
    for metric, value in report.items():
        rows.append(
            "<tr>"
            f"<td>{labels.get(metric, metric)}</td>"
            f"<td>{_format_metric(metric, value)}</td>"
            "</tr>"
        )
    return "<table class=\"summary\"><tbody>" + "".join(rows) + "</tbody></table>"


def _paired_table_html(paired: pd.DataFrame) -> str:
    if paired.empty:
        return "<p>没有完整开平仓交易。</p>"

    table = paired.copy()
    table["direction"] = table["side"].map({1: "做多", -1: "做空"}).fillna(table["side"])
    table["return_pct"] = table["return_pct"].map(lambda value: f"{value * 100:.3f}%")
    for col in ["entry_price", "exit_price", "pnl_usdt", "r_mult"]:
        table[col] = table[col].map(lambda value: f"{float(value):.4f}")
    table = table[
        [
            "entry_time",
            "exit_time",
            "direction",
            "entry_price",
            "exit_price",
            "return_pct",
            "pnl_usdt",
            "r_mult",
            "open_note",
            "close_note",
        ]
    ]
    table.columns = [
        "开仓时间",
        "平仓时间",
        "方向",
        "开仓价",
        "平仓价",
        "收益率",
        "盈亏(U)",
        "R倍数",
        "模型备注",
        "平仓原因",
    ]
    return table.to_html(index=False, classes="trade-table", border=0, escape=True)


def _trade_hover(row) -> str:
    direction = "做多" if int(row.side) == 1 else "做空"
    return (
        f"{direction}<br>"
        f"开仓: {row.entry_time}<br>"
        f"平仓: {row.exit_time}<br>"
        f"开仓价: {row.entry_price:.4f}<br>"
        f"平仓价: {row.exit_price:.4f}<br>"
        f"盈亏: {row.pnl_usdt:.4f} U<br>"
        f"收益率: {row.return_pct * 100:.3f}%<br>"
        f"R倍数: {row.r_mult:.4f}<br>"
        f"开仓: {row.open_note}<br>"
        f"平仓: {row.close_note}"
    )


def _line_points(paired: pd.DataFrame, profitable: bool) -> tuple[list, list]:
    x_values = []
    y_values = []
    selected = paired[paired["pnl_usdt"] >= 0] if profitable else paired[paired["pnl_usdt"] < 0]
    for row in selected.itertuples(index=False):
        x_values.extend([row.entry_time, row.exit_time, None])
        y_values.extend([row.entry_price, row.exit_price, None])
    return x_values, y_values


def generate_html_report(
    df5: pd.DataFrame,
    trades: pd.DataFrame,
    output_path: str | Path,
    notional: float = 200.0,
) -> Path:
    """Generate an HTML K-line report with entry and exit markers."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = generate_report(trades, notional=notional)
    paired = pair_trades(trades, notional=notional)
    if not paired.empty:
        paired["entry_time"] = pd.to_datetime(paired["entry_time"])
        paired["exit_time"] = pd.to_datetime(paired["exit_time"])

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.65, 0.2, 0.15],
        subplot_titles=("K线与开平仓位置", "累计盈亏", "回撤"),
    )
    fig.add_trace(
        go.Candlestick(
            x=df5.index,
            open=df5["open"],
            high=df5["high"],
            low=df5["low"],
            close=df5["close"],
            name="ETH/USDT 5m",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )

    if not paired.empty:
        profit_x, profit_y = _line_points(paired, profitable=True)
        loss_x, loss_y = _line_points(paired, profitable=False)
        fig.add_trace(
            go.Scatter(
                x=profit_x,
                y=profit_y,
                mode="lines",
                name="盈利交易连线",
                line={"color": "rgba(22, 163, 74, 0.45)", "width": 1},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=loss_x,
                y=loss_y,
                mode="lines",
                name="亏损交易连线",
                line={"color": "rgba(220, 38, 38, 0.55)", "width": 1},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        hover_text = [_trade_hover(row) for row in paired.itertuples(index=False)]
        fig.add_trace(
            go.Scatter(
                x=paired["entry_time"],
                y=paired["entry_price"],
                mode="markers",
                name="开仓",
                marker={
                    "symbol": ["triangle-up" if side == 1 else "triangle-down" for side in paired["side"]],
                    "size": 10,
                    "color": ["#16a34a" if side == 1 else "#dc2626" for side in paired["side"]],
                    "line": {"color": "#111827", "width": 1},
                },
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=paired["exit_time"],
                y=paired["exit_price"],
                mode="markers",
                name="平仓",
                marker={
                    "symbol": "x",
                    "size": 9,
                    "color": ["#2563eb" if pnl >= 0 else "#f97316" for pnl in paired["pnl_usdt"]],
                    "line": {"width": 2},
                },
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        equity = paired["pnl_usdt"].cumsum()
        drawdown = equity - equity.cummax()
        fig.add_trace(
            go.Scatter(
                x=paired["exit_time"],
                y=equity,
                mode="lines",
                name="累计盈亏(U)",
                line={"color": "#2563eb", "width": 2},
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=paired["exit_time"],
                y=drawdown,
                mode="lines",
                name="回撤(U)",
                fill="tozeroy",
                line={"color": "#f97316", "width": 1.5},
            ),
            row=3,
            col=1,
        )

    fig.update_layout(
        height=980,
        template="plotly_white",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 50, "r": 30, "t": 80, "b": 40},
    )
    fig.update_yaxes(title_text="价格", row=1, col=1)
    fig.update_yaxes(title_text="U", row=2, col=1)
    fig.update_yaxes(title_text="U", row=3, col=1)

    chart_html = fig.to_html(full_html=False, include_plotlyjs="inline")
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>ETH AI 回测报告</title>
  <style>
    body {{ margin: 0; padding: 24px; background: #f8fafc; color: #111827; font-family: Arial, "Microsoft YaHei", sans-serif; }}
    h1 {{ margin: 0 0 12px; font-size: 24px; }}
    h2 {{ margin: 24px 0 10px; font-size: 18px; }}
    .summary {{ border-collapse: collapse; background: white; min-width: 520px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08); }}
    .summary td {{ border: 1px solid #e5e7eb; padding: 8px 12px; }}
    .summary td:first-child {{ color: #475569; }}
    .chart-wrap {{ margin-top: 18px; background: white; padding: 12px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08); }}
    .trade-table {{ border-collapse: collapse; width: 100%; background: white; font-size: 13px; }}
    .trade-table th, .trade-table td {{ border: 1px solid #e5e7eb; padding: 6px 8px; white-space: nowrap; }}
    .trade-table th {{ background: #f1f5f9; text-align: left; }}
  </style>
</head>
<body>
  <h1>ETH AI 回测报告</h1>
  {_summary_table_html(report)}
  <div class="chart-wrap">{chart_html}</div>
  <h2>逐笔开平仓</h2>
  {_paired_table_html(paired)}
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
