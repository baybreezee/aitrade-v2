"""行情概览：用本地K线最后一天数据快设展示（不调网络，秒开）

注意：是"上一交易日收盘价"，非盘中实时。Tab4 P0 用此方式保证不卡。
"""

from __future__ import annotations

import pandas as pd

from src.data.db import get_kline


def fetch_quote_from_local(ts_code: str) -> dict:
    """从本地 SQLite 拉最新一条 K 线，构造行情概览字典"""
    df = get_kline(ts_code)
    if df is None or df.empty:
        return {"错误": "本地无K线数据，请先在侧边栏拉取K线"}

    df = df.sort_values("trade_date").reset_index(drop=True)
    last = df.iloc[-1]

    if len(df) >= 2:
        prev = df.iloc[-2]
        prev_close = float(prev["close"])
        change = float(last["close"]) - prev_close
        change_pct = change / prev_close * 100 if prev_close else 0
    else:
        change = 0.0
        change_pct = 0.0

    high = float(last["high"])
    low = float(last["low"])
    close = float(last["close"])
    amplitude = (high - low) / (low if low else 1) * 100

    if len(df) >= 240:
        recent = df.tail(240)
    else:
        recent = df
    high_52w = float(recent["high"].max())
    low_52w = float(recent["low"].min())

    return {
        "代码": ts_code,
        "最新价": round(close, 2),
        "涨跌额": round(change, 2),
        "涨跌幅": round(change_pct, 2),
        "今日开盘": round(float(last["open"]), 2),
        "今日最高": round(high, 2),
        "今日最低": round(low, 2),
        "成交量": int(last["volume"]),
        "成交额": float(last.get("amount", 0)),
        "振幅": round(amplitude, 2),
        "52周最高": round(high_52w, 2),
        "52周最低": round(low_52w, 2),
        "数据日期": str(last["trade_date"]),
        "数据源": "本地K线（隔夜）",
    }
