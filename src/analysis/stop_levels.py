"""止损止盈方案（本地计算）

提供四种方案，最后给出综合建议区间和盈亏比。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_stop_levels(
    df: pd.DataFrame,
    current_price: float,
    supports: list | None = None,
    resistances: list | None = None,
) -> dict:
    if df is None or df.empty or current_price <= 0:
        return {"错误": "数据不足"}

    df = df.copy().reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    n = len(df)

    if n >= 14:
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
    else:
        atr = current_price * 0.02

    stop_methods = {
        "ATR法(2×ATR)": round(current_price - 2 * atr, 2),
        "百分比法(-7%)": round(current_price * 0.93, 2),
        "百分比法(-5%)": round(current_price * 0.95, 2),
    }
    profit_methods = {
        "ATR法(3×ATR)": round(current_price + 3 * atr, 2),
        "百分比法(+10%)": round(current_price * 1.10, 2),
        "百分比法(+15%)": round(current_price * 1.15, 2),
    }

    if n >= 20:
        ma20 = close.rolling(20).mean().iloc[-1]
        if ma20 < current_price:
            stop_methods["MA20下方"] = round(ma20 * 0.99, 2)

    if supports:
        nearest_sup = supports[0]["价格"]
        if nearest_sup < current_price:
            stop_methods["支撑位下方1%"] = round(nearest_sup * 0.99, 2)
    if resistances:
        nearest_res = resistances[0]["价格"]
        if nearest_res > current_price:
            profit_methods["最近压力位"] = round(nearest_res, 2)
            if len(resistances) >= 2:
                profit_methods["次级压力位"] = round(resistances[1]["价格"], 2)

    sl_values = list(stop_methods.values())
    tp_values = list(profit_methods.values())
    suggested_sl = (max(sl_values), min(sl_values))
    suggested_tp = (min(tp_values), max(tp_values))

    sl_mid = (suggested_sl[0] + suggested_sl[1]) / 2
    tp_mid = (suggested_tp[0] + suggested_tp[1]) / 2
    risk = current_price - sl_mid
    reward = tp_mid - current_price
    rr = round(reward / risk, 2) if risk > 0 else 0

    return {
        "当前价": round(current_price, 2),
        "ATR14": round(atr, 2),
        "止损方案": stop_methods,
        "止盈方案": profit_methods,
        "建议止损区间": f"{suggested_sl[1]:.2f} ~ {suggested_sl[0]:.2f}",
        "建议止盈区间": f"{suggested_tp[0]:.2f} ~ {suggested_tp[1]:.2f}",
        "盈亏比": rr,
        "建议": _suggest(rr),
    }


def _suggest(rr: float) -> str:
    if rr >= 3:
        return "盈亏比优秀（≥3），可考虑较重仓位"
    if rr >= 2:
        return "盈亏比良好（≥2），符合标准交易要求"
    if rr >= 1:
        return "盈亏比偏低（1~2），仅适合短线高胜率交易"
    return "盈亏比不利（<1），不建议买入"
