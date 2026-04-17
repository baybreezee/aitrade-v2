"""关键价位计算（本地，零网络依赖）

支撑/压力位算法：
- 局部极值法（最近 N 天的局部高低点）
- 布林带上下轨
- 重要均线（MA20、MA60）
- 整数关口（取临近 1/5/10 元的整数）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_key_levels(df: pd.DataFrame, current_price: float) -> dict:
    """计算单只股票的关键支撑/压力位"""
    if df is None or df.empty or current_price <= 0:
        return {"错误": "数据不足"}

    df = df.copy().reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    n = len(df)

    supports: list[dict] = []
    resistances: list[dict] = []

    pivots = _find_pivots(high, low, window=5)
    for p in pivots["highs"]:
        if p["price"] > current_price:
            resistances.append({"类型": "前期高点", "价格": round(p["price"], 2),
                                "日期": str(df["trade_date"].iloc[p["idx"]])})
        else:
            supports.append({"类型": "前期高点(回落)", "价格": round(p["price"], 2),
                             "日期": str(df["trade_date"].iloc[p["idx"]])})
    for p in pivots["lows"]:
        if p["price"] < current_price:
            supports.append({"类型": "前期低点", "价格": round(p["price"], 2),
                             "日期": str(df["trade_date"].iloc[p["idx"]])})
        else:
            resistances.append({"类型": "前期低点(突破)", "价格": round(p["price"], 2),
                                "日期": str(df["trade_date"].iloc[p["idx"]])})

    if n >= 20:
        mid = close.rolling(20).mean().iloc[-1]
        std = close.rolling(20).std(ddof=0).iloc[-1]
        u = mid + 2 * std
        l = mid - 2 * std
        if u > current_price:
            resistances.append({"类型": "BOLL上轨", "价格": round(u, 2)})
        if l < current_price:
            supports.append({"类型": "BOLL下轨", "价格": round(l, 2)})

    for period in (20, 60):
        if n >= period:
            ma = close.rolling(period).mean().iloc[-1]
            label = f"MA{period}"
            if ma < current_price:
                supports.append({"类型": label, "价格": round(ma, 2)})
            elif ma > current_price:
                resistances.append({"类型": label, "价格": round(ma, 2)})

    for r in _round_numbers(current_price):
        if r > current_price:
            resistances.append({"类型": "整数关口", "价格": round(r, 2)})
        elif r < current_price:
            supports.append({"类型": "整数关口", "价格": round(r, 2)})

    supports = _dedupe_and_sort(supports, ascending=False, top=5)
    resistances = _dedupe_and_sort(resistances, ascending=True, top=5)

    nearest_sup = supports[0]["价格"] if supports else None
    nearest_res = resistances[0]["价格"] if resistances else None

    dist_sup = _pct(current_price, nearest_sup) if nearest_sup else "—"
    dist_res = _pct(nearest_res, current_price) if nearest_res else "—"

    return {
        "当前价": round(current_price, 2),
        "支撑位": supports,
        "压力位": resistances,
        "距最近支撑": dist_sup,
        "距最近压力": dist_res,
    }


def _find_pivots(high: pd.Series, low: pd.Series, window: int = 5) -> dict:
    """局部极值法找枢轴点：左右各 window 根 K 线都比当前低/高"""
    highs = []
    lows = []
    n = len(high)
    for i in range(window, n - window):
        seg_h = high.iloc[i - window:i + window + 1]
        seg_l = low.iloc[i - window:i + window + 1]
        if high.iloc[i] == seg_h.max():
            highs.append({"idx": i, "price": float(high.iloc[i])})
        if low.iloc[i] == seg_l.min():
            lows.append({"idx": i, "price": float(low.iloc[i])})

    highs = sorted(highs, key=lambda x: x["idx"], reverse=True)[:6]
    lows = sorted(lows, key=lambda x: x["idx"], reverse=True)[:6]
    return {"highs": highs, "lows": lows}


def _round_numbers(price: float) -> list[float]:
    """根据当前价数量级生成临近整数关口"""
    if price >= 100:
        step = 10
    elif price >= 30:
        step = 5
    elif price >= 10:
        step = 1
    else:
        step = 0.5
    base = (price // step) * step
    return [base - step, base, base + step, base + 2 * step]


def _dedupe_and_sort(levels: list[dict], ascending: bool, top: int = 5) -> list[dict]:
    """按价格去重（差距 <0.5% 视为同一价位），保留来源类型最优的一个，再排序"""
    if not levels:
        return []
    levels = sorted(levels, key=lambda x: x["价格"])
    deduped: list[dict] = []
    for lv in levels:
        if deduped and abs(lv["价格"] - deduped[-1]["价格"]) / deduped[-1]["价格"] < 0.005:
            deduped[-1]["类型"] = deduped[-1]["类型"] + "+" + lv["类型"]
        else:
            deduped.append(lv)
    deduped.sort(key=lambda x: x["价格"], reverse=not ascending)
    return deduped[:top]


def _pct(a: float, b: float) -> str:
    if not b:
        return "—"
    return f"{(a - b) / b * 100:+.2f}%"
