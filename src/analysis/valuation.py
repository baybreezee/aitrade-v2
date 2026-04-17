"""估值分析：PE/PB 历史百分位（akshare 百度股市通）

百度数据相对稳定，1 天缓存避免重复拉取。
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from src.data.db import cache_get, cache_set

CACHE_TTL_SECONDS = 24 * 3600


def fetch_valuation(ts_code: str) -> dict:
    cache_key = f"valuation:{ts_code}:{datetime.now().strftime('%Y%m%d')}"
    cached = cache_get(cache_key)
    if cached:
        return json.loads(cached)

    symbol = ts_code.split(".")[0]
    result = {"代码": ts_code}
    errors = []

    pe_ttm, pe_pct = _fetch_indicator(symbol, "市盈率(TTM)")
    if pe_pct == "ERROR":
        errors.append("PE")
        pe_pct = "数据不足"
    result["PE_TTM"] = pe_ttm
    result["PE百分位"] = pe_pct

    pb, pb_pct = _fetch_indicator(symbol, "市净率")
    if pb_pct == "ERROR":
        errors.append("PB")
        pb_pct = "数据不足"
    result["PB"] = pb
    result["PB百分位"] = pb_pct

    ps_ttm, ps_pct = _fetch_indicator(symbol, "市销率")
    if ps_pct == "ERROR":
        ps_pct = "数据不足"
    result["PS_TTM"] = ps_ttm
    result["PS百分位"] = ps_pct

    result["估值评级"] = _rating(pe_pct, pb_pct)
    if errors:
        result["错误"] = "部分接口失败: " + ",".join(errors)

    cache_set(cache_key, json.dumps(result, ensure_ascii=False), CACHE_TTL_SECONDS)
    return result


def _fetch_indicator(symbol: str, indicator: str) -> tuple:
    """返回 (current_value, percentile_str)"""
    try:
        import akshare as ak
        df = ak.stock_zh_valuation_baidu(symbol=symbol, indicator=indicator, period="近十年")
        if df is None or df.empty:
            return (None, "数据不足")
        series = pd.to_numeric(df.iloc[:, 1], errors="coerce").dropna()
        if series.empty:
            return (None, "数据不足")
        cur = round(float(series.iloc[-1]), 2)
        pct = round((series < cur).sum() / len(series) * 100, 1)
        return (cur, f"{pct}%")
    except Exception as e:
        print(f"[Valuation] {indicator} 失败: {e}")
        return (None, "ERROR")


def _rating(pe_pct: str, pb_pct: str) -> str:
    try:
        pe = float(pe_pct.replace("%", ""))
        pb = float(pb_pct.replace("%", ""))
    except (ValueError, AttributeError):
        return "无法判断"
    avg = (pe + pb) / 2
    if avg <= 20:
        return "严重低估"
    if avg <= 35:
        return "低估"
    if avg <= 65:
        return "合理"
    if avg <= 80:
        return "高估"
    return "严重高估"
