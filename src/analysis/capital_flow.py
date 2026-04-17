"""资金流向：Tushare Pro 优先 → akshare 东财兜底，30 分钟缓存"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pandas as pd

from src.data.db import cache_get, cache_set
from src.data.fetcher_tushare import _get_api

CACHE_TTL_SECONDS = 30 * 60


def fetch_capital_flow(ts_code: str) -> dict:
    """返回主力资金流向汇总（今日/5日/20日 净流入 + 各级别单子）"""
    cache_key = f"moneyflow:{ts_code}:{datetime.now().strftime('%Y%m%d')}"
    cached = cache_get(cache_key)
    if cached:
        return json.loads(cached)

    result = _try_tushare(ts_code)
    if not result.get("错误"):
        result["数据源"] = "Tushare"
    else:
        ak_result = _try_akshare(ts_code)
        if not ak_result.get("错误"):
            result = ak_result
            result["数据源"] = "akshare(东财)"
        else:
            return {"错误": f"两个数据源均失败: tushare={result.get('错误')}, akshare={ak_result.get('错误')}"}

    cache_set(cache_key, json.dumps(result, ensure_ascii=False), CACHE_TTL_SECONDS)
    return result


def _try_tushare(ts_code: str) -> dict:
    try:
        api = _get_api()
        end = datetime.now().strftime("%Y%m%d")
        start = (datetime.now() - timedelta(days=40)).strftime("%Y%m%d")
        df = api.moneyflow(ts_code=ts_code, start_date=start, end_date=end)
        if df is None or df.empty:
            return {"错误": "Tushare moneyflow 无数据"}

        df = df.sort_values("trade_date", ascending=False).reset_index(drop=True)
        latest = df.iloc[0]

        elg = float(latest.get("buy_elg_amount", 0) or 0) - float(latest.get("sell_elg_amount", 0) or 0)
        lg = float(latest.get("buy_lg_amount", 0) or 0) - float(latest.get("sell_lg_amount", 0) or 0)
        md = float(latest.get("buy_md_amount", 0) or 0) - float(latest.get("sell_md_amount", 0) or 0)
        sm = float(latest.get("buy_sm_amount", 0) or 0) - float(latest.get("sell_sm_amount", 0) or 0)
        main = elg + lg

        def _net_main(rows: pd.DataFrame) -> float:
            e = (rows.get("buy_elg_amount", 0) - rows.get("sell_elg_amount", 0)).sum()
            l = (rows.get("buy_lg_amount", 0) - rows.get("sell_lg_amount", 0)).sum()
            return float(e + l)

        net_5 = _net_main(df.head(5))
        net_20 = _net_main(df.head(20))

        return {
            "数据日期": str(latest["trade_date"]),
            "今日主力净流入(万元)": round(main, 2),
            "近5日主力净流入(万元)": round(net_5, 2),
            "近20日主力净流入(万元)": round(net_20, 2),
            "超大单净额(万元)": round(elg, 2),
            "大单净额(万元)": round(lg, 2),
            "中单净额(万元)": round(md, 2),
            "小单净额(万元)": round(sm, 2),
        }
    except Exception as e:
        return {"错误": str(e)}


def _try_akshare(ts_code: str) -> dict:
    try:
        import akshare as ak
        symbol = ts_code.split(".")[0]
        market = "sh" if ts_code.endswith(".SH") else "sz"
        df = ak.stock_individual_fund_flow(stock=symbol, market=market)
        if df is None or df.empty:
            return {"错误": "akshare 无数据"}

        df = df.sort_values("日期", ascending=False).reset_index(drop=True)
        latest = df.iloc[0]

        def _g(row, key):
            try:
                return float(row.get(key, 0))
            except (TypeError, ValueError):
                return 0.0

        return {
            "数据日期": str(latest["日期"]),
            "今日主力净流入(万元)": round(_g(latest, "主力净流入-净额") / 10000, 2),
            "近5日主力净流入(万元)": round(
                df.head(5)["主力净流入-净额"].astype(float).sum() / 10000, 2
            ),
            "近20日主力净流入(万元)": round(
                df.head(20)["主力净流入-净额"].astype(float).sum() / 10000, 2
            ),
            "超大单净额(万元)": round(_g(latest, "超大单净流入-净额") / 10000, 2),
            "大单净额(万元)": round(_g(latest, "大单净流入-净额") / 10000, 2),
            "中单净额(万元)": round(_g(latest, "中单净流入-净额") / 10000, 2),
            "小单净额(万元)": round(_g(latest, "小单净流入-净额") / 10000, 2),
        }
    except Exception as e:
        return {"错误": str(e)}
